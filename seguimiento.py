"""
seguimiento.py - Seguimiento multiobjeto de bananos con YOLO11 + ByteTrack.

Funciones principales:
  crear_video_banda()  -> genera un video de "banda transportadora" con imágenes de test
  procesar_video()     -> detecta + rastrea (ByteTrack), dibuja IDs y trayectorias,
                          cuenta los bananos que cruzan una línea y asigna a cada ID
                          una clase final por voto mayoritario.
"""
import csv
import glob
import os
import random
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

COLORES = [(66, 135, 245), (52, 199, 89), (255, 149, 0), (255, 59, 48),
           (175, 82, 222), (90, 200, 250), (255, 204, 0), (162, 132, 94)]


def color_id(track_id):
    """Color estable para cada ID (formato BGR de OpenCV)."""
    r, g, b = COLORES[int(track_id) % len(COLORES)]
    return (b, g, r)


# ---------------------------------------------------------------------------
# 1. Video sintético: imágenes que avanzan de izquierda a derecha
# ---------------------------------------------------------------------------
def crear_video_banda(carpeta_imgs, salida="banda.mp4", n_objetos=12, fps=25,
                      ancho=1280, alto=720, lado=230, velocidad=9, semilla=0):
    """Simula una banda transportadora: cada imagen de test es un 'objeto' que
    entra por la izquierda, recorre la escena y sale por la derecha.
    Hay dos carriles y los objetos entran escalonados, así se generan cruces,
    entradas/salidas y objetos parcialmente visibles en los bordes."""
    random.seed(semilla)
    rutas = sorted(glob.glob(os.path.join(carpeta_imgs, "*.jpg")) +
                   glob.glob(os.path.join(carpeta_imgs, "*.png")))
    if not rutas:
        raise FileNotFoundError(f"No hay imágenes en {carpeta_imgs}")
    rutas = random.sample(rutas, min(n_objetos, len(rutas)))

    carriles = [int(alto * 0.27), int(alto * 0.73)]
    objetos = []
    for i, r in enumerate(rutas):
        img = cv2.resize(cv2.imread(r), (lado, lado))
        objetos.append({
            "img": img,
            "x": -lado - i * int(lado * 0.75),           # entrada escalonada
            "y": carriles[i % 2] - lado // 2 + random.randint(-25, 25),
            "v": velocidad + 2 * (i % 2),   # velocidad constante por carril (sin solapes)
        })

    n_frames = int((ancho + lado + abs(objetos[-1]["x"])) / velocidad) + 10
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(salida, fourcc, fps, (ancho, alto))
    for _ in range(n_frames):
        frame = np.full((alto, ancho, 3), 60, np.uint8)
        for y in (carriles[0] - lado // 2 - 35, carriles[1] + lado // 2 + 35):
            cv2.line(frame, (0, y), (ancho, y), (90, 90, 90), 3)   # bordes de la banda
        for o in objetos:
            x0, y0 = int(o["x"]), int(o["y"])
            x1, y1 = max(x0, 0), max(y0, 0)
            x2, y2 = min(x0 + lado, ancho), min(y0 + lado, alto)
            if x2 > x1 and y2 > y1:
                frame[y1:y2, x1:x2] = o["img"][y1 - y0:y2 - y0, x1 - x0:x2 - x0]
            o["x"] += o["v"]
        out.write(frame)
    out.release()
    return salida, n_frames, rutas


def conteo_real(rutas, nombres):
    """Cuenta verdadera (ground truth) de bananos por clase en las imágenes usadas
    en el video sintético, leyendo sus etiquetas YOLO (.../images -> .../labels)."""
    cnt = Counter()
    for r in rutas:
        lbl = os.path.splitext(r.replace(os.sep + "images" + os.sep,
                                         os.sep + "labels" + os.sep))[0] + ".txt"
        if os.path.exists(lbl):
            for linea in open(lbl):
                if linea.strip():
                    cnt[nombres[int(linea.split()[0])]] += 1
    return dict(cnt)


def preparar_video(entrada, salida="entrada_lista.mp4", max_seg=20, ancho_max=960):
    """Recorta el video a `max_seg` segundos y lo reduce a `ancho_max` px de ancho.
    En CPU (Streamlit Cloud) esto mantiene el tiempo de proceso razonable."""
    cap = cv2.VideoCapture(entrada)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if W == 0 or H == 0:
        cap.release()
        raise ValueError("No se pudo leer el video. Pruebe con un .mp4")
    esc = min(1.0, ancho_max / W)
    w2, h2 = int(W * esc) // 2 * 2, int(H * esc) // 2 * 2
    out = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    limite, n = int(fps * max_seg), 0
    while n < limite:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(cv2.resize(frame, (w2, h2)) if esc < 1 else frame)
        n += 1
    cap.release()
    out.release()
    return salida, n, fps


def a_h264(entrada, salida=None):
    """Convierte el video a H.264 para poder verlo en el navegador / Colab / Gradio."""
    salida = salida or entrada.replace(".mp4", "_h264.mp4")
    os.system(f'ffmpeg -y -loglevel error -i "{entrada}" -vcodec libx264 '
              f'-preset veryfast -pix_fmt yuv420p "{salida}"')
    return salida


# ---------------------------------------------------------------------------
# 2. Seguimiento + conteo
# ---------------------------------------------------------------------------
def procesar_video(model, fuente, salida="salida_tracking.mp4",
                   tracker="bytetrack.yaml", conf=0.1, linea_rel=0.5,
                   largo_trayectoria=40, carpeta_csv=".", progreso=None):
    """Ejecuta YOLO + tracker cuadro a cuadro.

    - Dibuja caja, ID y clase (votada) de cada objeto.
    - Dibuja la trayectoria (últimos `largo_trayectoria` centros).
    - Cuenta cada ID una sola vez cuando su centro cruza la línea vertical
      ubicada en `linea_rel` * ancho (de izquierda a derecha).
    - Guarda detecciones por cuadro y resumen por ID en CSV.
    progreso: función opcional f(fraccion) para mostrar avance (Streamlit).
    Nota: conf=0.1 deja pasar detecciones de baja confianza; ByteTrack las
    necesita para su segunda etapa de asociación (track_low_thresh=0.1).
    Devuelve un diccionario con el resumen.
    """
    cap = cv2.VideoCapture(fuente)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    linea_x = int(W * linea_rel)
    out = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    nombres = model.names

    trayectorias = defaultdict(lambda: deque(maxlen=largo_trayectoria))
    votos = defaultdict(Counter)           # id -> Counter(clase)
    primer, ultimo = {}, {}
    contados = {}                          # id -> frame en que cruzó
    filas = []
    n, t0 = 0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        res = model.track(frame, persist=True, tracker=tracker, conf=conf,
                          verbose=False)[0]

        if res.boxes is not None and res.boxes.id is not None:
            cajas = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().tolist()
            clases = res.boxes.cls.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), tid, c, s in zip(cajas, ids, clases, confs):
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                votos[tid][c] += 1
                primer.setdefault(tid, n)
                ultimo[tid] = n
                # Cruce de línea: centro anterior a la izquierda, actual a la derecha
                if trayectorias[tid]:
                    px = trayectorias[tid][-1][0]
                    if px < linea_x <= cx and tid not in contados:
                        contados[tid] = n
                trayectorias[tid].append((cx, cy))
                filas.append([n, tid, nombres[c], round(s, 3),
                              int(x1), int(y1), int(x2), int(y2)])

                col = color_id(tid)
                clase_v = nombres[votos[tid].most_common(1)[0][0]]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                etiqueta = f"ID {tid} | {clase_v} {s:.2f}"
                (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (int(x1), int(y1) - th - 8), (int(x1) + tw + 6, int(y1)), col, -1)
                cv2.putText(frame, etiqueta, (int(x1) + 3, int(y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                pts = np.array(trayectorias[tid], np.int32)
                if len(pts) > 1:
                    cv2.polylines(frame, [pts], False, col, 3)

        # Línea de conteo y panel de totales
        cv2.line(frame, (linea_x, 0), (linea_x, H), (0, 255, 255), 3)
        conteo = Counter(nombres[votos[i].most_common(1)[0][0]] for i in contados)
        cv2.rectangle(frame, (10, 10), (300, 45 + 26 * max(len(conteo), 1)), (0, 0, 0), -1)
        cv2.putText(frame, f"Total contados: {len(contados)}", (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        for k, (cl, v) in enumerate(sorted(conteo.items())):
            cv2.putText(frame, f"{cl}: {v}", (20, 64 + 26 * k),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        out.write(frame)
        if progreso is not None and n % 5 == 0:
            progreso(min(n / total, 1.0))

    cap.release()
    out.release()
    t = time.time() - t0

    # --- CSV ---
    os.makedirs(carpeta_csv, exist_ok=True)
    det_csv = os.path.join(carpeta_csv, "detecciones_por_frame.csv")
    with open(det_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "clase", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(filas)

    resumen = []
    for tid in sorted(votos):
        total = sum(votos[tid].values())
        c, v = votos[tid].most_common(1)[0]
        resumen.append({
            "id": tid,
            "clase_final": nombres[c],
            "acuerdo_voto": round(v / total, 2),   # qué tan estable fue la clase
            "frames_visto": total,
            "primer_frame": primer[tid],
            "ultimo_frame": ultimo[tid],
            "cruzo_linea": tid in contados,
        })
    res_csv = os.path.join(carpeta_csv, "resumen_por_id.csv")
    with open(res_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resumen[0].keys()) if resumen else ["id"])
        w.writeheader()
        w.writerows(resumen)

    return {
        "frames": n,
        "fps_procesamiento": round(n / t, 1) if t else 0,
        "ids_unicos": len(votos),
        "contados": len(contados),
        "conteo_por_clase": dict(Counter(r["clase_final"] for r in resumen if r["cruzo_linea"])),
        "video": salida,
        "csv_detecciones": det_csv,
        "csv_resumen": res_csv,
        "resumen": resumen,
    }
