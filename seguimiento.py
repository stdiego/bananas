"""
seguimiento.py - Seguimiento multiobjeto de bananos con YOLO11 + ByteTrack.

Funciones principales:
  crear_video_banda()  -> genera un video de "banda transportadora" con imágenes de test
  ContadorTracking     -> estado del seguimiento cuadro a cuadro (video o cámara):
                          IDs, trayectorias, conteo por cruce de línea en la
                          dirección elegida y clase final por voto mayoritario.
  procesar_video()     -> aplica ContadorTracking a un archivo de video y guarda CSV.
"""
import csv
import glob
import os
import random
import threading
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
    """Convierte el video a H.264 para poder verlo en el navegador (Colab o Streamlit)."""
    salida = salida or entrada.replace(".mp4", "_h264.mp4")
    os.system(f'ffmpeg -y -loglevel error -i "{entrada}" -vcodec libx264 '
              f'-preset veryfast -pix_fmt yuv420p "{salida}"')
    return salida


# ---------------------------------------------------------------------------
# 2. Seguimiento + conteo
# ---------------------------------------------------------------------------
# Nombres en español de las clases del dataset (sin tildes: cv2.putText no las dibuja)
TRADUCCION_CLASES = {
    "freshripe": "Maduro fresco",
    "freshunripe": "Verde fresco",
    "overripe": "Sobremaduro",
    "ripe": "Maduro",
    "rotten": "Podrido",
    "unripe": "Verde",
}


def nombres_es(names):
    """Devuelve {indice: nombre en español}; deja igual las clases sin traducción."""
    return {k: TRADUCCION_CLASES.get(v, v) for k, v in names.items()}


DIRECCIONES = {
    "izq_der": "Izquierda → derecha",
    "der_izq": "Derecha → izquierda",
    "ambas": "Ambas direcciones",
}


class ContadorTracking:
    """Estado del seguimiento de UNA fuente (un video o una cámara).

    Se le pasa cuadro a cuadro con `procesar_cuadro()`. Lo usan tanto el modo
    video (procesar_video) como el modo cámara en vivo (Streamlit + WebRTC).
    """

    def __init__(self, model, tracker="bytetrack.yaml", conf=0.1, linea_rel=0.5,
                 direccion="izq_der", imgsz=640, largo_trayectoria=40,
                 guardar_filas=True, traducir=False):
        self.model = model
        self.nombres = nombres_es(model.names) if traducir else model.names
        self.tracker, self.conf, self.imgsz = tracker, conf, imgsz
        self.linea_rel, self.direccion = linea_rel, direccion
        self.largo = largo_trayectoria
        self.guardar_filas = guardar_filas
        self.lock = threading.Lock()      # el modo cámara lee el estado desde otro hilo
        self.reiniciar()

    def reiniciar(self):
        """Borra conteos y trayectorias (y reinicia el tracker si ya existía)."""
        with self.lock:
            self.trayectorias = defaultdict(lambda: deque(maxlen=self.largo))
            self.votos = defaultdict(Counter)       # id -> Counter(clase)
            self.primer, self.ultimo = {}, {}
            self.contados = {}                      # id -> (cuadro, sentido)
            self.filas = []
            self.n = 0
            pred = getattr(self.model, "predictor", None)
            if pred is not None and getattr(pred, "trackers", None):
                for t in pred.trackers:
                    t.reset()

    def _cruzo(self, px, cx, linea_x):
        if self.direccion in ("izq_der", "ambas") and px < linea_x <= cx:
            return "→"
        if self.direccion in ("der_izq", "ambas") and px >= linea_x > cx:
            return "←"
        return None

    def procesar_cuadro(self, frame):
        """Detecta + rastrea en un cuadro BGR, actualiza el estado y devuelve
        el cuadro anotado (IDs, trayectorias, línea y panel de totales)."""
        H, W = frame.shape[:2]
        linea_x = int(W * self.linea_rel)
        res = self.model.track(frame, persist=True, tracker=self.tracker,
                               conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        with self.lock:
            self.n += 1
            n = self.n
            if res.boxes is not None and res.boxes.id is not None:
                cajas = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().tolist()
                clases = res.boxes.cls.int().cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                for (x1, y1, x2, y2), tid, c, s in zip(cajas, ids, clases, confs):
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    self.votos[tid][c] += 1
                    self.primer.setdefault(tid, n)
                    self.ultimo[tid] = n
                    if self.trayectorias[tid] and tid not in self.contados:
                        sentido = self._cruzo(self.trayectorias[tid][-1][0], cx, linea_x)
                        if sentido:
                            self.contados[tid] = (n, sentido)
                    self.trayectorias[tid].append((cx, cy))
                    if self.guardar_filas:
                        self.filas.append([n, tid, self.nombres[c], round(s, 3),
                                           int(x1), int(y1), int(x2), int(y2)])

                    col = color_id(tid)
                    clase_v = self.nombres[self.votos[tid].most_common(1)[0][0]]
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                    etiqueta = f"ID {tid} | {clase_v} {s:.2f}"
                    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (int(x1), int(y1) - th - 8),
                                  (int(x1) + tw + 6, int(y1)), col, -1)
                    cv2.putText(frame, etiqueta, (int(x1) + 3, int(y1) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    pts = np.array(self.trayectorias[tid], np.int32)
                    if len(pts) > 1:
                        cv2.polylines(frame, [pts], False, col, 3)

            # En cámara en vivo se olvidan las trayectorias de IDs que ya no se ven
            if not self.guardar_filas and n % 100 == 0:
                for tid in [t for t, u in self.ultimo.items() if u < n - 100]:
                    self.trayectorias.pop(tid, None)

            conteo = self._conteo_por_clase()
            total = len(self.contados)

        # Línea de conteo y panel de totales
        cv2.line(frame, (linea_x, 0), (linea_x, H), (0, 255, 255), 3)
        flecha = {"izq_der": "->", "der_izq": "<-", "ambas": "<->"}[self.direccion]
        cv2.putText(frame, flecha, (linea_x + 8, H - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.rectangle(frame, (10, 10), (300, 45 + 26 * max(len(conteo), 1)), (0, 0, 0), -1)
        cv2.putText(frame, f"Total contados: {total}", (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        for k, (cl, v) in enumerate(sorted(conteo.items())):
            cv2.putText(frame, f"{cl}: {v}", (20, 64 + 26 * k),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return frame

    def _conteo_por_clase(self):
        return dict(Counter(self.nombres[self.votos[i].most_common(1)[0][0]]
                            for i in self.contados))

    def resumen(self):
        """Tabla por ID: clase final por voto, estabilidad del voto, cuadros visto."""
        with self.lock:
            filas = []
            for tid in sorted(self.votos):
                total = sum(self.votos[tid].values())
                c, v = self.votos[tid].most_common(1)[0]
                filas.append({
                    "id": tid,
                    "clase_final": self.nombres[c],
                    "acuerdo_voto": round(v / total, 2),   # qué tan estable fue la clase
                    "frames_visto": total,
                    "primer_frame": self.primer[tid],
                    "ultimo_frame": self.ultimo[tid],
                    "cruzo_linea": tid in self.contados,
                    "sentido": self.contados[tid][1] if tid in self.contados else "",
                })
            return filas

    def estado(self):
        """Resumen rápido (para mostrar en vivo)."""
        with self.lock:
            return {"cuadros": self.n, "ids_unicos": len(self.votos),
                    "contados": len(self.contados),
                    "conteo_por_clase": self._conteo_por_clase()}

    def guardar_csv(self, carpeta="."):
        os.makedirs(carpeta, exist_ok=True)
        det_csv = os.path.join(carpeta, "detecciones_por_frame.csv")
        with self.lock:
            filas = list(self.filas)
        with open(det_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "id", "clase", "conf", "x1", "y1", "x2", "y2"])
            w.writerows(filas)
        resumen = self.resumen()
        res_csv = os.path.join(carpeta, "resumen_por_id.csv")
        with open(res_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(resumen[0].keys()) if resumen else ["id"])
            w.writeheader()
            w.writerows(resumen)
        return det_csv, res_csv


def procesar_video(model, fuente, salida="salida_tracking.mp4",
                   tracker="bytetrack.yaml", conf=0.1, linea_rel=0.5,
                   largo_trayectoria=40, carpeta_csv=".", progreso=None,
                   direccion="izq_der", imgsz=640, traducir=False):
    """Ejecuta YOLO + tracker sobre un archivo de video.

    - Dibuja caja, ID y clase (votada) de cada objeto, y su trayectoria.
    - Cuenta cada ID una sola vez cuando su centro cruza la línea vertical
      ubicada en `linea_rel` * ancho, en la `direccion` elegida
      ("izq_der", "der_izq" o "ambas").
    - Guarda detecciones por cuadro y resumen por ID en CSV.
    progreso: función opcional f(fraccion) para mostrar avance (Streamlit).
    Nota: conf=0.1 deja pasar detecciones de baja confianza; ByteTrack las
    necesita para su segunda etapa de asociación (track_low_thresh=0.1).
    """
    cap = cv2.VideoCapture(fuente)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cont = ContadorTracking(model, tracker, conf, linea_rel, direccion, imgsz,
                            largo_trayectoria, traducir=traducir)
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(cont.procesar_cuadro(frame))
        if progreso is not None and cont.n % 5 == 0:
            progreso(min(cont.n / total, 1.0))
    cap.release()
    out.release()
    t = time.time() - t0

    det_csv, res_csv = cont.guardar_csv(carpeta_csv)
    resumen = cont.resumen()
    return {
        "frames": cont.n,
        "fps_procesamiento": round(cont.n / t, 1) if t else 0,
        "ids_unicos": len(resumen),
        "contados": sum(r["cruzo_linea"] for r in resumen),
        "conteo_por_clase": dict(Counter(r["clase_final"] for r in resumen if r["cruzo_linea"])),
        "video": salida,
        "csv_detecciones": det_csv,
        "csv_resumen": res_csv,
        "resumen": resumen,
    }
