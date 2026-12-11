"""
Contador de bananos por estado de maduración - YOLO11 + ByteTrack
Aplicación web en Streamlit (desplegable en Streamlit Community Cloud).

Ejecutar en local:  streamlit run app.py
"""
import os
import tempfile

import pandas as pd
import streamlit as st
from ultralytics import YOLO

import seguimiento as sg

PESOS = "best.pt"            # pesos entrenados (copiar desde Colab / Drive)
EJEMPLO = "ejemplo.mp4"      # opcional: video de ejemplo (p. ej. banda.mp4 del notebook)

st.set_page_config(page_title="Contador de bananos · YOLO + ByteTrack",
                   page_icon="🍌", layout="wide")

st.title("🍌 Contador de bananos por maduración")
st.caption("Detección con YOLO11n entrenado · Seguimiento multiobjeto con ByteTrack · "
           "Conteo por cruce de línea con clase por voto mayoritario")

if not os.path.exists(PESOS):
    st.error(f"No se encontró `{PESOS}`. Copie los pesos entrenados en la raíz del repositorio.")
    st.stop()


@st.cache_data(show_spinner=False)
def nombres_clases():
    return YOLO(PESOS).names


# ---------------- Barra lateral ----------------
with st.sidebar:
    st.header("Configuración")
    tracker = st.radio("Tracker", ["bytetrack", "botsort"], index=0,
                       help="ByteTrack: asocia también detecciones de baja confianza. "
                            "BoT-SORT: tracker por defecto de Ultralytics.")
    conf = st.slider("Confianza mínima del detector", 0.05, 0.60, 0.10, 0.05,
                     help="ByteTrack necesita detecciones de baja confianza (≥ 0.1) "
                          "para su segunda asociación.")
    linea = st.slider("Posición de la línea de conteo", 0.10, 0.90, 0.50, 0.05,
                      help="Fracción del ancho del video. Se cuenta al cruzar de izquierda a derecha.")
    max_seg = st.slider("Duración máxima a procesar (s)", 5, 60, 20, 5,
                        help="El servidor solo tiene CPU: videos largos tardan mucho.")
    st.divider()
    st.markdown("**Clases:** " + ", ".join(nombres_clases().values()))

# ---------------- Entrada ----------------
col1, col2 = st.columns([2, 1])
with col1:
    archivo = st.file_uploader("Suba un video (mp4, mov, avi)", type=["mp4", "mov", "avi", "mkv"])
with col2:
    usar_ejemplo = False
    if os.path.exists(EJEMPLO):
        st.write("")
        usar_ejemplo = st.checkbox("Usar video de ejemplo", value=False)

fuente = None
if archivo is not None:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(archivo.name)[1])
    tmp.write(archivo.read())
    tmp.close()
    fuente = tmp.name
elif usar_ejemplo:
    fuente = EJEMPLO

procesar = st.button("▶ Procesar video", type="primary", disabled=fuente is None)

# ---------------- Proceso ----------------
if procesar and fuente:
    trabajo = tempfile.mkdtemp()
    try:
        with st.spinner("Preparando video..."):
            entrada, n_frames, fps = sg.preparar_video(
                fuente, os.path.join(trabajo, "entrada.mp4"), max_seg=max_seg)
        st.info(f"Se procesarán {n_frames} cuadros ({n_frames / fps:.1f} s).")

        barra = st.progress(0.0, text="Detectando y rastreando...")
        model = YOLO(PESOS)            # instancia nueva => el tracker empieza limpio
        res = sg.procesar_video(
            model, entrada, os.path.join(trabajo, "salida.mp4"),
            tracker=f"{tracker}.yaml", conf=conf, linea_rel=linea,
            carpeta_csv=trabajo,
            progreso=lambda f: barra.progress(f, text=f"Detectando y rastreando... {f:.0%}"))
        barra.progress(1.0, text="Listo")

        with st.spinner("Convirtiendo video para el navegador..."):
            video_web = sg.a_h264(res["video"])

        st.session_state["resultado"] = {
            "res": {k: v for k, v in res.items()},
            "video": open(video_web, "rb").read(),
            "csv_resumen": open(res["csv_resumen"], "rb").read(),
            "csv_detecciones": open(res["csv_detecciones"], "rb").read(),
            "tracker": tracker,
        }
    except Exception as e:      # mensaje claro para el usuario
        st.error(f"Error al procesar el video: {e}")

# ---------------- Resultados ----------------
if "resultado" in st.session_state:
    r = st.session_state["resultado"]
    res = r["res"]
    st.subheader(f"Resultados ({r['tracker']})")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bananos contados", res["contados"])
    m2.metric("IDs únicos", res["ids_unicos"])
    m3.metric("Cuadros", res["frames"])
    m4.metric("FPS de proceso", res["fps_procesamiento"])

    c1, c2 = st.columns([2, 1])
    with c1:
        st.video(r["video"])
    with c2:
        st.markdown("**Conteo por estado de maduración**")
        conteo = pd.DataFrame(sorted(res["conteo_por_clase"].items()),
                              columns=["clase", "cantidad"])
        if len(conteo):
            st.dataframe(conteo, hide_index=True, width="stretch")
            st.bar_chart(conteo.set_index("clase"))
        else:
            st.write("Ningún banano cruzó la línea.")

    with st.expander("Resumen por ID (clase final, estabilidad del voto, cuadros visto)"):
        st.dataframe(pd.DataFrame(res["resumen"]), hide_index=True, width="stretch")

    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Video anotado", r["video"], "salida_tracking.mp4", "video/mp4")
    d2.download_button("⬇ CSV resumen por ID", r["csv_resumen"], "resumen_por_id.csv", "text/csv")
    d3.download_button("⬇ CSV detecciones por cuadro", r["csv_detecciones"],
                       "detecciones_por_frame.csv", "text/csv")

with st.expander("¿Cómo funciona?"):
    st.markdown("""
1. **YOLO11n** detecta bananos en cada cuadro y los clasifica en 6 estados de maduración.
2. **ByteTrack** asigna un **ID persistente** a cada banano: predice su movimiento con un filtro de Kalman
   y asocia detecciones por IoU en dos etapas (alta y baja confianza).
3. Con el ID se dibuja la **trayectoria**, se **cuenta una sola vez** cada banano que cruza la línea
   y su clase final se decide por **voto mayoritario** entre todos los cuadros en que fue visto.
""")
