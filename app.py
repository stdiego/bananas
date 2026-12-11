"""
Contador de bananos por estado de maduración - YOLO11 + ByteTrack
Aplicación web en Streamlit (desplegable en Streamlit Community Cloud).

Dos modos:
  - Subir video: procesa un archivo completo y permite descargar resultados.
  - Cámara en vivo: procesa la webcam cuadro a cuadro (streamlit-webrtc).

Ejecutar en local:  streamlit run app.py
"""
import os
import tempfile
import time

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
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


@st.cache_data(ttl=3600, show_spinner=False)
def ice_servers():
    """Servidores para la conexión WebRTC de la cámara.
    - En local basta el STUN gratuito de Google.
    - En Streamlit Community Cloud hace falta un servidor TURN: si existen los
      secrets TWILIO_ACCOUNT_SID y TWILIO_AUTH_TOKEN, se piden credenciales a Twilio."""
    stun = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        sid = st.secrets.get("TWILIO_ACCOUNT_SID")
        token = st.secrets.get("TWILIO_AUTH_TOKEN")
    except Exception:            # no hay archivo de secrets (ejecución local)
        return stun
    if not (sid and token):
        return stun
    try:
        from twilio.rest import Client
        return Client(sid, token).tokens.create().ice_servers
    except Exception as e:
        st.warning(f"No se pudo obtener el servidor TURN de Twilio ({e}). Se usa solo STUN.")
        return stun


def mostrar_conteo(conteo_por_clase, clave):
    conteo = pd.DataFrame(sorted(conteo_por_clase.items()), columns=["clase", "cantidad"])
    if len(conteo):
        st.dataframe(conteo, hide_index=True, width="stretch")
        st.bar_chart(conteo.set_index("clase"))
    else:
        st.write("Ningún banano ha cruzado la línea.")


# ---------------- Barra lateral ----------------
with st.sidebar:
    st.header("Configuración")
    tracker = st.radio("Tracker", ["bytetrack", "botsort"], index=0,
                       help="ByteTrack: asocia también detecciones de baja confianza. "
                            "BoT-SORT: tracker por defecto de Ultralytics.")
    conf = st.slider("Confianza mínima del detector", 0.05, 0.60, 0.10, 0.05,
                     help="Cajas con menor confianza se descartan. ByteTrack necesita "
                          "detecciones de baja confianza (≥ 0.1) para su segunda asociación; "
                          "con 0.25 o más esa etapa queda sin datos.")
    linea = st.slider("Posición de la línea de conteo", 0.10, 0.90, 0.50, 0.05,
                      help="Fracción del ancho de la imagen donde se dibuja la línea vertical.")
    direccion = st.selectbox("Dirección de conteo", list(sg.DIRECCIONES),
                             format_func=sg.DIRECCIONES.get,
                             help="Un banano se cuenta una sola vez cuando su centro cruza "
                                  "la línea en esta dirección.")
    st.divider()
    st.markdown("**Solo modo video**")
    max_seg = st.slider("Duración máxima a procesar (s)", 5, 60, 20, 5,
                        help="El servidor gratuito solo tiene CPU: videos largos tardan mucho.")
    st.markdown("**Solo modo cámara**")
    imgsz = st.select_slider("Resolución de inferencia (px)", [256, 320, 416, 512, 640], 320,
                             help="Menor = más rápido (más cuadros por segundo) pero detecta "
                                  "peor los bananos pequeños.")
    st.divider()
    st.markdown("**Estados de maduración:**")
    st.markdown("\n".join(f"- {sg.TRADUCCION_CLASES.get(n, n)} *({n})*"
                           for n in nombres_clases().values()))

with st.expander("¿Cómo funciona?"):
    st.markdown("""
1. **YOLO11n** detecta bananos en cada cuadro y los clasifica en 6 estados de maduración.
2. **ByteTrack** asigna un **ID persistente** a cada banano: predice su movimiento con un filtro de Kalman
   y asocia detecciones por IoU en dos etapas (alta y baja confianza).
3. Con el ID se dibuja la **trayectoria**, se **cuenta una sola vez** cada banano que cruza la línea
   en la dirección elegida y su clase final se decide por **voto mayoritario** entre todos los cuadros
   en que fue visto.
""")

tab_video, tab_camara = st.tabs(["📹 Subir video", "🎥 Cámara en vivo"])

# =====================================================================
# MODO 1: SUBIR VIDEO
# =====================================================================
with tab_video:
    col1, col2 = st.columns([2, 1])
    with col1:
        archivo = st.file_uploader("Suba un video (mp4, mov, avi)",
                                   type=["mp4", "mov", "avi", "mkv"])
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

    if st.button("▶ Procesar video", type="primary", disabled=fuente is None):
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
                direccion=direccion, carpeta_csv=trabajo, traducir=True,
                progreso=lambda f: barra.progress(f, text=f"Detectando y rastreando... {f:.0%}"))
            barra.progress(1.0, text="Listo")

            with st.spinner("Convirtiendo video para el navegador..."):
                video_web = sg.a_h264(res["video"])

            st.session_state["resultado"] = {
                "res": res,
                "video": open(video_web, "rb").read(),
                "csv_resumen": open(res["csv_resumen"], "rb").read(),
                "csv_detecciones": open(res["csv_detecciones"], "rb").read(),
                "tracker": tracker,
            }
        except Exception as e:
            st.error(f"Error al procesar el video: {e}")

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
            mostrar_conteo(res["conteo_por_clase"], "video")

        with st.expander("Resumen por ID (clase final, estabilidad del voto, cuadros visto)"):
            st.dataframe(pd.DataFrame(res["resumen"]), hide_index=True, width="stretch")

        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Video anotado", r["video"], "salida_tracking.mp4", "video/mp4")
        d2.download_button("⬇ CSV resumen por ID", r["csv_resumen"],
                           "resumen_por_id.csv", "text/csv")
        d3.download_button("⬇ CSV detecciones por cuadro", r["csv_detecciones"],
                           "detecciones_por_frame.csv", "text/csv")

# =====================================================================
# MODO 2: CÁMARA EN VIVO
# =====================================================================
with tab_camara:
    st.markdown("Pulse **START**, permita el acceso a la cámara y pase bananos frente a ella "
                "cruzando la línea amarilla. El video procesado se ve aquí mismo.")

    # Un contador (modelo + tracker + conteos) por sesión de navegador.
    # Si se cambia de tracker se crea uno nuevo, porque el tracker se fija al iniciar.
    cv_prev = st.session_state.get("cont_vivo")
    if cv_prev is None or cv_prev.tracker != f"{tracker}.yaml":
        st.session_state["cont_vivo"] = sg.ContadorTracking(
            YOLO(PESOS), tracker=f"{tracker}.yaml", guardar_filas=False, traducir=True)
    cont = st.session_state["cont_vivo"]
    # Los demás parámetros se pueden cambiar en caliente
    cont.conf, cont.linea_rel, cont.direccion, cont.imgsz = conf, linea, direccion, imgsz

    def callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cont.procesar_cuadro(img)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    ctx = webrtc_streamer(
        key="camara",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": ice_servers()},
        video_frame_callback=callback,
        media_stream_constraints={"video": {"width": {"ideal": 640},
                                            "frameRate": {"ideal": 15}},
                                  "audio": False},
        async_processing=True,
    )

    b1, b2 = st.columns([1, 3])
    if b1.button("🔄 Reiniciar conteo"):
        cont.reiniciar()

    panel = st.empty()

    def dibujar_panel():
        est = cont.estado()
        with panel.container():
            m1, m2, m3 = st.columns(3)
            m1.metric("Bananos contados", est["contados"])
            m2.metric("IDs únicos", est["ids_unicos"])
            m3.metric("Cuadros procesados", est["cuadros"])
            st.markdown("**Conteo por estado de maduración**")
            conteo = pd.DataFrame(sorted(est["conteo_por_clase"].items()),
                                  columns=["clase", "cantidad"])
            if len(conteo):
                st.table(conteo.set_index("clase"))
            else:
                st.write("Ningún banano ha cruzado la línea.")

    if ctx.state.playing:
        # Actualiza el panel mientras la cámara está activa
        while ctx.state.playing:
            dibujar_panel()
            time.sleep(0.5)
    else:
        dibujar_panel()
        resumen = cont.resumen()
        if resumen:
            with st.expander("Resumen por ID de la última sesión"):
                df = pd.DataFrame(resumen)
                st.dataframe(df, hide_index=True, width="stretch")
                st.download_button("⬇ CSV resumen por ID (cámara)",
                                   df.to_csv(index=False).encode(),
                                   "resumen_camara.csv", "text/csv")
