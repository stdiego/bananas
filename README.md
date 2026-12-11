# Contador de bananos por maduración: YOLO11 + ByteTrack

Aplicación web que detecta bananos, los sigue con **ByteTrack**, dibuja sus trayectorias y cuenta cuántos de cada estado de maduración cruzan una línea. La clase de cada banano se decide por voto mayoritario.

Tiene dos modos (pestañas):
- **Subir video:** procesa un archivo y permite descargar el video anotado y los CSV.
- **Cámara en vivo:** procesa la webcam en tiempo real, con el conteo actualizándose en pantalla.

Clases: `freshripe`, `freshunripe`, `overripe`, `ripe`, `rotten`, `unripe`.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `app.py` | Interfaz web (Streamlit) |
| `seguimiento.py` | Detección + seguimiento + conteo (el mismo módulo del notebook) |
| `best.pt` | **Debe agregarlo usted**: pesos YOLO11n entrenados |
| `ejemplo.mp4` | Opcional: video de ejemplo (por ejemplo, `banda.mp4` generado en el notebook) |
| `requirements.txt` | Librerías de Python (PyTorch en versión solo CPU) |
| `packages.txt` | Paquetes del sistema (`ffmpeg` para el video en el navegador) |

## Probar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Desplegar en Streamlit Community Cloud

1. Agregue `best.pt` a esta carpeta (y si quiere, `ejemplo.mp4`).
2. Cree un repositorio **público** en GitHub y suba todos los archivos de esta carpeta.
3. Entre a https://share.streamlit.io, inicie sesión con GitHub y pulse **Create app**.
4. Elija el repositorio, la rama `main` y el archivo `app.py`.
5. En **Advanced settings**, elija Python 3.11 o 3.12.
6. Pulse **Deploy**. La primera instalación tarda unos minutos y luego queda una URL `https://<nombre>.streamlit.app`.

## Cámara en vivo en Streamlit Cloud (servidor TURN)

En local (`streamlit run app.py`) la cámara funciona sin configurar nada.

En Streamlit Community Cloud la conexión de la cámara (WebRTC) necesita un **servidor TURN**. La app usa el de Twilio si encuentra sus credenciales:

1. Cree una cuenta en https://www.twilio.com y copie el **Account SID** y el **Auth Token** de la consola. Revise las condiciones de su plan.
2. En Streamlit Cloud: **Manage app → Settings → Secrets**, y pegue:

```toml
TWILIO_ACCOUNT_SID = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
TWILIO_AUTH_TOKEN = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

3. Guarde y reinicie la app. Nunca suba estas credenciales al repositorio de GitHub.

Sin esas credenciales la pestaña de cámara aparece, pero normalmente no logra conectarse desde la nube.

## Controles

| Control | Qué hace |
|---|---|
| Tracker | ByteTrack o BoT-SORT |
| Confianza mínima | Umbral del detector. ByteTrack usa las cajas entre 0.1 y 0.25 en su segunda asociación |
| Posición de la línea | Dónde va la línea vertical de conteo (fracción del ancho) |
| Dirección de conteo | Izquierda → derecha, derecha → izquierda o ambas |
| Duración máxima (video) | Recorta el video para que el servidor no se sature |
| Resolución de inferencia (cámara) | Menor = más fluido; mayor = detecta mejor objetos pequeños |

## Notas

- El servidor gratuito solo tiene CPU, así que procesa mucho más lento que Colab con GPU. Use videos cortos (la app recorta a 20 s por defecto y reduce la resolución a 960 px de ancho).
- Si la app se queda sin memoria, reinícela desde **Manage app → Reboot**.
- En la nube la cámara va a pocos cuadros por segundo (solo CPU). Para la demostración en clase la opción más fluida es correr la app en el portátil.
- Si la app pasa unos días sin visitas, Streamlit la suspende. Ábrala antes de la exposición para despertarla.
