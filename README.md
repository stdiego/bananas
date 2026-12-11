# Contador de bananos por maduración: YOLO11 + ByteTrack

Aplicación web que detecta bananos en un video, los sigue con **ByteTrack**, dibuja sus trayectorias y cuenta cuántos de cada estado de maduración cruzan una línea. La clase de cada banano se decide por voto mayoritario.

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

## Notas

- El servidor gratuito solo tiene CPU, así que procesa mucho más lento que Colab con GPU. Use videos cortos (la app recorta a 20 s por defecto y reduce la resolución a 960 px de ancho).
- Si la app se queda sin memoria, reinícela desde **Manage app → Reboot**.
- Si la app pasa unos días sin visitas, Streamlit la suspende. Ábrala antes de la exposición para despertarla.
