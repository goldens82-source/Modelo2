# Asset Metrics — Streamlit (single-file deployment)

Versión corregida para Streamlit Community Cloud.

Todos los cálculos financieros están integrados directamente en `app.py`, por lo que no depende de una carpeta `src/`.

## Estructura que debe existir en la raíz del repositorio

- `app.py`
- `requirements.txt`
- `README.md`

## Despliegue

En Streamlit Community Cloud selecciona `app.py` como Main file path.

Si reemplazas una versión anterior, elimina o sobrescribe el `app.py` previo y reinicia/reboot la aplicación.
