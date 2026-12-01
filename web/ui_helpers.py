"""
Módulo: ui_helpers.py
Capa: Presentación (web/)
Descripción: Utilidades compartidas de interfaz para Pyrange, incluyendo carga del logo
y renderizado consistente de marca en barra lateral y encabezados.
"""

from pathlib import Path
from PIL import Image
import streamlit as st

RUTA_WEB = Path(__file__).resolve().parent
RUTA_LOGO = RUTA_WEB / "assets" / "logo_pyrange.png"


def cargar_logo() -> Image.Image | None:
    """Carga el logo de Pyrange si existe en web/assets/logo_pyrange.png."""
    if RUTA_LOGO.exists():
        return Image.open(RUTA_LOGO)
    return None


def renderizar_marca_sidebar(
    logo: Image.Image | None = None,
    width: int = 115,
    subtitulo: str = "Plataforma Web de Minería de Datos",
) -> None:
    """Muestra la identidad de Pyrange en la barra lateral."""
    imagen = logo if logo is not None else cargar_logo()
    with st.sidebar:
        if imagen is not None:
            st.image(imagen, width=width)
        st.markdown("**Pyrange**")
        if subtitulo:
            st.caption(subtitulo)
        st.divider()


def renderizar_encabezado(
    titulo: str,
    descripcion: str | None = None,
    logo: Image.Image | None = None,
    width_logo: int = 72,
    proporcion_columnas: list[int] | None = None,
) -> None:
    """Renderiza el encabezado superior con el logo de Pyrange y el título del módulo."""
    imagen = logo if logo is not None else cargar_logo()
    ratios = proporcion_columnas or [1, 9]

    if imagen is not None:
        col_logo, col_texto = st.columns(ratios, vertical_alignment="center")
        with col_logo:
            st.image(imagen, width=width_logo)
        with col_texto:
            st.title(titulo)
            if descripcion:
                st.markdown(descripcion)
    else:
        st.title(titulo)
        if descripcion:
            st.markdown(descripcion)