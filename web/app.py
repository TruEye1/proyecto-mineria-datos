"""
Módulo: app.py
Capa: Presentación (web/)
Descripción: Punto de entrada principal de la plataforma web Pyrange de Minería de Datos.
Inicializa el estado de la sesión y presenta el flujo de trabajo modular.
"""

import sys
from pathlib import Path
import streamlit as st

RUTA_RAIZ = Path(__file__).resolve().parent.parent
if str(RUTA_RAIZ) not in sys.path:
    sys.path.insert(0, str(RUTA_RAIZ))

from web.ui_helpers import cargar_logo, renderizar_marca_sidebar, renderizar_encabezado


def inicializar_estado_sesion() -> None:
    """Inicializa todas las claves compartidas entre páginas sin sobrescribir datos vigentes."""
    estados_por_defecto = {
        "df_original": None,
        "df_limpio": None,
        "metadata_archivo": None,
        "resumen_limpieza": None,
        "modelos_arbol": [],
        "historial_asociacion": [],
        "reglas_actual": None,
        "reglas_asociacion": None,
        "config_asociacion": None,
    }
    for clave, valor_inicial in estados_por_defecto.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor_inicial


def main() -> None:
    """Renderiza el tablero de estado inicial del pipeline y la guía de navegación."""
    logo = cargar_logo()

    st.set_page_config(
        page_title="Pyrange — Plataforma Web de Minería de Datos",
        page_icon=logo if logo is not None else "🐍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Garantiza que el estado exista incluso al entrar por primera vez en la raíz.
    inicializar_estado_sesion()
    renderizar_marca_sidebar(
        logo=logo,
        width=120,
        subtitulo="Minería de Datos · Python + Streamlit",
    )
    renderizar_encabezado(
        titulo="Pyrange",
        descripcion=(
            "Plataforma web de **Minería de Datos** diseñada bajo una arquitectura modular de "
            "dos capas (Procesamiento y Presentación) e inspirada en el flujo visual de "
            "Orange Data Mining."
        ),
        logo=logo,
        width_logo=115,
        proporcion_columnas=[1, 6],
    )

    st.divider()

    st.subheader("Estado Actual del Pipeline de Datos")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        meta = st.session_state.get("metadata_archivo")
        if st.session_state.get("df_original") is not None and meta:
            st.success(
                f"1. Dataset Cargado\n\n"
                f"`{meta.get('nombre_archivo', 'archivo.csv')}` "
                f"({meta.get('filas', 0)} filas × {meta.get('columnas', 0)} cols)"
            )
        else:
            st.info("1. Carga de Datos (RF1)\n\nPendiente de cargar archivo CSV.")

    with col2:
        df_limpio = st.session_state.get("df_limpio")
        if df_limpio is not None:
            st.success(
                f"2. Datos Limpios (RF2)\n\n"
                f"Listo ({df_limpio.shape[0]} filas × {df_limpio.shape[1]} cols)"
            )
        else:
            st.warning("2. Limpieza Automática (RF2)\n\nPendiente de ejecutar limpieza.")

    with col3:
        n_modelos = len(st.session_state.get("modelos_arbol", []))
        if n_modelos > 0:
            st.success(f"3. Árboles de Decisión (RF3)\n\n{n_modelos} modelo(s) guardado(s).")
        else:
            st.warning("3. Árbol de Decisión (RF3)\n\nSin modelos entrenados.")

    with col4:
        reglas_rf4 = st.session_state.get("reglas_asociacion")
        if reglas_rf4 is not None and not reglas_rf4.empty:
            n_reglas = len(reglas_rf4)
            st.success(f"4. Asociación (RF4)\n\n{n_reglas} regla(s) generada(s).")
        elif reglas_rf4 is not None:
            st.warning("4. Asociación (RF4)\n\n0 reglas encontradas con los parámetros actuales.")
        else:
            st.warning("4. Reglas de Asociación (RF4)\n\nSin reglas calculadas.")

    st.divider()

    st.subheader("Módulos del Sistema")
    st.markdown(
        """
        Utiliza el menú lateral izquierdo para recorrer secuencialmente los módulos de trabajo:
        1. Carga y Limpieza (RF1 y RF2): Validación técnica de archivos CSV y preprocesamiento automático.
        2. Árbol de Decisión (RF3): Entrenamiento supervisado, ajuste de hiperparámetros y gestión de modelos.
        3. Reglas de Asociación (RF4): Descubrimiento de patrones frecuentes mediante algoritmos Apriori y FP-Growth.
        4. Dashboard e Informes (RF5 y RF6): Visualización interactiva y exportación de reporte ejecutivo en HTML.
        """
    )


if __name__ == "__main__":
    main()