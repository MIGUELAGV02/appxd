import os
import sys
import pandas as pd
import numpy as np

# Evitar bucle infinito de ventanas en Windows usando variables de entorno
if __name__ == "__main__":
    if os.environ.get("LUMINEIA_RUNNING") != "1":
        import subprocess
        print("Detectado inicio con python app.py. Levantando servidor Streamlit...")
        
        env_copia = os.environ.copy()
        env_copia["LUMINEIA_RUNNING"] = "1"
        
        try:
            subprocess.run(["streamlit", "run", __file__], env=env_copia)
        except Exception as e:
            print(f"Error al iniciar Streamlit de forma automatica: {e}")
            print("Por favor, intenta ejecutar: streamlit run app.py")
        sys.exit()

import streamlit as st
import importlib

# Importar y forzar la recarga de módulos locales para evitar problemas de caché en Streamlit
import algoritmos.arbol_decision
import algoritmos.bosque_aleatorio
import algoritmos.red_neuronal
import algoritmos.regresion
import algoritmos.boosted_trees
import algoritmos.support_vector_machine
import algoritmos.clustering_usuarios

importlib.reload(algoritmos.arbol_decision)
importlib.reload(algoritmos.bosque_aleatorio)
importlib.reload(algoritmos.red_neuronal)
importlib.reload(algoritmos.regresion)
importlib.reload(algoritmos.boosted_trees)
importlib.reload(algoritmos.support_vector_machine)
importlib.reload(algoritmos.clustering_usuarios)

from algoritmos.arbol_decision import predecir_fatiga_dt
from algoritmos.bosque_aleatorio import predecir_fatiga_rf
from algoritmos.red_neuronal import predecir_fatiga_nn
from algoritmos.regresion import predecir_horas_ideales
from algoritmos.boosted_trees import predecir_fatiga_gb
from algoritmos.support_vector_machine import predecir_fatiga_svc, predecir_horas_ideales_svr
from algoritmos.clustering_usuarios import asignar_perfil_usuario

# Configurar pagina de Streamlit
st.set_page_config(
    page_title="LumineIA - Analizador de Bienestar",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos minimalistas tipo texto plano
st.markdown("""
<style>
    .reportview-container {
        font-family: 'Courier New', Courier, monospace;
    }
    h1, h2, h3, h4 {
        font-family: 'Courier New', Courier, monospace;
        text-transform: uppercase;
        border-bottom: 1px dashed #444;
        padding-bottom: 5px;
    }
    .stMetric {
        border: 1px solid #333;
        padding: 10px;
        background-color: #111;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

st.title("LumineIA - Analisis de Telemetria Movil y Bienestar Multimodelo")
st.write("Deteccion de fatiga y calculo de sueno ideal distinguiendo notificaciones ignoradas de microdespertares atendidos mediante Machine Learning.")

# -------------------------------------------------------------
# Barra Lateral (Sidebar)
# -------------------------------------------------------------
st.sidebar.header("Configuracion")

# 1. Carga de Archivo CSV
uploaded_file = st.sidebar.file_uploader(
    "Cargar archivo CSV de telemetria", 
    type=["csv"]
)

# Boton para usar datos de ejemplo
usar_ejemplo = st.sidebar.button("Cargar datos de ejemplo")

# -------------------------------------------------------------
# Preparacion y Analisis de Datos
# -------------------------------------------------------------
df = None

# Generar datos de ejemplo con variables de notificaciones refinadas (10 registros)
if usar_ejemplo and uploaded_file is None:
    ejemplo_data = {
        "inactividad_max_noche": [7.5, 8.0, 6.5, 9.0, 7.0, 8.5, 6.0, 8.2, 7.8, 6.2],
        "notificaciones_recibidas_noche": [10, 5, 12, 4, 15, 6, 8, 3, 11, 7],
        "pantalla_encendida_notif_noche": [6, 3, 7, 2, 8, 3, 4, 1, 5, 4],
        "notificaciones_atendidas_noche": [1, 0, 3, 0, 4, 1, 2, 0, 1, 2], # Microdespertares reales
        "inactividad_max_dia": [2.0, 3.0, 1.5, 4.0, 2.5, 3.2, 2.0, 4.2, 1.8, 2.2],
        "desbloqueos_dia": [40, 25, 60, 20, 75, 30, 45, 15, 50, 35],
        "calidad_sueno": [8, 9, 5, 10, 4, 8, 6, 10, 8, 6],
        "actividad_fisica_min": [30, 45, 15, 60, 20, 50, 30, 90, 40, 25],
        "nivel_estres_previo": [2, 1, 4, 1, 5, 2, 3, 1, 2, 3],
        "horas_pantalla": [5.0, 4.0, 8.0, 3.0, 10.0, 5.5, 7.0, 2.5, 6.0, 6.5],
        "horas_activas": [1.0, 1.5, 0.5, 2.0, 0.8, 1.8, 1.0, 3.0, 1.2, 0.9]
    }
    df = pd.DataFrame(ejemplo_data)
    st.sidebar.success("Datos de ejemplo refinados cargados.")
elif uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        columnas_requeridas = [
            'inactividad_max_noche', 'notificaciones_recibidas_noche', 'pantalla_encendida_notif_noche', 
            'notificaciones_atendidas_noche', 'inactividad_max_dia', 'desbloqueos_dia', 
            'calidad_sueno', 'actividad_fisica_min', 'nivel_estres_previo', 'horas_pantalla', 'horas_activas'
        ]
        columnas_faltantes = [c for c in columnas_requeridas if c not in df.columns]
        if columnas_faltantes:
            st.error(f"El archivo CSV no contiene las columnas necesarias: {columnas_faltantes}")
            df = None
        else:
            if len(df) > 250:
                df = df.iloc[:250]
                st.sidebar.warning("Se acoto el archivo a los primeros 250 registros para velocidad de calculo.")
            else:
                st.sidebar.success(f"CSV cargado con {len(df)} registros.")
    except Exception as e:
        st.error(f"Error al leer el archivo CSV: {e}")

# -------------------------------------------------------------
# Logica de Inferencia por Registros de Telemetria
# -------------------------------------------------------------
if df is not None:
    pred_dt, prob_dt = [], []
    pred_rf, prob_rf = [], []
    pred_nn, prob_nn = [], []
    pred_gb, prob_gb = [], []
    pred_svc, prob_svc = [], []
    ideales_lr = []
    ideales_svr = []
    perfiles = []
    sueno_estimados = []

    # Iterar y realizar inferencias
    for _, row in df.iterrows():
        # Variables de entrada comunes
        in_noche = float(row['inactividad_max_noche'])
        notif_recib = int(row['notificaciones_recibidas_noche'])
        pant_notif = int(row['pantalla_encendida_notif_noche'])
        notif_atend = int(row['notificaciones_atendidas_noche'])
        in_dia = float(row['inactividad_max_dia'])
        des_dia = int(row['desbloqueos_dia'])
        calidad = int(row['calidad_sueno'])
        actividad = int(row['actividad_fisica_min'])
        estres = int(row['nivel_estres_previo'])
        pantalla = float(row['horas_pantalla'])
        activas = float(row['horas_activas'])

        # 1) Árbol de Decisión
        res_dt = predecir_fatiga_dt(in_noche, notif_recib, pant_notif, notif_atend, in_dia, des_dia, calidad, actividad, estres, pantalla, activas)
        pred_dt.append(res_dt["prediccion"])
        prob_dt.append(res_dt["probabilidad_fatiga"])
        sueno_estimados.append(res_dt["horas_sueno_estimadas"])

        # 2) Random Forest
        res_rf = predecir_fatiga_rf(in_noche, notif_recib, pant_notif, notif_atend, in_dia, des_dia, calidad, actividad, estres, pantalla, activas)
        pred_rf.append(res_rf["prediccion"])
        prob_rf.append(res_rf["probabilidad_fatiga"])

        # 3) Red Neuronal (MLP)
        res_nn = predecir_fatiga_nn(in_noche, notif_recib, pant_notif, notif_atend, in_dia, des_dia, calidad, actividad, estres, pantalla, activas)
        pred_nn.append(res_nn["prediccion"])
        prob_nn.append(res_nn["probabilidad_fatiga"])

        # 4) Gradient Boosting Classifier
        res_gb = predecir_fatiga_gb(in_noche, notif_recib, pant_notif, notif_atend, in_dia, des_dia, calidad, actividad, estres, pantalla, activas)
        pred_gb.append(res_gb["prediccion"])
        prob_gb.append(res_gb["probabilidad_fatiga"])

        # 5) Support Vector Classifier (SVC)
        res_svc = predecir_fatiga_svc(in_noche, notif_recib, pant_notif, notif_atend, in_dia, des_dia, calidad, actividad, estres, pantalla, activas)
        pred_svc.append(res_svc["prediccion"])
        prob_svc.append(res_svc["probabilidad_fatiga"])

        # 6) Regresión Lineal
        ideal_lr = predecir_horas_ideales(estres, notif_atend, activas)
        ideales_lr.append(ideal_lr)

        # 7) Support Vector Regression (SVR)
        ideal_svr = predecir_horas_ideales_svr(estres, notif_atend, activas)
        ideales_svr.append(ideal_svr)

        # 8) K-Means Clustering (Perfil de usuario)
        perfil = asignar_perfil_usuario(in_noche, des_dia)
        perfiles.append(perfil)

    # Inyectar resultados al DataFrame
    df["sueno_estimado"] = sueno_estimados
    df["sueno_ideal_lr"] = ideales_lr
    df["sueno_ideal_svr"] = ideales_svr
    df["Perfil Usuario"] = perfiles
    
    df["Fatiga DT"] = ["FATIGA" if p == 1 else "OK" for p in pred_dt]
    df["Fatiga RF"] = ["FATIGA" if p == 1 else "OK" for p in pred_rf]
    df["Fatiga NN"] = ["FATIGA" if p == 1 else "OK" for p in pred_nn]
    df["Fatiga GB"] = ["FATIGA" if p == 1 else "OK" for p in pred_gb]
    df["Fatiga SVC"] = ["FATIGA" if p == 1 else "OK" for p in pred_svc]
    
    df["prob_fatiga_dt"] = [p * 100 for p in prob_dt]
    df["prob_fatiga_rf"] = [p * 100 for p in prob_rf]
    df["prob_fatiga_nn"] = [p * 100 for p in prob_nn]
    df["prob_fatiga_gb"] = [p * 100 for p in prob_gb]
    df["prob_fatiga_svc"] = [p * 100 for p in prob_svc]

    # Metricas globales
    total_noches = len(df)
    promedio_sueno = df['sueno_estimado'].mean()
    promedio_ideales_svr = df['sueno_ideal_svr'].mean()
    promedio_atendidas_noche = df['notificaciones_atendidas_noche'].mean()
    promedio_notif_totales = df['notificaciones_recibidas_noche'].mean()
    promedio_pantalla_notif = df['pantalla_encendida_notif_noche'].mean()
    tasa_fatiga_nn = sum(pred_nn) / total_noches
    perfil_predominante = df["Perfil Usuario"].mode()[0]

    # Generar sugerencia agregada basada en Red Neuronal y SVR
    diferencia_global = promedio_ideales_svr - promedio_sueno
    if tasa_fatiga_nn > 0.4:
        if diferencia_global > 0.5:
            recomendacion_global = (
                f"Alerta: Se detecto riesgo de fatiga en el {tasa_fatiga_nn*100:.0f}% de las noches analizadas. "
                f"Tu sueno real estimado (descontando notificaciones atendidas) es {promedio_sueno:.2f}h, pero tu requerimiento ideal es de {promedio_ideales_svr:.2f}h. "
                f"Perfil predominante: '{perfil_predominante}'."
            )
        else:
            recomendacion_global = (
                f"Alerta: Tasa de fatiga del {tasa_fatiga_nn*100:.0f}%. Aunque duermes {promedio_sueno:.2f}h, "
                f"atiendes el celular {promedio_atendidas_noche:.1f} veces por noche. Configura el modo 'No Molestar' para evitar microdespertares."
            )
    else:
        recomendacion_global = (
            f"Excelente balance. Lograste filtrar la luz de notificaciones ignoradas en la pantalla "
            f"({promedio_pantalla_notif - promedio_atendidas_noche:.1f} veces de media) manteniendo un sueno real estable de {promedio_sueno:.2f}h."
        )

    # -------------------------------------------------------------
    # Impresion en Consola del Servidor (Sin Emojis)
    # -------------------------------------------------------------
    print("\n========================================================")
    print("[LumineIA - Telemetria Refinada] PROCESAMIENTO POR LOTES")
    print("========================================================")
    print(f"Registros Procesados: {total_noches}")
    print(f"Promedio Notificaciones Nocturnas Recibidas: {promedio_notif_totales:.2f}")
    print(f"Promedio Pantalla Encendida por Notificacion: {promedio_pantalla_notif:.2f}")
    print(f"Promedio Microdespertares Atendidos (Interrupciones): {promedio_atendidas_noche:.2f}")
    print(f"Promedio Horas Sueno Real Calculado: {promedio_sueno:.2f}h")
    print(f"Promedio Horas Sueno Ideales (SVR): {promedio_ideales_svr:.2f}h")
    print(f"Tasa Fatiga (Red Neuronal MLP): {tasa_fatiga_nn*100:.1f}%")
    print(f"Perfil de Usuario Predominante: {perfil_predominante}")
    print(f"Recomendacion de Bienestar: {recomendacion_global}")
    print("========================================================\n")

    # -------------------------------------------------------------
    # Panel de Resultados en Streamlit
    # -------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Noches", f"{total_noches}")
    with col2:
        st.metric("Sueño Real Promedio", f"{promedio_sueno:.2f}h")
    with col3:
        st.metric("Microdespertares Atendidos", f"{promedio_atendidas_noche:.1f} veces")
    with col4:
        st.metric("Perfil Predominante", perfil_predominante)

    st.subheader("Explicacion del Analisis Fino de Telemetria Nocturna")
    st.markdown("""
    Para discriminar de manera 100% veridica las interrupciones del sueno, el algoritmo analiza:
    1.  **Notificaciones Recibidas:** Total de avisos que llegaron a la terminal durante la noche.
    2.  **Pantalla Encendida por Notif:** Cuantas de esas notificaciones activaron visualmente la pantalla (causando luz azul de fondo pero sin despertar necesariamente al usuario).
    3.  **Microdespertares Atendidos (Interrupciones Reales):** Veces que el usuario encendio y **desbloqueo/atendio** activamente el movil. Solo estas ultimas restan tiempo de sueno real (-15 mins / 0.25h por interrupcion) en el analisis de los modelos.
    """)

    st.info(recomendacion_global)

    # -------------------------------------------------------------
    # SECCIÓN DE GRÁFICOS SEPARADOS E IDENTIFICADOS
    # -------------------------------------------------------------
    st.subheader("Graficos Comparativos Separados e Identificados")

    # --- Fila 1: Modelos de Regresión (Horas de Sueño) ---
    st.markdown("### I. Estimacion y Prediccion de Horas de Sueno")
    col_reg1, col_reg2 = st.columns(2)

    with col_reg1:
        st.markdown("#### Grafico A: Modelo de Regresion Lineal Multivariable")
        st.write("Aclara la relacion entre el sueno real calculado y las horas ideales sugeridas por la Regresion Lineal (que evalua estres, interrupciones reales atendidas y actividad).")
        chart_lr = pd.DataFrame()
        chart_lr["Noche"] = [f"Noche {i+1}" for i in range(total_noches)]
        chart_lr.set_index("Noche", inplace=True)
        chart_lr["Sueño Real Calculado (h)"] = df["sueno_estimado"].values
        chart_lr["Sueño Ideal Sugerido (LR)"] = df["sueno_ideal_lr"].values
        st.line_chart(chart_lr)

    with col_reg2:
        st.markdown("#### Grafico B: Modelo de Support Vector Regression (SVR)")
        st.write("Aclara la relacion del sueno real calculado contra el regresor no lineal SVR, el cual disminuye el impacto de valores anomalos (como desvelos aislados) en su prediccion.")
        chart_svr = pd.DataFrame()
        chart_svr["Noche"] = [f"Noche {i+1}" for i in range(total_noches)]
        chart_svr.set_index("Noche", inplace=True)
        chart_svr["Sueño Real Calculado (h)"] = df["sueno_estimado"].values
        chart_svr["Sueño Ideal Sugerido (SVR)"] = df["sueno_ideal_svr"].values
        st.line_chart(chart_svr)

    # --- Fila 2: Modelos Clasificadores de Fatiga ---
    st.markdown("### II. Analisis de Probabilidad de Fatiga por Clasificador")
    col_cls1, col_cls2, col_cls3 = st.columns(3)

    with col_cls1:
        st.markdown("#### Grafico C: Clasificadores de Arboles (DT y RF)")
        st.write("Muestra y compara la probabilidad de fatiga entre el Arbol de Decision y el Random Forest en base al comportamiento diario y nocturno.")
        chart_tree = pd.DataFrame()
        chart_tree["Noche"] = [f"Noche {i+1}" for i in range(total_noches)]
        chart_tree.set_index("Noche", inplace=True)
        chart_tree["Arbol de Decision (%)"] = df["prob_fatiga_dt"].values
        chart_tree["Random Forest (%)"] = df["prob_fatiga_rf"].values
        st.line_chart(chart_tree)

    with col_cls2:
        st.markdown("#### Grafico D: Red Neuronal Perceptron (MLP)")
        st.write("Muestra la curva de fatiga del MLP. Este modelo pondera de forma no lineal los microdespertares y el estres para detectar fatiga cronica.")
        chart_nn = pd.DataFrame()
        chart_nn["Noche"] = [f"Noche {i+1}" for i in range(total_noches)]
        chart_nn.set_index("Noche", inplace=True)
        chart_nn["Red Neuronal MLP (%)"] = df["prob_fatiga_nn"].values
        st.line_chart(chart_nn)

    with col_cls3:
        st.markdown("#### Grafico E: Gradient Boosting y SVC (Modelos de Soporte)")
        st.write("Grafica y compara los dos clasificadores robustos. Muestra la respuesta del ensamble secuencial (GB) y el separador geometrico (SVC).")
        chart_adv = pd.DataFrame()
        chart_adv["Noche"] = [f"Noche {i+1}" for i in range(total_noches)]
        chart_adv.set_index("Noche", inplace=True)
        chart_adv["Gradient Boosting (%)"] = df["prob_fatiga_gb"].values
        chart_adv["Support Vector (SVC) (%)"] = df["prob_fatiga_svc"].values
        st.line_chart(chart_adv)

    # Tabla de datos detallada
    st.subheader("Desglose Detallado de Predicciones y Telemetria")
    columnas_tabla = [
        'inactividad_max_noche', 'pantalla_encendida_notif_noche', 'notificaciones_atendidas_noche', 
        'sueno_estimado', 'sueno_ideal_svr', 'Perfil Usuario', 'Fatiga NN', 'Fatiga GB', 'Fatiga SVC'
    ]
    st.dataframe(df[columnas_tabla].rename(columns={
        'inactividad_max_noche': 'Inactividad Noche (h)',
        'pantalla_encendida_notif_noche': 'Pantalla encendida por Notif',
        'notificaciones_atendidas_noche': 'Microdespertares Atendidos',
        'sueno_estimado': 'Sueño Real (h)',
        'sueno_ideal_svr': 'Sueño Ideal SVR (h)',
        'Perfil Usuario': 'Perfil K-Means',
        'Fatiga NN': 'Fatiga Red Neuronal',
        'Fatiga GB': 'Fatiga Grad. Boosting',
        'Fatiga SVC': 'Fatiga Support Vector'
    }))

else:
    st.info("Carga un archivo CSV desde la barra lateral o haz clic en 'Cargar datos de ejemplo' para visualizar el analisis y las graficas.")
