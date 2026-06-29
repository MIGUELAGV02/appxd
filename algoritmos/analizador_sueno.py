import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

# -------------------------------------------------------------
# Carga y Preparación del Dataset
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "datos_sueno.csv")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"El dataset 'datos_sueno.csv' no fue encontrado en {DATASET_PATH}. "
        f"Por favor, ejecuta primero el script 'seeder_sueno.py' para generarlo."
    )

# Cargar dataset
df = pd.read_csv(DATASET_PATH)

# -------------------------------------------------------------
# Entrenamiento de Modelos
# -------------------------------------------------------------

# A. Clasificación de Fatiga (Decision Tree & Random Forest)
# Características (X) y Target (y)
X_cls = df[['horas_sueno', 'calidad_sueno', 'actividad_fisica_min', 'nivel_estres_previo', 'horas_pantalla']]
y_cls = df['fatiga_detectada']

# División entrenamiento y validación (80% / 20%)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

# 1. Árbol de Decisión
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train_c, y_train_c)

# 2. Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_model.fit(X_train_c, y_train_c)

# B. Regresión para horas de sueño ideales según el estrés
# Para predecir las horas de sueño "ideales", entrenamos la regresión utilizando
# el subconjunto de datos donde el usuario reportó NO tener fatiga detectada.
df_ideal = df[df['fatiga_detectada'] == 0]
if df_ideal.empty:
    df_ideal = df  # Fallback si no hay registros sin fatiga

X_reg = df_ideal[['nivel_estres_previo']]
y_reg = df_ideal['horas_sueno']

# 3. Regresión Lineal
regression_model = LinearRegression()
regression_model.fit(X_reg, y_reg)


# -------------------------------------------------------------
# Métricas de Precisión (Log de inicialización del modelo)
# -------------------------------------------------------------
dt_acc = dt_model.score(X_test_c, y_test_c)
rf_acc = rf_model.score(X_test_c, y_test_c)

print(f"--- Modelos de LumineIA Inicializados Exitosamente ---")
print(f"Exactitud Árbol de Decisión (Clasificación Fatiga): {dt_acc * 100:.2f}%")
print(f"Exactitud Random Forest (Clasificación Fatiga): {rf_acc * 100:.2f}%")
print(f"Regresión Lineal entrenada (Coeficiente estrés: {regression_model.coef_[0]:.4f})")
print(f"------------------------------------------------------")


# -------------------------------------------------------------
# Función Principal de Predicción de Bienestar
# -------------------------------------------------------------
def predecir_bienestar(datos_usuario: dict) -> dict:
    """
    Recibe un diccionario con los datos del usuario, ejecuta las predicciones
    de fatiga y horas de sueño ideales, y devuelve una recomendación proactiva.

    Parámetros:
    datos_usuario (dict): Claves esperadas:
        - horas_sueno (float): Horas dormidas la noche anterior.
        - calidad_sueno (int): Escala de 1 a 10 de la calidad de sueño.
        - actividad_fisica_min (int): Minutos de actividad física diarios.
        - nivel_estres_previo (int): Nivel de estrés del día previo (1 a 5).
        - horas_pantalla (float): Horas de exposición a pantallas.

    Retorna:
        dict: Resultados de predicciones y recomendación personalizada (consejo).
    """
    # Manejo de valores por defecto e imputación segura
    horas_sueno = float(datos_usuario.get('horas_sueno', 7.0))
    calidad_sueno = int(datos_usuario.get('calidad_sueno', 6))
    actividad_fisica_min = int(datos_usuario.get('actividad_fisica_min', 30))
    nivel_estres_previo = int(datos_usuario.get('nivel_estres_previo', 2))
    horas_pantalla = float(datos_usuario.get('horas_pantalla', 5.0))

    # Estructurar entrada para clasificación
    input_data = pd.DataFrame([{
        'horas_sueno': horas_sueno,
        'calidad_sueno': calidad_sueno,
        'actividad_fisica_min': actividad_fisica_min,
        'nivel_estres_previo': nivel_estres_previo,
        'horas_pantalla': horas_pantalla
    }])

    # 1. Predicción de fatiga con ambos modelos
    fatiga_dt = int(dt_model.predict(input_data)[0])
    fatiga_rf = int(rf_model.predict(input_data)[0])
    prob_fatiga_rf = float(rf_model.predict_proba(input_data)[0][1])

    # 2. Predicción de horas de sueño ideales según el nivel de estrés previo
    # Se pasa como un array de dos dimensiones
    horas_ideales_pred = float(regression_model.predict([[nivel_estres_previo]])[0])
    
    # Limitar las horas de sueño calculadas a límites humanos realistas (e.g. 5 a 10 horas)
    horas_ideales = max(5.0, min(10.0, horas_ideales_pred))

    # 3. Generación de recomendaciones proactivas
    diferencia_horas = horas_ideales - horas_sueno
    
    # Damos prioridad al Random Forest por su estabilidad y ensamble
    riesgo_fatiga = fatiga_rf == 1

    if riesgo_fatiga:
        if diferencia_horas > 0.5:
            consejo = (
                f"Se detecta riesgo de fatiga. Dormiste {horas_sueno:.1f} horas, pero tus "
                f"horas ideales calculadas según tu nivel de estrés ({nivel_estres_previo}) son {horas_ideales:.1f} horas. "
                f"Sugerimos acostarte más temprano hoy y reducir pantallas antes de dormir ({horas_pantalla:.1f}h)."
            )
        else:
            consejo = (
                f"Advertencia de fatiga detectada. Aunque dormiste cerca de tu rango, tus niveles de estrés ({nivel_estres_previo}) "
                f"y horas de pantalla ({horas_pantalla:.1f}h) aumentan la fatiga. Realiza breves pausas de relajación."
            )
    else:
        if diferencia_horas > 1.0:
            consejo = (
                f"Buen descanso hoy, pero ten cuidado: dormiste {horas_sueno:.1f}h, mientras que para tu nivel de estrés "
                f"({nivel_estres_previo}) se recomiendan {horas_ideales:.1f}h de sueño. Intenta compensarlo esta noche."
            )
        else:
            consejo = "Excelente equilibrio. Tus hábitos de sueño y niveles de estrés están alineados. ¡Sigue así!"

    return {
        "fatiga_detectada_dt": fatiga_dt,
        "fatiga_detectada_rf": fatiga_rf,
        "probabilidad_fatiga": prob_fatiga_rf,
        "horas_sueno_ideales": round(horas_ideales, 2),
        "horas_sueno_actuales": horas_sueno,
        "calidad_sueno": calidad_sueno,
        "nivel_estres_previo": nivel_estres_previo,
        "horas_pantalla": horas_pantalla,
        "consejo": consejo
    }
