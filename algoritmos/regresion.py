import os
import pandas as pd
from sklearn.linear_model import LinearRegression

# Ruta al dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "datos_sueno.csv")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"No se encontró el dataset en {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

# Entrenar regresión en registros sin fatiga para obtener las horas de sueño "ideales"
df_ideal = df[df['fatiga_detectada'] == 0]
if df_ideal.empty:
    df_ideal = df

# Características de entrada para la regresión: estrés previo, notificaciones nocturnas atendidas y horas activas
X = df_ideal[['nivel_estres_previo', 'notificaciones_atendidas_noche', 'horas_activas']]
y = df_ideal['horas_sueno']

# 2. Entrenar el modelo de Regresión Lineal
regression_model = LinearRegression()
regression_model.fit(X, y)

def predecir_horas_ideales(nivel_estres_previo: int, notificaciones_atendidas_noche: int, horas_activas: float) -> float:
    """
    Predice las horas ideales de sueño en función del nivel de estrés, las notificaciones nocturnas atendidas y las horas activas.
    """
    X_input = pd.DataFrame([{
        'nivel_estres_previo': nivel_estres_previo,
        'notificaciones_atendidas_noche': notificaciones_atendidas_noche,
        'horas_activas': horas_activas
    }])
    
    horas_ideales_pred = float(regression_model.predict(X_input)[0])
    
    # Acotar a un rango biológico humano realista (5 a 10 horas)
    horas_ideales = max(5.0, min(10.0, horas_ideales_pred))
    return round(horas_ideales, 2)
