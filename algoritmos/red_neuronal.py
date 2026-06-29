import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# Ruta al dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "datos_sueno.csv")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"No se encontró el dataset en {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

# Características (X) y Objetivo (y)
X_cols = [
    'inactividad_max_noche', 'notificaciones_recibidas_noche', 'pantalla_encendida_notif_noche', 'notificaciones_atendidas_noche',
    'inactividad_max_dia', 'desbloqueos_dia', 'horas_sueno', 'calidad_sueno',
    'actividad_fisica_min', 'nivel_estres_previo', 'horas_pantalla', 'horas_activas'
]
X = df[X_cols]
y = df['fatiga_detectada']

# Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Escalar características (esencial para Redes Neuronales)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Entrenar la Red Neuronal (Multi-Layer Perceptron)
nn_model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)
nn_model.fit(X_train_scaled, y_train)

# Calcular precisión
accuracy = nn_model.score(X_test_scaled, y_test)

def predecir_fatiga_nn(inactividad_max_noche: float, notificaciones_recibidas_noche: int, pantalla_encendida_notif_noche: int, notificaciones_atendidas_noche: int, inactividad_max_dia: float, desbloqueos_dia: int, calidad_sueno: int, actividad_fisica_min: int, nivel_estres_previo: int, horas_pantalla: float, horas_activas: float) -> dict:
    """
    Predice si habrá fatiga usando el modelo de Red Neuronal (MLP) basándose en telemetría fina.
    """
    # Estimación del sueño real: inactividad nocturna restando solo las notificaciones atendidas
    horas_sueno = max(3.5, min(9.5, inactividad_max_noche - (notificaciones_atendidas_noche * 0.25)))
    
    X_input = pd.DataFrame([{
        'inactividad_max_noche': inactividad_max_noche,
        'notificaciones_recibidas_noche': notificaciones_recibidas_noche,
        'pantalla_encendida_notif_noche': pantalla_encendida_notif_noche,
        'notificaciones_atendidas_noche': notificaciones_atendidas_noche,
        'inactividad_max_dia': inactividad_max_dia,
        'desbloqueos_dia': desbloqueos_dia,
        'horas_sueno': horas_sueno,
        'calidad_sueno': calidad_sueno,
        'actividad_fisica_min': actividad_fisica_min,
        'nivel_estres_previo': nivel_estres_previo,
        'horas_pantalla': horas_pantalla,
        'horas_activas': horas_activas
    }])
    
    # Escalar datos de entrada con el mismo transformador
    X_input_scaled = scaler.transform(X_input)
    
    prediccion = int(nn_model.predict(X_input_scaled)[0])
    probabilidades = nn_model.predict_proba(X_input_scaled)[0]
    prob_fatiga = float(probabilidades[1])
    
    return {
        "prediccion": prediccion,
        "probabilidad_fatiga": prob_fatiga,
        "precision_modelo": accuracy,
        "horas_sueno_estimadas": horas_sueno
    }
