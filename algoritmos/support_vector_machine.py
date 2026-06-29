import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

# Ruta al dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "datos_sueno.csv")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"No se encontró el dataset en {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

# --- 1. Entrenamiento de SVC (Clasificación de Fatiga) ---
X_cls_cols = [
    'inactividad_max_noche', 'notificaciones_recibidas_noche', 'pantalla_encendida_notif_noche', 'notificaciones_atendidas_noche',
    'inactividad_max_dia', 'desbloqueos_dia', 'horas_sueno', 'calidad_sueno',
    'actividad_fisica_min', 'nivel_estres_previo', 'horas_pantalla', 'horas_activas'
]
X_cls = df[X_cls_cols]
y_cls = df['fatiga_detectada']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls)

# Escalar para SVC
scaler_cls = StandardScaler()
X_train_c_scaled = scaler_cls.fit_transform(X_train_c)
X_test_c_scaled = scaler_cls.transform(X_test_c)

svc_model = SVC(probability=True, random_state=42)
svc_model.fit(X_train_c_scaled, y_train_c)
svc_accuracy = svc_model.score(X_test_c_scaled, y_test_c)


# --- 2. Entrenamiento de SVR (Regresión de Sueño Ideal) ---
df_ideal = df[df['fatiga_detectada'] == 0]
if df_ideal.empty:
    df_ideal = df

# Características de entrada: nivel de estrés previo, notificaciones nocturnas atendidas y horas activas
X_reg_cols = ['nivel_estres_previo', 'notificaciones_atendidas_noche', 'horas_activas']
X_reg = df_ideal[X_reg_cols]
y_reg = df_ideal['horas_sueno']

# Escalar para SVR
scaler_reg = StandardScaler()
X_reg_scaled = scaler_reg.fit_transform(X_reg)

svr_model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
svr_model.fit(X_reg_scaled, y_reg)


# --- Funciones de Inferencia ---

def predecir_fatiga_svc(inactividad_max_noche: float, notificaciones_recibidas_noche: int, pantalla_encendida_notif_noche: int, notificaciones_atendidas_noche: int, inactividad_max_dia: float, desbloqueos_dia: int, calidad_sueno: int, actividad_fisica_min: int, nivel_estres_previo: int, horas_pantalla: float, horas_activas: float) -> dict:
    """
    Predice si habrá fatiga utilizando Support Vector Classifier (SVC).
    """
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
    
    X_input_scaled = scaler_cls.transform(X_input)
    prediccion = int(svc_model.predict(X_input_scaled)[0])
    probabilidades = svc_model.predict_proba(X_input_scaled)[0]
    prob_fatiga = float(probabilidades[1])
    
    return {
        "prediccion": prediccion,
        "probabilidad_fatiga": prob_fatiga,
        "precision_modelo": svc_accuracy
    }

def predecir_horas_ideales_svr(nivel_estres_previo: int, notificaciones_atendidas_noche: int, horas_activas: float) -> float:
    """
    Predice las horas ideales de sueño usando Support Vector Regression (SVR).
    """
    X_input = pd.DataFrame([{
        'nivel_estres_previo': nivel_estres_previo,
        'notificaciones_atendidas_noche': notificaciones_atendidas_noche,
        'horas_activas': horas_activas
    }])
    
    X_input_scaled = scaler_reg.transform(X_input)
    horas_ideales_pred = float(svr_model.predict(X_input_scaled)[0])
    
    horas_ideales = max(5.0, min(10.0, horas_ideales_pred))
    return round(horas_ideales, 2)
