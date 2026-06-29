import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Ruta al dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "datos_sueno.csv")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"No se encontró el dataset en {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

# Seleccionar características clave para agrupar el cronotipo/comportamiento:
# 1) Inactividad nocturna (indicador de descanso)
# 2) Desbloqueos diurnos (nivel de uso del móvil y actividad durante el día)
X = df[['inactividad_max_noche', 'desbloqueos_dia']]

# Escalar para KMeans
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Entrenar K-Means con 3 clusters (Perfiles de bienestar)
kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_model.fit(X_scaled)

# Mapear clusters a perfiles basados en los centroides
centroides = kmeans_model.cluster_centers_

perfiles_map = {}
for i, centroide in enumerate(centroides):
    # centroide[0]: inactividad_max_noche, centroide[1]: desbloqueos_dia (datos escalados)
    if centroide[0] < -0.2:
        perfiles_map[i] = "Desvelo Frecuente (Buho)"
    elif centroide[1] > 0.3:
        perfiles_map[i] = "Activo / Dependencia Digital"
    else:
        perfiles_map[i] = "Descansador Consistente (Alondra)"

def asignar_perfil_usuario(inactividad_max_noche: float, desbloqueos_dia: int) -> str:
    """
    Asigna un perfil de usuario (clúster) en función de sus hábitos de pantalla diurnos y nocturnos.
    """
    X_input = pd.DataFrame([{
        'inactividad_max_noche': inactividad_max_noche,
        'desbloqueos_dia': desbloqueos_dia
    }])
    X_input_scaled = scaler.transform(X_input)
    
    cluster_pred = int(kmeans_model.predict(X_input_scaled)[0])
    return perfiles_map.get(cluster_pred, "Perfil Desconocido")
