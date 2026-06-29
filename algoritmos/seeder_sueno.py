import pandas as pd
import numpy as np
import os

def generate_sleep_data(n_samples=250):
    np.random.seed(42)
    
    # 1. Telemetría de Pantalla y Notificaciones Nocturnas (10 PM a 8 AM)
    # inactividad_max_noche: Mayor período continuo sin usar el móvil en la noche (horas)
    inactividad_max_noche = np.random.uniform(5.5, 9.5, n_samples)
    
    # notificaciones_recibidas_noche: Total notificaciones que llegaron en la noche
    notificaciones_recibidas_noche = np.random.randint(2, 18, n_samples)
    
    # pantalla_encendida_notif_noche: Veces que la pantalla se prendió sola por notificación (sin interacción del usuario)
    # Por ejemplo, una fracción de las notificaciones recibidas
    pantalla_encendida_notif_noche = []
    for i in range(n_samples):
        pantalla_encendida_notif_noche.append(
            np.random.randint(1, max(2, notificaciones_recibidas_noche[i] // 2))
        )
    pantalla_encendida_notif_noche = np.array(pantalla_encendida_notif_noche)
    
    # notificaciones_atendidas_noche: Veces que la pantalla se encendió y el usuario SÍ interactuó/atendió (microdespertares reales)
    notificaciones_atendidas_noche = []
    for i in range(n_samples):
        # Si se encendió la pantalla, el usuario atiende algunas veces.
        # A mayor estrés, más probabilidad de atender el móvil a mitad de noche (insomnio).
        estres_factor = np.random.randint(0, 3)
        atendidas = np.random.randint(0, min(4, pantalla_encendida_notif_noche[i] + estres_factor))
        notificaciones_atendidas_noche.append(atendidas)
    notificaciones_atendidas_noche = np.array(notificaciones_atendidas_noche)
    
    # 2. Telemetría Diurna (8 AM a 10 PM)
    inactividad_max_dia = np.random.uniform(1.0, 4.5, n_samples)
    desbloqueos_dia = np.random.randint(20, 90, n_samples)
    
    # 3. Cálculo de Sueño Real a partir de la Telemetría
    # El tiempo de sueño 100% real es la inactividad nocturna restando solo las veces que atendió la pantalla
    # (penalización de 15 minutos / 0.25h por cada microdespertar en el que atendió el móvil).
    # Las notificaciones no atendidas no descuentan horas de sueño, aunque pueden afectar ligeramente la calidad.
    horas_sueno = inactividad_max_noche - (notificaciones_atendidas_noche * 0.25)
    horas_sueno = np.clip(horas_sueno, 3.5, 9.5)

    # 4. Calidad del Sueño (1 a 10)
    # Afectada fuertemente por las notificaciones atendidas (-1.5 puntos c/u)
    # y levemente por la luz de las notificaciones no atendidas que encendieron la pantalla (-0.2 puntos c/u)
    calidad_sueno = []
    for i in range(n_samples):
        calidad = 10.0 - (notificaciones_atendidas_noche[i] * 1.5) - ((pantalla_encendida_notif_noche[i] - notificaciones_atendidas_noche[i]) * 0.2)
        calidad_sueno.append(max(1, min(10, int(round(calidad)))))
    calidad_sueno = np.array(calidad_sueno)

    # 5. Otras variables de estilo de vida
    nivel_estres_previo = np.random.randint(1, 6, n_samples)
    horas_pantalla = np.random.uniform(2.5, 11.5, n_samples)
    horas_activas = np.random.uniform(0.2, 4.0, n_samples)
    actividad_fisica_min = (horas_activas * 60).astype(int)

    # 6. Cálculo de fatiga detectada (Variable Objetivo)
    # Lógica de negocio de LumineIA:
    # A menor horas_sueno y calidad, más estrés, más pantalla nocturna atendida -> fatiga.
    fatiga_detectada = []
    for i in range(n_samples):
        score = (10 - horas_sueno[i]) + (10 - calidad_sueno[i])*0.5 + nivel_estres_previo[i] + (horas_pantalla[i] * 0.3) + (notificaciones_atendidas_noche[i] * 1.0) - (horas_activas[i] * 0.5)
        fatiga_detectada.append(1 if score > 12.0 else 0)

    # Construir DataFrame
    data = {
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
        'horas_activas': horas_activas,
        'fatiga_detectada': fatiga_detectada
    }

    df = pd.DataFrame(data)
    os.makedirs('algoritmos', exist_ok=True)
    df.to_csv('algoritmos/datos_sueno.csv', index=False)
    print(f"Seeder completado con {n_samples} registros refinados de telemetria: algoritmos/datos_sueno.csv")

if __name__ == "__main__":
    generate_sleep_data()
