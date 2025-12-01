import simpy
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ==========================================
# Configuración y Parámetros
# ==========================================
RANDOM_SEED = 42
NUM_CHARGERS = 4          # Número de cargadores
CHARGER_POWER = 22.0      # kW por cargador
SIM_DAYS = 7              # Duración de la simulación en días
SIM_TIME = SIM_DAYS * 24 * 60  # Duración total en minutos

# Parámetros de la Batería
BATTERY_CAPACITY = 60.0   # kWh (capacidad media)
TARGET_SOC = 0.9          # SoC objetivo (90%)

# Configuración de salida
OUTPUT_IMAGE = "demand_curve.png"

# ==========================================
# Lógica de Arribos (Poisson No Homogéneo)
# ==========================================
def get_arrival_rate(env_time):
    """
    Retorna la tasa de llegada (coches por minuto) basada en la hora del día.
    Simula comportamiento humano:
    - Madrugada (00-06): Muy baja
    - Mañana (07-10): Pico
    - Mediodía (11-16): Media
    - Tarde/Noche (17-21): Pico alto
    - Noche (22-23): Bajando
    """
    # Convertir tiempo de simulación a hora del día (0-23)
    # Asumimos que la simulación empieza a las 00:00 del día 0
    hour_of_day = int((env_time / 60) % 24)

    if 0 <= hour_of_day < 6:
        # Madrugada: Pocos coches
        cars_per_hour = 0.5
    elif 6 <= hour_of_day < 10:
        # Mañana: Pico de llegada al trabajo/actividades
        cars_per_hour = 3.0
    elif 10 <= hour_of_day < 17:
        # Horas laborales: Demanda sostenida pero moderada
        cars_per_hour = 2.0
    elif 17 <= hour_of_day < 21:
        # Tarde/Noche: Regreso a casa / Compras / Ocio
        cars_per_hour = 3.5
    else:
        # Final del día
        cars_per_hour = 1.0

    return cars_per_hour / 60.0  # Retornar tasa por minuto

# ==========================================
# Procesos de SimPy
# ==========================================

def ev_generator(env, station, monitor_data):
    """Genera vehículos basado en una tasa variable (Poisson No Homogéneo)."""
    car_id = 0
    while True:
        # Calcular tasa actual basada en la hora simulada
        lam = get_arrival_rate(env.now)

        # Generar tiempo hasta el próximo arribo (Exponencial)
        if lam > 0:
            inter_arrival_time = random.expovariate(lam)
        else:
            inter_arrival_time = 60 # Esperar un poco si la tasa es 0 (seguridad)

        yield env.timeout(inter_arrival_time)

        car_id += 1
        env.process(charge_ev(env, car_id, station))

def charge_ev(env, name, station):
    """Proceso de carga de un vehículo individual."""

    # --- 1. Definir estado del vehículo (SoC Estricto) ---
    # SoC Inicial entre 10% y 50%
    soc_initial = random.uniform(0.10, 0.50)

    # Calcular energía requerida para llegar al 90%
    # E_req = Capacidad * (SoC_Objetivo - SoC_Inicial)
    energy_required_kwh = BATTERY_CAPACITY * (TARGET_SOC - soc_initial)

    # Calcular tiempo de servicio
    # T_servicio = Energía / Potencia
    service_time_hours = energy_required_kwh / CHARGER_POWER
    service_time_minutes = service_time_hours * 60.0

    # --- 2. Solicitar cargador ---
    with station.request() as req:
        # Esperar turno si todos están ocupados
        yield req

        # --- 3. Cargar (Simulación del tiempo) ---
        # El vehículo ocupa el cargador y consume potencia
        yield env.timeout(service_time_minutes)

def power_monitor(env, station, monitor_data):
    """
    Monitor que registra la potencia consumida minuto a minuto.
    """
    while True:
        # Calcular potencia actual: Coches cargando * Potencia por cargador
        # station.count nos dice cuántos recursos (cargadores) están en uso
        current_power_kw = station.count * CHARGER_POWER

        monitor_data.append({
            'time_min': env.now,
            'power_kw': current_power_kw
        })

        # Registrar cada minuto
        yield env.timeout(1)

# ==========================================
# Ejecución Principal
# ==========================================

def run_simulation():
    print(f"Iniciando simulación por {SIM_DAYS} días con {NUM_CHARGERS} cargadores...")

    # Configurar semilla para reproducibilidad
    random.seed(RANDOM_SEED)

    # Crear entorno y recursos
    env = simpy.Environment()
    station = simpy.Resource(env, capacity=NUM_CHARGERS)

    # Contenedor de datos
    monitor_data = []

    # Iniciar procesos
    env.process(power_monitor(env, station, monitor_data))
    env.process(ev_generator(env, station, monitor_data))

    # Correr simulación
    env.run(until=SIM_TIME)

    return monitor_data

# ==========================================
# Procesamiento y Visualización
# ==========================================

def process_and_plot(data):
    print("Procesando datos...")

    # 1. Crear DataFrame
    df = pd.DataFrame(data)

    # 2. Crear índice de tiempo real
    # Asumimos fecha inicio arbitraria, ej: Lunes actual
    start_date = pd.Timestamp.now().normalize()
    # Convertir minutos simulados a Datetime
    df['datetime'] = start_date + pd.to_timedelta(df['time_min'], unit='m')

    # Set index
    df.set_index('datetime', inplace=True)

    # 3. Resampleo a 15 minutos
    # Calculamos la media de potencia (kW) en intervalos de 15 min
    df_resampled = df['power_kw'].resample('15min').mean()

    # Calcular energía acumulada en ese intervalo (kWh)
    # Energía (kWh) = Potencia Media (kW) * Tiempo (h)
    # Tiempo = 15 min = 0.25 h
    df_energy = df_resampled * 0.25

    # Crear DataFrame final para ploteo
    final_df = pd.DataFrame({
        'Potencia_Promedio_kW': df_resampled,
        'Energia_kWh': df_energy
    })

    # Rellenar huecos (si no hubo actividad) con 0
    final_df.fillna(0, inplace=True)

    # 4. Visualización
    print(f"Generando gráfico: {OUTPUT_IMAGE}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # --- Subplot 1: Potencia (kW) ---
    ax1.plot(final_df.index, final_df['Potencia_Promedio_kW'],
             label='Potencia Promedio (kW)', color='#1f77b4', linewidth=2)
    ax1.set_title('Demanda de Potencia (kW)', fontsize=14)
    ax1.set_ylabel('Potencia (kW)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()

    # --- Subplot 2: Energía (kWh) ---
    # Usamos fill_between para dar idea de "volumen" de energía
    ax2.plot(final_df.index, final_df['Energia_kWh'],
             label='Energía por Intervalo (kWh)', color='#ff7f0e', linewidth=2)
    ax2.fill_between(final_df.index, final_df['Energia_kWh'], color='#ff7f0e', alpha=0.3)
    ax2.set_title('Consumo de Energía por Intervalo de 15 min (kWh)', fontsize=14)
    ax2.set_ylabel('Energía (kWh)', fontsize=12)
    ax2.set_xlabel('Día - Hora', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    # Formato eje X (Mostrar días)
    # Usamos %H:%M para Hora:Minuto correcto
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE)
    print("Gráfico guardado exitosamente.")

    # Mostrar estadísticas básicas
    print("\n--- Estadísticas de la Semana ---")
    print(f"Energía Total Consumida: {final_df['Energia_kWh'].sum():.2f} kWh")
    print(f"Pico de Potencia: {final_df['Potencia_Promedio_kW'].max():.2f} kW")
    print(f"Promedio de Potencia: {final_df['Potencia_Promedio_kW'].mean():.2f} kW")
    print(f"Pico de Energía (15 min): {final_df['Energia_kWh'].max():.2f} kWh")

if __name__ == "__main__":
    data = run_simulation()
    process_and_plot(data)
