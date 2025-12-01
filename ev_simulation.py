import simpy
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import uniplot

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
DISTRIBUTIONS_IMAGE = "distributions.png"
DAILY_PROFILE_IMAGE = "daily_profiles.png"
INDIVIDUAL_CHARGES_IMAGE = "individual_charges.png"

# ==========================================
# Lógica de Arribos (Poisson No Homogéneo)
# ==========================================
def get_arrival_rate(env_time):
    """
    Retorna la tasa de llegada (carros por minuto) basada en la hora del día.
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
        # Madrugada: Pocos carros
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

def ev_generator(env, station, monitor_data, sim_stats):
    """Genera vehículos basado en una tasa variable (Poisson No Homogéneo)."""
    car_id = 0
    last_arrival_time = env.now

    while True:
        # Calcular tasa actual basada en la hora simulada
        lam = get_arrival_rate(env.now)

        # Generar tiempo hasta el próximo arribo (Exponencial)
        if lam > 0:
            inter_arrival_time = random.expovariate(lam)
        else:
            inter_arrival_time = 60 # Esperar un poco si la tasa es 0 (seguridad)

        yield env.timeout(inter_arrival_time)

        # Registrar tiempo entre llegadas
        current_time = env.now
        sim_stats['inter_arrival_times'].append(current_time - last_arrival_time)
        last_arrival_time = current_time

        car_id += 1
        env.process(charge_ev(env, car_id, station, sim_stats))

def charge_ev(env, name, station, sim_stats):
    """Proceso de carga de un vehículo individual."""
    arrival_time = env.now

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
        start_charge_time = env.now
        wait_time = start_charge_time - arrival_time

        # Registrar estadísticas del vehículo
        sim_stats['wait_times'].append(wait_time)
        sim_stats['service_times'].append(service_time_minutes)
        sim_stats['energy_delivered'].append(energy_required_kwh)

        # Registrar perfil individual
        sim_stats['car_profiles'].append({
            'car_id': name,
            'start_time': start_charge_time,
            'end_time': start_charge_time + service_time_minutes,
            'soc_start': soc_initial,
            'soc_target': TARGET_SOC
        })

        # El vehículo ocupa el cargador y consume potencia
        yield env.timeout(service_time_minutes)

def power_monitor(env, station, monitor_data, sim_stats):
    """
    Monitor que registra la potencia consumida minuto a minuto.
    """
    while True:
        # Calcular potencia actual: Carros cargando * Potencia por cargador
        # station.count nos dice cuántos recursos (cargadores) están en uso
        current_power_kw = station.count * CHARGER_POWER

        monitor_data.append({
            'time_min': env.now,
            'power_kw': current_power_kw
        })

        # Registrar longitud de cola
        sim_stats['queue_lengths'].append(len(station.queue))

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

    # Contenedor de datos de serie de tiempo
    monitor_data = []

    # Contenedor de estadísticas generales
    sim_stats = {
        'inter_arrival_times': [],
        'service_times': [],
        'wait_times': [],
        'energy_delivered': [],
        'queue_lengths': [],
        'car_profiles': []  # Lista para datos detallados por carro
    }

    # Iniciar procesos
    env.process(power_monitor(env, station, monitor_data, sim_stats))
    env.process(ev_generator(env, station, monitor_data, sim_stats))

    # Correr simulación
    env.run(until=SIM_TIME)

    return monitor_data, sim_stats

# ==========================================
# Procesamiento y Visualización
# ==========================================

def process_and_plot(data, stats):
    print("Procesando datos...")

    # --- PROCESAMIENTO SERIE DE TIEMPO ---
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

    # --- VISUALIZACIÓN 1: CURVA DE DEMANDA ---
    print(f"Generando gráfico de demanda: {OUTPUT_IMAGE}")

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Subplot 1: Potencia (kW)
    ax1.plot(final_df.index, final_df['Potencia_Promedio_kW'],
             label='Potencia Promedio (kW)', color='#1f77b4', linewidth=2)
    ax1.set_title('Demanda de Potencia (kW)', fontsize=14)
    ax1.set_ylabel('Potencia (kW)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()

    # Subplot 2: Energía (kWh)
    ax2.plot(final_df.index, final_df['Energia_kWh'],
             label='Energía por Intervalo (kWh)', color='#ff7f0e', linewidth=2)
    ax2.fill_between(final_df.index, final_df['Energia_kWh'], color='#ff7f0e', alpha=0.3)
    ax2.set_title('Consumo de Energía por Intervalo de 15 min (kWh)', fontsize=14)
    ax2.set_ylabel('Energía (kWh)', fontsize=12)
    ax2.set_xlabel('Día - Hora', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    # Formato eje X
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE)
    plt.close(fig1) # Cerrar figura para liberar memoria

    # --- VISUALIZACIÓN 2: DISTRIBUCIONES Y COLAS ---
    print(f"Generando gráfico de distribuciones: {DISTRIBUTIONS_IMAGE}")

    fig2, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle('Análisis de Teoría de Colas y Distribuciones', fontsize=16)

    # 1. Distribución de Llegadas (Inter-arrival times)
    axs[0, 0].hist(stats['inter_arrival_times'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axs[0, 0].set_title('Distribución de Tiempos entre Llegadas')
    axs[0, 0].set_xlabel('Tiempo (min)')
    axs[0, 0].set_ylabel('Frecuencia (Carros)')

    # 2. Distribución de Tiempos de Servicio
    axs[0, 1].hist(stats['service_times'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
    axs[0, 1].set_title('Distribución de Tiempos de Servicio (Carga)')
    axs[0, 1].set_xlabel('Duración (min)')
    axs[0, 1].set_ylabel('Frecuencia (Carros)')

    # 3. Distribución de Tiempos de Espera
    axs[1, 0].hist(stats['wait_times'], bins=30, color='salmon', edgecolor='black', alpha=0.7)
    axs[1, 0].set_title('Distribución de Tiempos de Espera en Cola')
    axs[1, 0].set_xlabel('Tiempo de Espera (min)')
    axs[1, 0].set_ylabel('Frecuencia (Carros)')

    # 4. Longitud de Cola en el Tiempo
    # Usamos los datos crudos del monitor
    time_points = [x['time_min'] for x in data]
    # Asumimos que queue_lengths tiene la misma longitud que monitor_data (se actualizan juntos cada minuto)
    # Puede haber un pequeño desajuste de 1 frame, ajustamos al mínimo
    min_len = min(len(time_points), len(stats['queue_lengths']))
    axs[1, 1].plot(time_points[:min_len], stats['queue_lengths'][:min_len], color='purple', alpha=0.7)
    axs[1, 1].set_title('Evolución de la Longitud de Cola')
    axs[1, 1].set_xlabel('Tiempo Simulación (min)')
    axs[1, 1].set_ylabel('Carros en Cola')
    axs[1, 1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(DISTRIBUTIONS_IMAGE)
    plt.close(fig2)

    # --- VISUALIZACIÓN 3: PERFIL DIARIO SUPERPUESTO ---
    print(f"Generando gráfico de perfiles diarios: {DAILY_PROFILE_IMAGE}")

    # Agrupar por hora del día para ver el perfil típico
    # Extraemos la hora (con fracción) del día: 0.0 a 24.0
    final_df['hour_of_day'] = final_df.index.hour + final_df.index.minute / 60.0
    final_df['day_of_sim'] = final_df.index.dayofyear - final_df.index.dayofyear.min()

    plt.figure(figsize=(10, 6))

    # Plotear cada día como una línea tenue
    days = final_df['day_of_sim'].unique()
    for day in days:
        day_data = final_df[final_df['day_of_sim'] == day]
        plt.plot(day_data['hour_of_day'], day_data['Potencia_Promedio_kW'],
                 color='blue', alpha=0.3, linewidth=1)

    # Plotear la media de todos los días (Perfil Típico)
    mean_profile = final_df.groupby('hour_of_day')['Potencia_Promedio_kW'].mean()
    plt.plot(mean_profile.index, mean_profile.values,
             color='red', linewidth=3, label='Promedio Semanal')

    plt.title('Superposición de Perfiles de Carga Diarios (7 días)', fontsize=14)
    plt.xlabel('Hora del Día (0-24)', fontsize=12)
    plt.ylabel('Potencia (kW)', fontsize=12)
    plt.xlim(0, 24)
    plt.xticks(np.arange(0, 25, 4))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig(DAILY_PROFILE_IMAGE)
    plt.close() # Cerrar figura

    # --- VISUALIZACIÓN 4: PERFILES INDIVIDUALES (SoC y GANTT) ---
    print(f"Generando gráfico de perfiles individuales: {INDIVIDUAL_CHARGES_IMAGE}")

    fig4, (ax_soc, ax_gantt) = plt.subplots(2, 1, figsize=(14, 12))

    car_profiles = stats['car_profiles']

    # Subplot 1: Variación de SoC para cada carro
    ax_soc.set_title('Evolución del SoC Individual durante la Carga', fontsize=14)
    ax_soc.set_ylabel('Estado de Carga (SoC)', fontsize=12)
    ax_soc.set_ylim(0, 1.0)

    # Subplot 2: Gantt Chart de ocupación
    ax_gantt.set_title('Horarios de Carga y Ocupación (Gantt)', fontsize=14)
    ax_gantt.set_ylabel('ID del Carro', fontsize=12)
    ax_gantt.set_xlabel('Tiempo (Día - Hora)', fontsize=12)

    # Iterar sobre cada carro
    for car in car_profiles:
        # Tiempos en Datetime
        t_start = start_date + pd.to_timedelta(car['start_time'], unit='m')
        t_end = start_date + pd.to_timedelta(car['end_time'], unit='m')

        # Plot SoC (Linea recta de soc_start a soc_target)
        ax_soc.plot([t_start, t_end], [car['soc_start'], car['soc_target']],
                    alpha=0.4, linewidth=1, color='green')

        # Plot Gantt (Barra horizontal)
        # Usamos broken_barh o simplemente plot con linewidth grueso
        ax_gantt.hlines(y=car['car_id'], xmin=t_start, xmax=t_end,
                        linewidth=3, color='orange', alpha=0.8)

    # Formateo de Ejes X para ambos
    ax_soc.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
    ax_gantt.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))

    ax_soc.grid(True, linestyle='--', alpha=0.5)
    ax_gantt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(INDIVIDUAL_CHARGES_IMAGE)
    plt.close(fig4)

    # --- ESTADÍSTICAS FINALES ---
    print("\n" + "="*40)
    print("      ESTADÍSTICAS DE LA SIMULACIÓN      ")
    print("="*40)

    total_cars = len(stats['service_times'])
    avg_wait = np.mean(stats['wait_times'])
    max_wait = np.max(stats['wait_times'])
    avg_service = np.mean(stats['service_times'])
    avg_queue_len = np.mean(stats['queue_lengths'])

    avg_utilization = final_df['Potencia_Promedio_kW'].mean() / (NUM_CHARGERS * CHARGER_POWER) * 100

    print(f"Total de Carros Atendidos: {total_cars}")
    print(f"Tiempo Promedio de Espera (Wq): {avg_wait:.2f} min")
    print(f"Tiempo Máximo de Espera:      {max_wait:.2f} min")
    print(f"Tiempo Promedio de Servicio (Ws): {avg_service:.2f} min")
    print(f"Longitud Promedio de Cola (Lq): {avg_queue_len:.2f} carros")
    print(f"Utilización Promedio del Sistema: {avg_utilization:.2f} %")
    print("-" * 40)
    print(f"Energía Total Consumida:      {final_df['Energia_kWh'].sum():.2f} kWh")
    print(f"Promedio de Energía (15 min): {final_df['Energia_kWh'].mean():.2f} kWh")
    print(f"Pico de Energía (15 min):     {final_df['Energia_kWh'].max():.2f} kWh")
    print("-" * 40)
    print(f"Promedio de Potencia:         {final_df['Potencia_Promedio_kW'].mean():.2f} kW")
    print(f"Pico de Potencia:             {final_df['Potencia_Promedio_kW'].max():.2f} kW")
    print("="*40)

    # --- VISUALIZACIÓN EN CONSOLA (ASCII) ---
    print("\n[GRÁFICO EN CONSOLA: DEMANDA DE POTENCIA (kW)]")
    uniplot.plot(final_df['Potencia_Promedio_kW'].values,
                 title="Perfil de Potencia (7 dias)",
                 y_unit=" kW",
                 height=15)

if __name__ == "__main__":
    data, stats = run_simulation()
    process_and_plot(data, stats)
