import simpy
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import uniplot
import math

# ==========================================
# Configuración y Parámetros
# ==========================================
RANDOM_SEED = 42
NUM_CHARGERS = 4          # Número de cargadores
CHARGER_POWER = 22.0      # kW por cargador
SIM_DAYS = 365            # Duración de la simulación en días
SIM_TIME = SIM_DAYS * 24 * 60  # Duración total en minutos

# Parámetros de la Flota (Nuevo)
TOTAL_VEHICLES_FLEET = 100  # Número total de vehículos en la flota (base para escalar demanda)
# Asumimos que la tasa base original era para ~100 vehículos.
BASE_FLEET_SIZE = 100.0

# Parámetros de la Batería
BATTERY_CAPACITY = 60.0   # kWh (capacidad media)
TARGET_SOC = 0.9          # SoC objetivo (90%)

# Configuración de salida
OUTPUT_IMAGE = "demand_curve.png"
DISTRIBUTIONS_IMAGE = "distributions.png"
DAILY_PROFILE_IMAGE = "daily_profiles.png"
INDIVIDUAL_CHARGES_IMAGE = "individual_charges.png"
DAILY_STATS_IMAGE = "daily_stats.png"

# ==========================================
# Lógica de Arribos (Poisson No Homogéneo)
# ==========================================
def get_arrival_rate(env_time):
    """
    Retorna la tasa de llegada (carros por minuto) basada en la hora del día.
    Simula comportamiento humano escalado por el tamaño de la flota y estacionalidad.
    """
    # Convertir tiempo de simulación a hora del día (0-23)
    minutes_in_day = (env_time % (24*60))
    hour_of_day = int(minutes_in_day / 60)

    # Calcular día del año para estacionalidad (0-365)
    day_of_year = int(env_time / (24*60))

    # Estacionalidad: Senoidal con pico en verano/invierno (ej. variación del 30%)
    # 1.0 + 0.3 * sin(...)
    seasonality_factor = 1.0 + 0.3 * math.sin(2 * math.pi * day_of_year / 365.0)

    # Tasas base (coches/hora) para una flota de referencia de 100 vehículos
    if 0 <= hour_of_day < 6:
        base_rate = 0.5
    elif 6 <= hour_of_day < 10:
        base_rate = 3.0
    elif 10 <= hour_of_day < 17:
        base_rate = 2.0
    elif 17 <= hour_of_day < 21:
        base_rate = 3.5
    else:
        base_rate = 1.0

    # Escalar tasa según la flota real y la estacionalidad
    scaling_factor = TOTAL_VEHICLES_FLEET / BASE_FLEET_SIZE
    scaled_rate_per_hour = base_rate * scaling_factor * seasonality_factor

    return scaled_rate_per_hour / 60.0  # Retornar tasa por minuto

# ==========================================
# Procesos de SimPy
# ==========================================

def ev_generator(env, station, monitor_data, sim_stats):
    """Genera vehículos basado en una tasa variable."""
    car_id = 0
    last_arrival_time = env.now

    while True:
        lam = get_arrival_rate(env.now)

        if lam > 0:
            inter_arrival_time = random.expovariate(lam)
        else:
            inter_arrival_time = 60

        yield env.timeout(inter_arrival_time)

        current_time = env.now
        sim_stats['inter_arrival_times'].append(current_time - last_arrival_time)
        last_arrival_time = current_time

        car_id += 1
        env.process(charge_ev(env, car_id, station, sim_stats))

def charge_ev(env, name, station, sim_stats):
    """Proceso de carga de un vehículo individual."""
    arrival_time = env.now

    # --- Cambio de distribución a Normal (clipped) ---
    # Media 0.3 (30%), Std 0.1 (10%), acotado entre 5% y 80%
    soc_initial = np.random.normal(0.3, 0.1)
    soc_initial = np.clip(soc_initial, 0.05, 0.80)

    energy_required_kwh = BATTERY_CAPACITY * (TARGET_SOC - soc_initial)
    service_time_hours = energy_required_kwh / CHARGER_POWER
    service_time_minutes = service_time_hours * 60.0

    with station.request() as req:
        yield req

        start_charge_time = env.now
        wait_time = start_charge_time - arrival_time

        sim_stats['wait_times'].append(wait_time)
        sim_stats['service_times'].append(service_time_minutes)
        sim_stats['energy_delivered'].append(energy_required_kwh)

        # Solo guardar perfiles individuales si la simulación es corta para no saturar memoria
        if SIM_DAYS <= 14:
            sim_stats['car_profiles'].append({
                'car_id': name,
                'start_time': start_charge_time,
                'end_time': start_charge_time + service_time_minutes,
                'soc_start': soc_initial,
                'soc_target': TARGET_SOC
            })

        yield env.timeout(service_time_minutes)

def power_monitor(env, station, monitor_data, sim_stats):
    """Monitor que registra la potencia consumida minuto a minuto."""
    while True:
        current_power_kw = station.count * CHARGER_POWER

        monitor_data.append({
            'time_min': env.now,
            'power_kw': current_power_kw
        })

        sim_stats['queue_lengths'].append(len(station.queue))

        yield env.timeout(1)

# ==========================================
# Ejecución Principal
# ==========================================

def run_simulation():
    print(f"Iniciando simulación por {SIM_DAYS} días con {NUM_CHARGERS} cargadores...")
    print(f"Flota Simulada: {TOTAL_VEHICLES_FLEET} vehículos.")

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    env = simpy.Environment()
    station = simpy.Resource(env, capacity=NUM_CHARGERS)

    monitor_data = []

    sim_stats = {
        'inter_arrival_times': [],
        'service_times': [],
        'wait_times': [],
        'energy_delivered': [],
        'queue_lengths': [],
        'car_profiles': []
    }

    env.process(power_monitor(env, station, monitor_data, sim_stats))
    env.process(ev_generator(env, station, monitor_data, sim_stats))

    env.run(until=SIM_TIME)

    return monitor_data, sim_stats

# ==========================================
# Procesamiento y Visualización
# ==========================================

def process_and_plot(data, stats):
    print("Procesando datos...")

    df = pd.DataFrame(data)
    start_date = pd.Timestamp.now().normalize()
    df['datetime'] = start_date + pd.to_timedelta(df['time_min'], unit='m')
    df.set_index('datetime', inplace=True)

    # Resampleo
    df_resampled = df['power_kw'].resample('15min').mean()
    df_energy = df_resampled * 0.25

    final_df = pd.DataFrame({
        'Potencia_Promedio_kW': df_resampled,
        'Energia_kWh': df_energy
    })
    final_df.fillna(0, inplace=True)

    # --- VISUALIZACIÓN 1: CURVA DE DEMANDA ---
    print(f"Generando gráfico de demanda: {OUTPUT_IMAGE}")
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Si son muchos días, líneas más finas y promedio móvil
    line_width = 1.0 if SIM_DAYS <= 30 else 0.5

    ax1.plot(final_df.index, final_df['Potencia_Promedio_kW'],
             label='Potencia (kW)', color='#1f77b4', linewidth=line_width, alpha=0.8)

    if SIM_DAYS > 14:
        # Añadir promedio móvil (Rolling Mean 24h)
        rolling_power = final_df['Potencia_Promedio_kW'].rolling(window=96, center=True).mean() # 96 * 15min = 24h
        ax1.plot(final_df.index, rolling_power, color='darkblue', linewidth=2, label='Media Móvil 24h')

    ax1.set_title(f'Demanda de Potencia ({SIM_DAYS} Días)', fontsize=14)
    ax1.set_ylabel('Potencia (kW)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()

    ax2.plot(final_df.index, final_df['Energia_kWh'],
             label='Energía 15min (kWh)', color='#ff7f0e', linewidth=line_width, alpha=0.6)

    if SIM_DAYS > 14:
        rolling_energy = final_df['Energia_kWh'].rolling(window=96, center=True).mean()
        ax2.plot(final_df.index, rolling_energy, color='red', linewidth=2, label='Media Móvil 24h')

    ax2.set_title('Consumo de Energía', fontsize=14)
    ax2.set_ylabel('Energía (kWh)', fontsize=12)
    ax2.set_xlabel('Fecha', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b-%d' if SIM_DAYS > 30 else '%a %H:%M'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE)
    plt.close(fig1)

    # --- VISUALIZACIÓN 2: DISTRIBUCIONES ---
    print(f"Generando gráfico de distribuciones: {DISTRIBUTIONS_IMAGE}")
    # ... (Código de distribuciones igual) ...
    fig2, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle('Análisis de Teoría de Colas y Distribuciones', fontsize=16)

    axs[0, 0].hist(stats['inter_arrival_times'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axs[0, 0].set_title('Tiempos entre Llegadas')
    axs[0, 0].set_ylabel('Freq')

    axs[0, 1].hist(stats['service_times'], bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
    axs[0, 1].set_title('Tiempos de Servicio')

    axs[1, 0].hist(stats['wait_times'], bins=50, color='salmon', edgecolor='black', alpha=0.7)
    axs[1, 0].set_title('Tiempos de Espera')

    # Evolución Cola (si es muy larga, hacer resample o plot simple)
    time_points = [x['time_min'] for x in data]
    min_len = min(len(time_points), len(stats['queue_lengths']))

    # Para series muy largas, hacer downsample para visualización rápida
    step = max(1, min_len // 10000)
    axs[1, 1].plot(time_points[:min_len:step], stats['queue_lengths'][:min_len:step], color='purple', alpha=0.7)
    axs[1, 1].set_title(f'Longitud de Cola (Muestreo 1:{step})')
    axs[1, 1].set_xlabel('Tiempo (min)')
    axs[1, 1].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(DISTRIBUTIONS_IMAGE)
    plt.close(fig2)

    # --- VISUALIZACIÓN 3: PERFIL DIARIO (ADAPTATIVO) - POTENCIA y ENERGÍA ---
    print(f"Generando gráfico de perfiles diarios: {DAILY_PROFILE_IMAGE}")
    final_df['hour_of_day'] = final_df.index.hour + final_df.index.minute / 60.0

    # Calculamos estadísticas para Potencia (kW) y Energía (kWh)
    hourly_power = final_df.groupby('hour_of_day')['Potencia_Promedio_kW'].agg(['mean', 'std'])
    hourly_energy = final_df.groupby('hour_of_day')['Energia_kWh'].agg(['mean', 'std'])

    # Crear figura con 2 Subplots
    fig3, (ax_p, ax_e) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # --- Subplot 1: Perfil Potencia ---
    ax_p.fill_between(hourly_power.index,
                      hourly_power['mean'] - hourly_power['std'],
                      hourly_power['mean'] + hourly_power['std'],
                      color='blue', alpha=0.2, label='Desviación Estándar (±1σ)')
    ax_p.plot(hourly_power.index, hourly_power['mean'], color='blue', linewidth=2, label='Perfil Promedio')
    ax_p.set_title(f'Perfil Diario Promedio: Potencia (kW)', fontsize=14)
    ax_p.set_ylabel('Potencia (kW)', fontsize=12)
    ax_p.grid(True)
    ax_p.legend()

    # --- Subplot 2: Perfil Energía ---
    ax_e.fill_between(hourly_energy.index,
                      hourly_energy['mean'] - hourly_energy['std'],
                      hourly_energy['mean'] + hourly_energy['std'],
                      color='orange', alpha=0.2, label='Desviación Estándar (±1σ)')
    ax_e.plot(hourly_energy.index, hourly_energy['mean'], color='orange', linewidth=2, label='Perfil Promedio')
    ax_e.set_title(f'Perfil Diario Promedio: Energía (kWh / 15min)', fontsize=14)
    ax_e.set_ylabel('Energía (kWh)', fontsize=12)
    ax_e.set_xlabel('Hora del Día (0-24)', fontsize=12)
    ax_e.set_xlim(0, 24)
    ax_e.grid(True)
    ax_e.legend()

    plt.tight_layout()
    plt.savefig(DAILY_PROFILE_IMAGE)
    plt.close(fig3)

    # --- VISUALIZACIÓN 4: ESTADÍSTICAS DIARIAS O INDIVIDUALES ---
    if SIM_DAYS <= 14:
        print(f"Generando perfiles individuales: {INDIVIDUAL_CHARGES_IMAGE}")
        # ... (Código de Gantt original) ...
        fig4, (ax_soc, ax_gantt) = plt.subplots(2, 1, figsize=(14, 12))
        car_profiles = stats['car_profiles']
        for car in car_profiles:
            t_start = start_date + pd.to_timedelta(car['start_time'], unit='m')
            t_end = start_date + pd.to_timedelta(car['end_time'], unit='m')
            ax_soc.plot([t_start, t_end], [car['soc_start'], car['soc_target']], alpha=0.4, linewidth=1, color='green')
            ax_gantt.hlines(y=car['car_id'], xmin=t_start, xmax=t_end, linewidth=3, color='orange', alpha=0.8)
        ax_soc.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
        ax_gantt.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
        plt.tight_layout()
        plt.savefig(INDIVIDUAL_CHARGES_IMAGE)
        plt.close(fig4)
    else:
        # Para simulación larga, generamos un resumen diario
        print(f"Generando estadísticas diarias: {DAILY_STATS_IMAGE}")

        # Resamplear a día para obtener totales
        daily_energy = final_df['Energia_kWh'].resample('D').sum()
        daily_peak = final_df['Potencia_Promedio_kW'].resample('D').max()
        # Energía acumulada
        cumulative_energy = final_df['Energia_kWh'].cumsum()

        fig5, (ax_d1, ax_d2, ax_d3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

        ax_d1.bar(daily_energy.index, daily_energy.values, color='teal', alpha=0.7)
        ax_d1.set_title('Energía Total por Día (kWh)')
        ax_d1.grid(axis='y', linestyle='--', alpha=0.5)

        ax_d2.plot(daily_peak.index, daily_peak.values, color='maroon', marker='.', linestyle='-')
        ax_d2.set_title('Pico de Potencia Diario (kW)')
        ax_d2.grid(True, linestyle='--', alpha=0.5)

        # Subplot 3: Energía Acumulada
        ax_d3.plot(cumulative_energy.index, cumulative_energy.values, color='green', linewidth=2)
        ax_d3.fill_between(cumulative_energy.index, cumulative_energy.values, color='green', alpha=0.1)
        ax_d3.set_title('Energía Acumulada (kWh)')
        ax_d3.grid(True, linestyle='--', alpha=0.5)
        ax_d3.xaxis.set_major_formatter(mdates.DateFormatter('%b-%d'))

        plt.tight_layout()
        plt.savefig(DAILY_STATS_IMAGE)
        plt.close(fig5)

    # --- ESTADÍSTICAS FINALES ---
    print("\n" + "="*40)
    print("      ESTADÍSTICAS DE LA SIMULACIÓN      ")
    print("="*40)

    total_cars = len(stats['service_times'])
    avg_wait = np.mean(stats['wait_times'])
    avg_service = np.mean(stats['service_times'])
    avg_queue_len = np.mean(stats['queue_lengths'])
    avg_utilization = final_df['Potencia_Promedio_kW'].mean() / (NUM_CHARGERS * CHARGER_POWER) * 100

    print(f"Duración Simulación:          {SIM_DAYS} días")
    print(f"Flota de Vehículos:           {TOTAL_VEHICLES_FLEET} unidades")
    print(f"Total de Carros Atendidos:    {total_cars}")
    print(f"Promedio Carros/Día:          {total_cars/SIM_DAYS:.1f}")
    print("-" * 40)
    print(f"Tiempo Promedio de Espera:    {avg_wait:.2f} min")
    print(f"Tiempo Promedio de Servicio:  {avg_service:.2f} min")
    print(f"Utilización Promedio:         {avg_utilization:.2f} %")
    print("-" * 40)
    print(f"Energía Total Consumida:      {final_df['Energia_kWh'].sum():.2f} kWh")
    print(f"Pico de Potencia Histórico:   {final_df['Potencia_Promedio_kW'].max():.2f} kW")
    print("="*40)

    # Consola
    print("\n[GRÁFICO EN CONSOLA: DEMANDA DE POTENCIA (Muestra Reducida)]")
    # Reducir puntos para uniplot si es muy largo
    sample_size = min(len(final_df), 120)
    indices = np.linspace(0, len(final_df)-1, sample_size, dtype=int)
    uniplot.plot(final_df['Potencia_Promedio_kW'].iloc[indices].values,
                 title=f"Perfil de Potencia ({SIM_DAYS} dias - Muestreado)",
                 y_unit=" kW", height=15)

    print("\n[GRÁFICO EN CONSOLA: CONSUMO DE ENERGÍA DIARIA (kWh)]")
    # Resamplear a día para visualización compacta
    daily_E = final_df['Energia_kWh'].resample('D').sum()
    sample_size_E = min(len(daily_E), 60)
    indices_E = np.linspace(0, len(daily_E)-1, sample_size_E, dtype=int)
    uniplot.plot(daily_E.iloc[indices_E].values,
                 title="Energía Diaria (kWh)",
                 y_unit=" kWh", height=12)

    print("\n[GRÁFICO EN CONSOLA: ENERGÍA ACUMULADA (kWh)]")
    cum_E = final_df['Energia_kWh'].cumsum()
    indices_C = np.linspace(0, len(cum_E)-1, 60, dtype=int)
    uniplot.plot(cum_E.iloc[indices_C].values,
                 title="Energía Acumulada",
                 y_unit=" kWh", height=10)

if __name__ == "__main__":
    data, stats = run_simulation()
    process_and_plot(data, stats)
