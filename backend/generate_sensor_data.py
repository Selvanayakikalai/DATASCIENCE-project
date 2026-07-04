"""
generate_sensor_data.py
------------------------
Generates a realistic synthetic dataset simulating smart-city sensor networks
monitoring chemical spill incidents (air quality stations, weather stations,
gas leak sensors) across a city grid.

Output: data/sensor_data.csv

Columns:
    timestamp           - reading time
    station_id           - sensor station identifier
    zone                 - city zone (Industrial, Residential, Commercial, Port)
    chemical_type         - chemical involved (Chlorine, Ammonia, Benzene, None)
    concentration_ppm    - measured concentration (parts per million)
    wind_speed_kmh        - wind speed
    wind_direction_deg    - wind direction (0-360)
    temperature_c         - ambient temperature
    humidity_pct           - relative humidity
    population_density    - people per sq km in the zone
    distance_to_water_m   - distance to nearest water body (spill risk factor)
    spill_event           - binary label: 1 = hazardous spill event, 0 = normal
    severity_level        - 0=None,1=Low,2=Medium,3=High,4=Critical (only if spill_event=1)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_STATIONS = 40
N_READINGS = 12000

ZONES = ["Industrial", "Residential", "Commercial", "Port"]
CHEMICALS = ["Chlorine", "Ammonia", "Benzene", "Sulfur Dioxide", "None"]
CHEMICAL_BASE_THRESHOLD = {  # ppm threshold considered hazardous
    "Chlorine": 1.0,
    "Ammonia": 25.0,
    "Benzene": 0.5,
    "Sulfur Dioxide": 2.0,
    "None": np.inf,
}

def generate_station_metadata(n_stations=N_STATIONS):
    stations = []
    for i in range(n_stations):
        zone = np.random.choice(ZONES, p=[0.3, 0.35, 0.25, 0.10])
        pop_density = {
            "Industrial": np.random.uniform(200, 1500),
            "Residential": np.random.uniform(3000, 9000),
            "Commercial": np.random.uniform(1500, 5000),
            "Port": np.random.uniform(100, 800),
        }[zone]
        dist_water = np.random.uniform(50, 5000) if zone != "Port" else np.random.uniform(10, 300)
        stations.append({
            "station_id": f"ST-{i:03d}",
            "zone": zone,
            "population_density": round(pop_density, 1),
            "distance_to_water_m": round(dist_water, 1),
        })
    return pd.DataFrame(stations)


def generate_dataset(n_readings=N_READINGS, n_stations=N_STATIONS, spill_ratio=0.12):
    stations_df = generate_station_metadata(n_stations)
    start_time = datetime(2025, 1, 1)
    rows = []
    n_spill = int(n_readings * spill_ratio)
    spill_flags = np.array([1] * n_spill + [0] * (n_readings - n_spill))
    np.random.shuffle(spill_flags)

    for i in range(n_readings):
        station = stations_df.sample(1).iloc[0]
        ts = start_time + timedelta(minutes=int(np.random.uniform(0, 60 * 24 * 90)))
        wind_speed = np.clip(np.random.gamma(2, 4), 0, 60)
        wind_dir = np.random.uniform(0, 360)
        temp = np.random.normal(28, 6)
        humidity = np.clip(np.random.normal(60, 15), 10, 100)
        is_spill = spill_flags[i]

        if is_spill:
            chemical = np.random.choice(["Chlorine", "Ammonia", "Benzene", "Sulfur Dioxide"])
            threshold = CHEMICAL_BASE_THRESHOLD[chemical]
            severity_roll = np.random.uniform(1, 8)
            concentration = threshold * severity_roll
            # low wind speed + high humidity worsens dispersion -> higher effective severity
            if wind_speed < 5:
                concentration *= 1.4
            if severity_roll < 2:
                severity = 1
            elif severity_roll < 3.5:
                severity = 2
            elif severity_roll < 5.5:
                severity = 3
            else:
                severity = 4
        else:
            chemical = "None"
            concentration = np.clip(np.random.normal(0.05, 0.05), 0, 0.3)
            severity = 0

        rows.append({
            "timestamp": ts,
            "station_id": station["station_id"],
            "zone": station["zone"],
            "chemical_type": chemical,
            "concentration_ppm": round(float(concentration), 4),
            "wind_speed_kmh": round(float(wind_speed), 2),
            "wind_direction_deg": round(float(wind_dir), 1),
            "temperature_c": round(float(temp), 2),
            "humidity_pct": round(float(humidity), 1),
            "population_density": station["population_density"],
            "distance_to_water_m": station["distance_to_water_m"],
            "spill_event": int(is_spill),
            "severity_level": severity,
        })

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df, stations_df


if __name__ == "__main__":
    import os
    out_dir = os.path.dirname(os.path.abspath(__file__))
    df, stations_df = generate_dataset()
    df.to_csv(os.path.join(out_dir, "sensor_data.csv"), index=False)
    stations_df.to_csv(os.path.join(out_dir, "station_metadata.csv"), index=False)
    print(f"Generated {len(df)} sensor readings across {len(stations_df)} stations.")
    print(df.head())
    print("\nSpill event distribution:\n", df["spill_event"].value_counts())
    print("\nSeverity distribution:\n", df["severity_level"].value_counts())
