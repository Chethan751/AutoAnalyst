import pandas as pd
import numpy as np

np.random.seed(42)

# Each machine has ONE fixed type — realistic!
machine_configs = {
    f"M{str(i).zfill(3)}": {
        "type": ["CNC Lathe", "Hydraulic Press", "Conveyor Belt", "Compressor", "Pump"][i % 5],
        "location": ["Plant-A", "Plant-B", "Plant-C"][i % 3]
    }
    for i in range(1, 51)
}

rows = []
# Each machine gets 20 sensor readings (50 machines × 20 = 1000 rows)
for machine_id, config in machine_configs.items():
    for _ in range(20):
        runtime_hours = np.random.randint(100, 10000)
        temperature   = np.random.normal(70, 10)
        vibration     = np.random.normal(0.5, 0.15)
        pressure      = np.random.normal(30, 5)
        rpm           = np.random.normal(1500, 100)
        current       = np.random.normal(12, 2)
        oil_level     = np.random.uniform(50, 100)
        failure       = 0
        health_score  = 100

        if runtime_hours > 7000:
            temperature  += np.random.uniform(10, 25)
            vibration    += np.random.uniform(0.3, 0.8)
            oil_level    -= np.random.uniform(20, 40)
            health_score -= 30
        if temperature > 90:
            health_score -= 25
            failure = 1 if temperature > 100 else 0
        if vibration > 1.0:
            health_score -= 20
            failure = 1 if vibration > 1.4 else failure
        if pressure > 42:
            health_score -= 15
            failure = 1 if pressure > 48 else failure
        if oil_level < 30:
            health_score -= 25
            failure = 1 if oil_level < 15 else failure
        if rpm > 1800 or rpm < 1200:
            health_score -= 10
        if current > 18:
            health_score -= 15
            failure = 1 if current > 22 else failure

        health_score  = max(5, min(100, health_score + np.random.uniform(-5, 5)))
        temperature   = round(max(30, temperature + np.random.normal(0, 1)), 1)
        vibration     = round(max(0.1, vibration + np.random.normal(0, 0.02)), 2)
        pressure      = round(max(10, pressure + np.random.normal(0, 0.5)), 1)
        rpm           = round(max(800, rpm + np.random.normal(0, 10)), 0)
        current       = round(max(3, current + np.random.normal(0, 0.3)), 1)
        oil_level     = round(max(5, min(100, oil_level)), 1)
        health_score  = round(health_score, 1)
        maintenance_due = 1 if (runtime_hours > 5000 or health_score < 60) else 0

        rows.append({
            "Machine_ID":       machine_id,
            "Machine_Type":     config["type"],
            "Location":         config["location"],
            "Temperature_C":    temperature,
            "Vibration_mms":    vibration,
            "Pressure_bar":     pressure,
            "RPM":              int(rpm),
            "Current_A":        current,
            "Oil_Level_pct":    oil_level,
            "Runtime_Hours":    runtime_hours,
            "Health_Score":     health_score,
            "Maintenance_Due":  maintenance_due,
            "Failure":          failure
        })

df = pd.DataFrame(rows)
df.to_csv("factory_sensor_data.csv", index=False)
print(f"✅ CSV saved! {len(df)} rows | {df['Machine_ID'].nunique()} unique machines")
print(f"Failure rate: {df['Failure'].mean()*100:.1f}%")
print(f"\nEach machine type count:\n{df.groupby('Machine_ID')['Machine_Type'].first().value_counts()}")