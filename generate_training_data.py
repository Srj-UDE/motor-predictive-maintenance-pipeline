import time
import os
import random
import numpy as np
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
URL = os.getenv("URL", "http://localhost:8086")
TOKEN = os.environ.get("TOKEN", "")  # default fallback if missing
ORG = os.getenv("ORG")
BUCKET = os.getenv("BUCKET")


client = InfluxDBClient(url=URL, token=TOKEN, org=ORG)
write_api = client.write_api(write_options=SYNCHRONOUS)

def generate_lifecycle(motor_id, total_hours=500, time_step_minutes=10):
    print(f"Generating historical lifecycle data for {motor_id}...")
    
    # Total data points for this motor's life
    total_steps = (total_hours * 60) // time_step_minutes
    
    # Base baseline values for a healthy motor
    ambient_temp = 25.0
    
    # Current time to backtrack historical data
    start_time_ns = time.time_ns() - (total_steps * time_step_minutes * 60 * 10**9)

    for step in range(total_steps):
        # 1. Simulate varying operational load (RPM & Torque demand)
        # The motor experiences random but realistic shifts in load throughout its life
        cycle = (step / 30)  # cyclical behavior
        base_rpm = 1500 + 300 * np.sin(cycle)
        rpm = max(0, base_rpm + random.uniform(-20, 20))
        
        # Physics relationship: Torque is roughly inversely proportional to speed under constant power
        base_torque = 20.0 - (rpm - 1500) * 0.02 
        torque = max(2.0, base_torque + random.uniform(-1, 1))
        
        # 2. Simulate Wear & Degradation (Exponential degradation towards the end of life)
        life_fraction = step / total_steps
        # Health index starts at 1.0 (perfect) and drops to 0.0 (failure)
        health_index = max(0.0, 1.0 - (life_fraction ** 4) - random.uniform(0, 0.02))
        
        # Degradation factor increases friction as health drops
        degradation_factor = 1.0 + (1.0 - health_index) * 1.5 
        
        # 3. Derive Current and Temperature based on Physics + Degradation
        # Motor Current (Amps) increases with torque and internal friction (degradation)
        current = (torque * 1.8) * degradation_factor + random.uniform(-0.5, 0.5)
        
        # Temperature increases with current (Joule heating) and degradation friction
        thermal_load = (current ** 1.5) * 0.1 + (rpm * 0.005)
        temperature = ambient_temp + thermal_load + ((1.0 - health_index) * 40.0)
        
        # Vibration (RMS mm/s) increases slightly with RPM, heavily with degradation
        vibration = (rpm * 0.001) + ((1.0 - health_index) ** 2 * 12.0) + random.uniform(-0.2, 0.2)
        vibration = max(0.1, vibration)

        # 4. Calculate True Remaining Useful Life (RUL) in hours for ML targeting
        rul_hours = ((total_steps - step) * time_step_minutes) / 60.0

        # Calculate specific timestamp for this historical point
        point_time_ns = start_time_ns + (step * time_step_minutes * 60 * 10**9)

        # Create InfluxDB Point
        point = Point("motor_health") \
            .tag("motor_id", motor_id) \
            .field("rpm", float(rpm)) \
            .field("torque", float(torque)) \
            .field("current", float(current)) \
            .field("temperature", float(temperature)) \
            .field("vibration", float(vibration)) \
            .field("health_index", float(health_index)) \
            .field("RUL_hours", float(rul_hours)) \
            .time(point_time_ns, WritePrecision.NS)

        write_api.write(bucket=BUCKET, org=ORG, record=point)

    print(f"Successfully wrote lifecycle for {motor_id} to InfluxDB.")

# Simulate 3 different historical motors to give the ML model varied training instances
try:
    generate_lifecycle("motor_001_hist", total_hours=400)
    generate_lifecycle("motor_002_hist", total_hours=500)
    generate_lifecycle("motor_003_hist", total_hours=450)
    print("\nAll training data successfully generated. Go to InfluxDB to inspect!")
finally:
    client.close()