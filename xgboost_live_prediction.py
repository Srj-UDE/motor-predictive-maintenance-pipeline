import time
import os 
import pickle
import random
import numpy as np
import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
URL = os.getenv("URL", "http://localhost:8086")
TOKEN = os.environ.get("TOKEN", "")  # default fallback if missing
ORG = os.getenv("ORG")
BUCKET = os.getenv("BUCKET")

# Load the pre-trained XGBoost Model
try:
    with open('xgboost_motor_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Pre-trained XGBoost Model loaded successfully.")
except FileNotFoundError:
    print("Error: 'xgboost_motor_model.pkl' not found. Run the training script first!")
    exit()

client = InfluxDBClient(url=URL, token=TOKEN, org=ORG)
write_api = client.write_api(write_options=SYNCHRONOUS)

# Sliding window buffers to calculate features on the fly
temp_history = [52.0, 52.0, 52.0]
vib_history = [1.5, 1.5, 1.5]
last_current = 22.0

print("Starting live motor stream with continuous XGBoost RUL estimation...")
print("Press Ctrl+C to stop simulation.\n")

step = 0
fault_active = False
fault_severity = 0.0

try:
    while True:
        step += 1
        
        # 1. SIMULATE LIVE MOTOR TELEMETRY 
        # First 30 seconds are healthy, then a bearing defect accelerates failure
        if step < 30:
            rpm = float(np.clip(1750.0 + random.uniform(-15, 15), 1700, 1800))
            torque = float(12.0 + (1750 - rpm) * 0.01 + random.uniform(-0.5, 0.5))
            current = float(torque * 1.8 + random.uniform(-0.2, 0.2))
            temperature = float(52.0 + random.uniform(-1.0, 1.0))
            vibration = float(1.5 + (rpm * 0.0002) + random.uniform(-0.1, 0.1))
            status = "Normal"
        else:
            if not fault_active:
                print("\n FAULT DETECTED: Bearing degradation beginning... \n")
                fault_active = True
            fault_severity += 0.04
            vibration = float(1.5 + (fault_severity * 2.8) + random.uniform(-0.4, 0.4))
            rpm = float(1750.0 - (fault_severity * 15))
            current = float((12.0 * 1.8) + (fault_severity * 4.5) + random.uniform(-0.5, 0.5))
            temperature = float(52.0 + (fault_severity * 7.5) + random.uniform(-0.5, 0.5))
            status = "Degrading"

        # 2. LIVE FEATURE ENGINEERING
        # Append latest values to our rolling history buffers
        temp_history.append(temperature)
        temp_history.pop(0)
        vib_history.append(vibration)
        vib_history.pop(0)
        
        # Calculate exactly the same features the model was trained on
        temp_rolling_mean = np.mean(temp_history)
        vib_rolling_std   = np.std(vib_history)
        current_delta     = current - last_current
        last_current      = current

        # 3. EXECUTE MACHINE LEARNING INFERENCE 
        # Map parameters to a DataFrame matching the model's exact input features
        live_features = pd.DataFrame([{
            'rpm': rpm, 'torque': torque, 'current': current, 
            'temperature': temperature, 'vibration': vibration,
            'temp_rolling_mean': temp_rolling_mean, 
            'vib_rolling_std': vib_rolling_std, 'current_delta': current_delta
        }])
        
        # Predict Remaining Useful Life
        predicted_rul = float(model.predict(live_features)[0])
        predicted_rul = max(0.0, predicted_rul)  # Clip at 0 to prevent negative hours

        # 4. STREAM TO INFLUXDB 
        point = Point("motor_live_predictions") \
            .tag("motor_id", "motor_production_01") \
            .tag("status", status) \
            .field("rpm", rpm) \
            .field("temperature", temperature) \
            .field("vibration", vibration) \
            .field("current", current) \
            .field("predicted_RUL", predicted_rul) \
            .time(time.time_ns(), WritePrecision.NS)

        write_api.write(bucket=BUCKET, org=ORG, record=point)
        
        # Console output
        print(f"Time: {step}s | Status: {status:<10} | Temp: {temperature:.1f}°C | Vib: {vibration:.2f}mm/s | Predicted RUL: {predicted_rul:.2f} Hours")
        
        if predicted_rul <= 5.00 and fault_active:
            print("\n CRITICAL: Predicted RUL reached 5 hours. Shutting down system safely. ")
            break
            
        time.sleep(1.0) # Pause for 1 second between streaming steps

except KeyboardInterrupt:
    print("\nLive prediction stream terminated manually.")
finally:
    client.close()