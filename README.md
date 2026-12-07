# Motor Degradation Simulation & Live RUL Prediction

An end-to-end predictive maintenance pipeline that simulates industrial motor degradation, trains an **XGBoost** model to predict **Remaining Useful Life (RUL)**, streams live telemetry and predictions to **InfluxDB**, and visualizes asset health with automated email alerts in **Grafana**.

## System Architecture

```text
[1. Historical Generator] ──► [InfluxDB: motor_health] ──► Export CSV (30d)
                                                                 │
                                                                 ▼
[3. Live Stream & Inference] ◄── [xgboost_motor_model.pkl] ◄── [2. XGBoost Training]
        │
        ▼
[InfluxDB: motor_live_predictions] ──► [Grafana Dashboard] ──► [Email/Messaging Alerts]
```

---

## Project Structure

```text
.
├── grafana/
│   └── dashboards/
│       └── Grafana_dashboard.json   # Exported Grafana dashboard (Classic JSON)
├── .env.example                     # Environment variable template
├── .gitignore                       # Excludes .env, .venv, CSVs, and cache
├── requirements.txt                 # Python dependencies
├── generate_data.py                 # Step 1: Historical data generator
├── train_model.py                   # Step 2: Feature engineering & XGBoost training
├── live_predict.py                  # Step 3: Live telemetry & RUL inference
└── README.md
```

---

## Prerequisites

- **Python 3.10+**
- **InfluxDB 2.x** (running locally)
- **Grafana OSS** (built and tested on v12.2.1)

---

## Setup Instructions

### 1. Start and Configure InfluxDB
1. Start your local InfluxDB server (default: `http://localhost:8086`).
2. Open `http://localhost:8086` in your browser and complete initial setup.
3. Create (or note down) your:
   - **Organization (`ORG`)**
   - **Bucket (`BUCKET`)** — name this **`motor_live_stream`** to match the included Grafana dashboard queries out of the box, and set retention to at least **30 days** (or Never) so backtracked historical data is not dropped.
   - **API Token (`TOKEN`)** with read/write access to your bucket.

### 2. Clone Repo & Install Python Dependencies
```bash
git clone https://github.com/Srj-UDE/motor-predictive-maintenance-pipeline.git
cd motor-predictive-maintenance-pipeline

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:

```env
URL=http://localhost:8086
TOKEN=your-influxdb-api-token
ORG=your-influxdb-org
BUCKET=motor_live_stream
```

---

## Execution Order

Run the scripts in the following order:

### Step 1: Generate Historical Training Data
```bash
python generate_training_data.py
```
- Simulates 3 historical motor lifecycles at 10-minute intervals (**8,100 total data points**):
  - `motor_001_hist`: 400 hours (2,400 points)
  - `motor_002_hist`: 500 hours (3,000 points)
  - `motor_003_hist`: 450 hours (2,700 points)
- Models physics-based relationships between `rpm`, `torque`, `current`, `temperature`, `vibration`, `health_index`, and true `RUL_hours`, with exponential wear toward end-of-life.
- Writes all points to InfluxDB under the `motor_health` measurement.

**Export the training dataset from InfluxDB:**
1. Open InfluxDB **Data Explorer** and switch to **Script Editor**.
2. Set the time range to **Past 30d** and query your `motor_health` measurement without aggregation.
3. Download the CSV and save it in the project root as `Motor_123_data_combined.csv`.

---

### Step 2: Train the XGBoost Model
```bash
python train_xgboost_rul.py
```
- Loads `Motor_123_data_combined.csv` (skipping InfluxDB `#` metadata rows) and pivots long-format sensor data into wide-format features.
- Engineers rolling time-series features per motor:
  - `temp_rolling_mean` (3-step rolling mean)
  - `vib_rolling_std` (3-step rolling standard deviation)
  - `current_delta` (step-to-step current difference)
- Uses a **group-based split** to prevent data leakage: trains on `motor_001_hist` and `motor_002_hist`, and validates on unseen `motor_003_hist`.
- Prints **MAE** (in hours) and **$R^2$** score, and saves the trained model as `xgboost_motor_model.pkl`.

---

### Step 3: Run Live Telemetry & RUL Prediction
```bash
python xgboost_live_prediction.py
```
- Loads `xgboost_motor_model.pkl` and streams live sensor readings for `motor_production_01` every **1 second** to InfluxDB under the `motor_live_predictions` measurement.
- **Simulation behavior:**
  - `0–29s`: Healthy baseline operation (`status = Normal`).
  - `30s+`: Injects a progressive bearing defect (`status = Degrading`), increasing vibration, current, and temperature while RPM drops.
- Computes rolling features on the fly using sliding window buffers and predicts `predicted_RUL` in real time.
- **Safety cutoff:** Automatically terminates the simulation when `predicted_RUL <= 5.00` hours during an active fault.

---

## Grafana Visualization & Alerting

### 1. Connect Grafana to InfluxDB
1. Start your local Grafana server (default: `http://localhost:3000`).
2. Go to **Connections → Data sources → Add data source → InfluxDB**.
3. Select **Flux** as the query language and enter your `URL`, `ORG`, `BUCKET` (`motor_live_stream`), and `TOKEN`.
4. Click **Save & test**.

### 2. Import the Custom Dashboard
1. Go to **Dashboards → New → Import**.
2. Upload `grafana/dashboards/Grafana_dashboard.json`.
3. Select your configured InfluxDB data source when prompted and click **Import**.
4. The dashboard defaults to **Last 5 minutes** with **auto-refresh** enabled—start `xgboost_live_prediction.py` to watch the panels update in real time.

#### Included Dashboard Panels (`Motor_data_live_prediction`)
| Panel | Metric | Visual Thresholds |
| :--- | :--- | :--- |
| **Predicted Remaining Useful Life (Hours)** | `predicted_RUL` | Green ≥ 80h · Orange ≥ 40h · Red < 40h |
| **Motor Temperature (Celsius)** | `temperature` | Green < 70°C · Yellow ≥ 70°C · Red ≥ 100°C |
| **Motor Vibration (mm/s)** | `vibration` | Green < 7 mm/s · Yellow ≥ 7 mm/s · Red ≥ 10 mm/s |
| **Motor Current (amps)** | `current` | Green < 60 A · Yellow ≥ 60 A · Red ≥ 100 A |
| **Current vs temperature vs predicted_RUL vs vibration** | Combined view | Multi-series overlay for correlation tracking |

> **Note:** If you used a different InfluxDB bucket name than `motor_live_stream`, edit each panel's Flux query to replace `from(bucket: "motor_live_stream")` with your bucket name.

#### Grafana Dashboard Visuals

https://github.com/user-attachments/assets/4ce6a020-e50d-4ad5-b972-2892186c40c2

<img width="926" height="194" alt="Screenshot 2026-12-06 214539" src="https://github.com/user-attachments/assets/81926636-5d36-4e0b-9bbc-9b785b5fc3d6" />
<img width="926" height="166" alt="Screenshot 2026-12-06 214605" src="https://github.com/user-attachments/assets/f332b508-1e6b-4bf5-a358-b9221b29bdef" />
<img width="887" height="337" alt="Screenshot 2026-12-06 214733" src="https://github.com/user-attachments/assets/98e2bde7-d7c8-49bd-abb8-cc25dfc3e7ed" />

### 3. Configure Email Alerts
1. Enable `[smtp]` in your local `grafana.ini` (or `custom.ini`) with your mail server credentials and restart Grafana.
2. Go to **Alerting → Contact points → + New contact point**, choose **Email**, add your recipient address, and click **Test**.
3. Go to **Alerting → Alert rules → + New alert rule**, query `predicted_RUL` (or `vibration` / `temperature`) from `motor_live_predictions`, set your critical threshold condition, and route notifications to your Email contact point.
