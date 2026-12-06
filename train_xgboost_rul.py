import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

# 1. LOAD AND PREPROCESS DATA
print("Loading and restructuring InfluxDB raw data...")
df = pd.read_csv("Motor_123_data_combined.csv", comment="#") #"Motor_123_data_combined" combined the historical data from Motor 1,2 & 3.

# Pivot long-format sensor data into wide-format features
pivoted_df = df.pivot_table(
    index=['motor_id', '_time'], 
    columns='_field', 
    values='_value'
).reset_index()

# Chronological sorting per asset group
pivoted_df['_time'] = pd.to_datetime(pivoted_df['_time'])
pivoted_df = pivoted_df.sort_values(by=['motor_id', '_time']).reset_index(drop=True)


# 2. FEATURE ENGINEERING (Rolling Trends)
print("Engineering rolling time-series features...")
processed_groups = []
for motor_id, group in pivoted_df.groupby('motor_id'):
    group = group.copy()
    
    # Smooth thermal peaks and track vibration variance spikes
    group['temp_rolling_mean'] = group['temperature'].rolling(window=3, min_periods=1).mean()
    group['vib_rolling_std'] = group['vibration'].rolling(window=3, min_periods=1).std().fillna(0)
    group['current_delta'] = group['current'].diff().fillna(0)
    
    processed_groups.append(group)

ml_ready_df = pd.concat(processed_groups, axis=0).reset_index(drop=True)

# Define feature names & target label
features = [
    'rpm', 'torque', 'current', 'temperature', 'vibration', 
    'temp_rolling_mean', 'vib_rolling_std', 'current_delta'
]
target = 'RUL_hours'


# 3. GROUP-BASED SPLIT (Preventing Data Leakage)
# Train on Motors 1 and 2, validate entirely on unseen Motor 3
train_mask = ml_ready_df['motor_id'].isin(['motor_001_hist', 'motor_002_hist'])
test_mask = ml_ready_df['motor_id'].isin(['motor_003_hist'])

X_train = ml_ready_df[train_mask][features]
y_train = ml_ready_df[train_mask][target]

X_test = ml_ready_df[test_mask][features]
y_test = ml_ready_df[test_mask][target]


# 4. TRAINING THE XGBOOST MODEL

print("Training XGBoost Regressor")
xgb_model = xgb.XGBRegressor(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.08,
    random_state=42
)
xgb_model.fit(X_train, y_train)


# 5. VALIDATION & PERFORMANCE EVALUATION
predictions = xgb_model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n=== MODEL PERFORMANCE METRICS (On Unseen Motor 3) ===")
print(f"Mean Absolute Error (MAE): {mae:.2f} Hours")
print(f"R² Fit Score: {r2*100:.2f}%")

# Save the trained model parameters to disk
with open('xgboost_motor_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)
print("\nSaved trained model artifact as 'xgboost_motor_model.pkl'")