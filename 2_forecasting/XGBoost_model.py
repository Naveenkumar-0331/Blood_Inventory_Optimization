import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# -----------------------------
# 1. Load SAME Data as SARIMAX
# -----------------------------
df = pd.read_csv("1_data/raw/synthetic_blood_730days.csv")
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values("Date")
df.set_index('Date', inplace=True)

# Create total demand columns (same as SARIMAX)
df["RBC_Demand"] = df["Emergency_RBC"] + df["Regular_RBC"]
df["Platelet_Demand"] = df["Emergency_PLT"] + df["Regular_PLT"]

# -----------------------------
# 2. Feature Engineering Function
# -----------------------------
def create_features(data, target_col):
    df_feat = data.copy()

    df_feat['lag_1'] = df_feat[target_col].shift(1)
    df_feat['lag_7'] = df_feat[target_col].shift(7)
    df_feat['lag_14'] = df_feat[target_col].shift(14)

    df_feat['rolling_mean_7'] = df_feat[target_col].shift(1).rolling(7).mean()
    df_feat['rolling_std_7'] = df_feat[target_col].shift(1).rolling(7).std()

    df_feat['day_of_week'] = df_feat.index.dayofweek
    df_feat['month'] = df_feat.index.month
    df_feat['is_weekend'] = (df_feat['day_of_week'] >= 5).astype(int)

    df_feat.dropna(inplace=True)

    return df_feat

# -----------------------------
# 3. RBC MODEL
# -----------------------------
df_rbc = create_features(df, "RBC_Demand")

train_size = int(len(df_rbc) * 0.8)
train_rbc = df_rbc.iloc[:train_size]
test_rbc = df_rbc.iloc[train_size:]

X_train_rbc = train_rbc.drop(columns=["RBC_Demand"])
y_train_rbc = train_rbc["RBC_Demand"]

X_test_rbc = test_rbc.drop(columns=["RBC_Demand"])
y_test_rbc = test_rbc["RBC_Demand"]

model_rbc = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model_rbc.fit(X_train_rbc, y_train_rbc)
forecast_rbc = model_rbc.predict(X_test_rbc)

# -----------------------------
# 4. PLATELET MODEL
# -----------------------------
df_plt = create_features(df, "Platelet_Demand")

train_plt = df_plt.iloc[:train_size]
test_plt = df_plt.iloc[train_size:]

X_train_plt = train_plt.drop(columns=["Platelet_Demand"])
y_train_plt = train_plt["Platelet_Demand"]

X_test_plt = test_plt.drop(columns=["Platelet_Demand"])
y_test_plt = test_plt["Platelet_Demand"]

model_plt = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model_plt.fit(X_train_plt, y_train_plt)
forecast_plt = model_plt.predict(X_test_plt)

# -----------------------------
# 5. Evaluation (RBC for comparison)
# -----------------------------
mae = mean_absolute_error(y_test_rbc, forecast_rbc)
rmse = np.sqrt(mean_squared_error(y_test_rbc, forecast_rbc))
mape = np.mean(
    np.abs((y_test_rbc - forecast_rbc) / np.maximum(y_test_rbc, 1))
) * 100

print("----- XGBOOST RBC RESULTS -----")
print(f"MAE: {round(mae,2)}")
print(f"RMSE: {round(rmse,2)}")
print(f"MAPE: {round(mape,2)}%")

# -----------------------------
# 6. Split into Emergency / Regular (Same as SARIMAX)
# -----------------------------
rbc_ratio = df["Emergency_RBC"].sum() / df["RBC_Demand"].sum()
plt_ratio = df["Emergency_PLT"].sum() / df["Platelet_Demand"].sum()

forecast_output = pd.DataFrame()
forecast_output["Date"] = y_test_rbc.index

forecast_output["Emergency_RBC"] = forecast_rbc * rbc_ratio
forecast_output["Regular_RBC"] = forecast_rbc * (1 - rbc_ratio)

forecast_output["Emergency_PLT"] = forecast_plt * plt_ratio
forecast_output["Regular_PLT"] = forecast_plt * (1 - plt_ratio)

# -----------------------------
# 7. Save for MILP
# -----------------------------
forecast_output.to_csv("1_data/processed/forecast_xgb_output.csv", index=False)

print("\nForecast saved as forecast_xgb_output.csv (MILP Ready)")