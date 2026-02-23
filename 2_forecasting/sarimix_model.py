import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------
# 1. Load Data
# -----------------------------
df = pd.read_csv("1_data/raw/synthetic_blood_730days.csv")
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)


# Ensure total demand columns exist
df["RBC_Demand"] = df["Emergency_RBC"] + df["Regular_RBC"]
df["Platelet_Demand"] = df["Emergency_PLT"] + df["Regular_PLT"]

# -----------------------------
# 2. Train-Test Split (80/20)
# -----------------------------
test_size = len(df) - train_size

train_size = int(len(df) * 0.8)


train_rbc = df["RBC_Demand"][:train_size]
test_rbc = df["RBC_Demand"][train_size:]

train_plt = df["Platelet_Demand"][:train_size]
test_plt = df["Platelet_Demand"][train_size:]

# -----------------------------
# 3. Fit SARIMAX for RBC
# -----------------------------
model_rbc = SARIMAX(
    train_rbc,
    order=(1,1,1),
    seasonal_order=(1,1,1,7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results_rbc = model_rbc.fit(disp=False)

forecast_rbc = results_rbc.predict(
    start=test_rbc.index[0],
    end=test_rbc.index[-1]
)

# -----------------------------
# 4. Fit SARIMAX for Platelets
# -----------------------------
model_plt = SARIMAX(
    train_plt,
    order=(1,1,1),
    seasonal_order=(1,1,1,7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results_plt = model_plt.fit(disp=False)

forecast_plt = results_plt.predict(
    start=test_plt.index[0],
    end=test_plt.index[-1]
)

# -----------------------------
# 5. Evaluation (RBC only shown)
# -----------------------------
mae = mean_absolute_error(test_rbc, forecast_rbc)
rmse = np.sqrt(mean_squared_error(test_rbc, forecast_rbc))

mape = np.mean(
    np.abs((test_rbc - forecast_rbc) / np.maximum(test_rbc, 1))
) * 100

print("----- SARIMAX RBC RESULTS -----")
print(f"MAE: {round(mae,2)}")
print(f"RMSE: {round(rmse,2)}")
print(f"MAPE: {round(mape,2)}%")

# -----------------------------
# 6. Split into Emergency / Regular
# -----------------------------
rbc_ratio = df["Emergency_RBC"].sum() / df["RBC_Demand"].sum()
plt_ratio = df["Emergency_PLT"].sum() / df["Platelet_Demand"].sum()

forecast_output = pd.DataFrame()
forecast_output["Date"] = forecast_rbc.index

forecast_output["Emergency_RBC"] = forecast_rbc.values * rbc_ratio
forecast_output["Regular_RBC"] = forecast_rbc.values * (1 - rbc_ratio)

forecast_output["Emergency_PLT"] = forecast_plt.values * plt_ratio
forecast_output["Regular_PLT"] = forecast_plt.values * (1 - plt_ratio)

# -----------------------------
# 7. Save for MILP
# -----------------------------
forecast_output.to_csv("1_data/processed/forecast_sarimax_output.csv", index=False)

print("\nForecast saved as forecast_sarimax_output.csv (MILP Ready)")

# -----------------------------
# 8. Plot
# -----------------------------
plt.figure(figsize=(12,6))
plt.plot(test_rbc, label="Actual RBC")
plt.plot(forecast_rbc, label="Forecast RBC")
plt.legend()
plt.title("SARIMAX RBC Forecast vs Actual")
plt.show()