import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# =========================================================
# 1. LOAD DATA
# =========================================================

demand_df = pd.read_csv("1_data/raw/synthetic_blood_demand.csv")
cost_df = pd.read_csv("3_optimization/cost_parameters.csv")

demand_df['Date'] = pd.to_datetime(demand_df['Date'])
demand_df = demand_df.sort_values("Date")
demand_df.set_index('Date', inplace=True)
demand_df = demand_df.asfreq("D")  # remove frequency warning

series = demand_df["RBC_Demand"]

# =========================================================
# 2. COST PARAMETERS
# =========================================================

rbc_params = cost_df[cost_df["Component"] == "RBC"].iloc[0]

shelf_life = int(rbc_params["Shelf_Life_Days"])
holding_cost = rbc_params["Holding_Cost_per_Unit_per_Day"]
shortage_penalty = rbc_params["Shortage_Penalty_Emergency"]
wastage_cost = rbc_params["Wastage_Cost_per_Unit"]
capacity = rbc_params["Storage_Capacity"]

lead_time = 2
safety_stock = 20
reorder_quantity = 70

# =========================================================
# 3. TRAIN / TEST SPLIT
# =========================================================

train_size = int(len(series) * 0.8)
train = series.iloc[:train_size]
test = series.iloc[train_size:]

# =========================================================
# 4. SARIMAX FORECAST
# =========================================================

sarimax_model = SARIMAX(
    train,
    order=(1,1,1),
    seasonal_order=(1,1,1,7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarimax_fit = sarimax_model.fit(disp=False)
sarimax_forecast = sarimax_fit.forecast(steps=len(test))
sarimax_forecast.index = test.index  # force alignment

# Forecast Accuracy
sarimax_mae = mean_absolute_error(test, sarimax_forecast)
sarimax_rmse = np.sqrt(mean_squared_error(test, sarimax_forecast))

# =========================================================
# 5. XGBOOST FORECAST
# =========================================================

df_ml = demand_df.copy()

df_ml['lag_1'] = df_ml['RBC_Demand'].shift(1)
df_ml['lag_7'] = df_ml['RBC_Demand'].shift(7)
df_ml['lag_14'] = df_ml['RBC_Demand'].shift(14)

df_ml['rolling_mean_7'] = df_ml['RBC_Demand'].shift(1).rolling(7).mean()
df_ml['rolling_std_7'] = df_ml['RBC_Demand'].shift(1).rolling(7).std()

df_ml['day_of_week'] = df_ml.index.dayofweek
df_ml['month'] = df_ml.index.month
df_ml['is_weekend'] = (df_ml['day_of_week'] >= 5).astype(int)

df_ml.dropna(inplace=True)

train_ml = df_ml.iloc[:int(len(df_ml)*0.8)]
test_ml = df_ml.iloc[int(len(df_ml)*0.8):]

X_train = train_ml.drop(columns=["RBC_Demand"])
y_train = train_ml["RBC_Demand"]

X_test = test_ml.drop(columns=["RBC_Demand"])
y_test = test_ml["RBC_Demand"]

xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(X_train, y_train)
xgb_forecast = pd.Series(xgb_model.predict(X_test), index=y_test.index)

# Align based on common dates only
common_index = test.index.intersection(xgb_forecast.index)

aligned_test = test.loc[common_index]
aligned_xgb_forecast = xgb_forecast.loc[common_index]

xgb_mae = mean_absolute_error(aligned_test, aligned_xgb_forecast)
xgb_rmse = np.sqrt(mean_squared_error(aligned_test, aligned_xgb_forecast))

# =========================================================
# 6. INVENTORY SIMULATOR
# =========================================================

def run_inventory(actual_demand, forecast=None):

    inventory = [0] * shelf_life
    inventory[0] = 140

    pending_orders = []

    total_holding = 0
    total_wastage = 0
    total_shortage = 0
    total_shortage_units = 0
    total_demand = 0

    for day_idx, date in enumerate(actual_demand.index):

        demand = int(actual_demand.loc[date])
        total_demand += demand

        # Receive orders
        arrivals = [o for o in pending_orders if o[0] == day_idx]
        for arr in arrivals:
            inventory[0] += arr[1]
        pending_orders = [o for o in pending_orders if o[0] > day_idx]

        # Expiry
        expired = inventory[-1]
        total_wastage += expired * wastage_cost
        inventory = [0] + inventory[:-1]

        # Fulfill demand
        remaining = demand
        for i in range(shelf_life):
            used = min(inventory[i], remaining)
            inventory[i] -= used
            remaining -= used
            if remaining == 0:
                break

        if remaining > 0:
            total_shortage_units += remaining
            total_shortage += remaining * shortage_penalty

        daily_inventory = sum(inventory)
        total_holding += daily_inventory * holding_cost

        # Reorder logic
        if forecast is None:
            reorder_point = 70
        else:
            predicted = forecast.loc[date]
            reorder_point = predicted * lead_time + safety_stock

        pipeline = sum([o[1] for o in pending_orders])
        effective_inventory = daily_inventory + pipeline

        if effective_inventory < reorder_point:
            order_qty = min(reorder_quantity, capacity - daily_inventory)
            pending_orders.append((day_idx + lead_time, order_qty))

    total_cost = total_holding + total_wastage + total_shortage
    service_level = 1 - (total_shortage_units / total_demand)

    return round(total_cost,2), round(service_level*100,2)

# =========================================================
# 7. RUN INVENTORY POLICIES
# =========================================================

static_cost, static_sl = run_inventory(test)
sarimax_cost, sarimax_sl = run_inventory(test, sarimax_forecast)
xgb_cost, xgb_sl = run_inventory(aligned_test, aligned_xgb_forecast)


# =========================================================
# 8. FINAL OUTPUT
# =========================================================

print("\n===== FORECAST ACCURACY =====")
print(f"SARIMAX → MAE: {round(sarimax_mae,2)}, RMSE: {round(sarimax_rmse,2)}")
print(f"XGBOOST → MAE: {round(xgb_mae,2)}, RMSE: {round(xgb_rmse,2)}")

print("\n===== INVENTORY PERFORMANCE =====")
print(f"STATIC   → Cost: {static_cost}, Service Level: {static_sl}%")
print(f"SARIMAX  → Cost: {sarimax_cost}, Service Level: {sarimax_sl}%")
print(f"XGBOOST  → Cost: {xgb_cost}, Service Level: {xgb_sl}%")

print("\n===== % COST REDUCTION vs STATIC =====")
print(f"SARIMAX Improvement: {round((static_cost - sarimax_cost)/static_cost*100,2)}%")
print(f"XGBOOST Improvement: {round((static_cost - xgb_cost)/static_cost*100,2)}%")
