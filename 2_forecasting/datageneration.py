import pandas as pd
import numpy as np

np.random.seed(42)

days = 730  # 2 years
dates = pd.date_range(start="2023-01-01", periods=days)

# =====================================================
# 🩸 RBC DEMAND GENERATION (Long shelf life, moderate volatility)
# =====================================================

base_rbc = 120
weekly_rbc = 15 * np.sin(2 * np.pi * np.arange(days) / 7)
yearly_rbc = 20 * np.sin(2 * np.pi * np.arange(days) / 365)
trend_rbc = np.linspace(0, 30, days)
noise_rbc = np.random.normal(0, 10, days)
spike_rbc = np.random.choice([0, 40], size=days, p=[0.92, 0.08])

rbc_demand = base_rbc + weekly_rbc + yearly_rbc + trend_rbc + noise_rbc + spike_rbc
rbc_demand = np.round(np.maximum(rbc_demand, 20)).astype(int)

rbc_emergency_ratio = np.random.uniform(0.2, 0.35, days)
emergency_rbc = np.round(rbc_demand * rbc_emergency_ratio).astype(int)
regular_rbc = rbc_demand - emergency_rbc


# =====================================================
# 🧪 PLATELET DEMAND GENERATION (Short shelf life, high volatility)
# =====================================================

base_plt = 30
weekly_plt = 8 * np.sin(2 * np.pi * np.arange(days) / 7)
yearly_plt = 10 * np.sin(2 * np.pi * np.arange(days) / 365)
trend_plt = np.linspace(0, 10, days)
noise_plt = np.random.normal(0, 6, days)
spike_plt = np.random.choice([0, 20], size=days, p=[0.9, 0.1])

plt_demand = base_plt + weekly_plt + yearly_plt + trend_plt + noise_plt + spike_plt
plt_demand = np.round(np.maximum(plt_demand, 5)).astype(int)

# Platelets have higher emergency proportion
plt_emergency_ratio = np.random.uniform(0.4, 0.6, days)
emergency_plt = np.round(plt_demand * plt_emergency_ratio).astype(int)
regular_plt = plt_demand - emergency_plt


# =====================================================
# FINAL DATAFRAME
# =====================================================

df = pd.DataFrame({
    "Date": dates,

    # RBC
    "RBC_Demand": rbc_demand,
    "Emergency_RBC": emergency_rbc,
    "Regular_RBC": regular_rbc,

    # Platelets
    "Platelet_Demand": plt_demand,
    "Emergency_PLT": emergency_plt,
    "Regular_PLT": regular_plt
})

df.to_csv("1_data/raw/synthetic_blood_multi_product.csv", index=False)

print("Multi-product dataset created successfully.")
print(df.head())
