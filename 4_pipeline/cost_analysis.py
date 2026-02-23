import pandas as pd
import numpy as np

np.random.seed(42)

# -----------------------------
# 1. BASE PARAMETER RANGES
# -----------------------------

components = ["RBC", "Platelet"]

data = []

for comp in components:
    
    if comp == "RBC":
        shelf_life = 42
        holding_cost = np.random.uniform(2.5, 3.5)
        shortage_emergency = np.random.uniform(90, 110)
        shortage_regular = np.random.uniform(35, 45)
        wastage_cost = np.random.uniform(18, 25)
        storage_capacity = 400
        
    elif comp == "Platelet":
        shelf_life = 5
        holding_cost = np.random.uniform(3.5, 4.5)
        shortage_emergency = np.random.uniform(110, 130)
        shortage_regular = np.random.uniform(50, 65)
        wastage_cost = np.random.uniform(22, 30)
        storage_capacity = 120

    data.append([
        comp,
        round(shelf_life, 2),
        round(holding_cost, 2),
        round(shortage_emergency, 2),
        round(shortage_regular, 2),
        round(wastage_cost, 2),
        storage_capacity
    ])

columns = [
    "Component",
    "Shelf_Life_Days",
    "Holding_Cost_per_Unit_per_Day",
    "Shortage_Penalty_Emergency",
    "Shortage_Penalty_Regular",
    "Wastage_Cost_per_Unit",
    "Storage_Capacity"
]

cost_df = pd.DataFrame(data, columns=columns)

cost_df.to_csv("3_optimization/cost_parameters.csv", index=False)

print("Cost parameter dataset generated successfully!")
print(cost_df)
