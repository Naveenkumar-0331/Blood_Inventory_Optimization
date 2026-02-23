import pandas as pd
import numpy as np

# Load datasets
demand_df = pd.read_csv("1_data/raw/synthetic_blood_demand.csv")
cost_df = pd.read_csv("cost_parameters.csv")

# Extract RBC parameters
rbc_params = cost_df[cost_df["Component"] == "RBC"].iloc[0]

shelf_life = int(rbc_params["Shelf_Life_Days"])
holding_cost = rbc_params["Holding_Cost_per_Unit_per_Day"]
shortage_emergency_penalty = rbc_params["Shortage_Penalty_Emergency"]
shortage_regular_penalty = rbc_params["Shortage_Penalty_Regular"]
wastage_cost = rbc_params["Wastage_Cost_per_Unit"]
capacity = rbc_params["Storage_Capacity"]

# -----------------------------
# BASELINE POLICY PARAMETERS
# -----------------------------
reorder_point = 70
reorder_quantity = 70
lead_time = 2   # 🔥 Added lead time (important)

# Initialize inventory (all fresh)
inventory = [0] * shelf_life
inventory[0] = 140

# Track pending orders (arrival_day, quantity)
pending_orders = []

# Tracking metrics
total_holding_cost = 0
total_wastage_cost = 0
total_shortage_cost = 0
total_shortage_units = 0
total_wastage_units = 0
total_demand = 0

# -----------------------------
# SIMULATION LOOP
# -----------------------------
for day, row in demand_df.iterrows():

    demand = int(row["RBC_Demand"])
    emergency = int(row["Emergency_RBC"])
    regular = int(row["Regular_RBC"])

    total_demand += demand

    # 1️⃣ Receive pending orders
    arrivals_today = [order for order in pending_orders if order[0] == day]
    for arrival in arrivals_today:
        inventory[0] += arrival[1]

    # Remove received orders from pending list
    pending_orders = [order for order in pending_orders if order[0] > day]

    # 2️⃣ Remove expired units
    expired_units = inventory[-1]
    total_wastage_units += expired_units
    total_wastage_cost += expired_units * wastage_cost

    # Shift inventory ages
    inventory = [0] + inventory[:-1]

    # 3️⃣ Fulfill demand (FIFO)
    remaining_demand = demand

    for i in range(shelf_life):
        if inventory[i] > 0 and remaining_demand > 0:
            used = min(inventory[i], remaining_demand)
            inventory[i] -= used
            remaining_demand -= used

    # 4️⃣ Shortage handling
    if remaining_demand > 0:
        emergency_short = min(remaining_demand, emergency)
        regular_short = remaining_demand - emergency_short

        total_shortage_cost += (
            emergency_short * shortage_emergency_penalty +
            regular_short * shortage_regular_penalty
        )

        total_shortage_units += remaining_demand

    # 5️⃣ Holding cost
    daily_inventory = sum(inventory)
    total_holding_cost += daily_inventory * holding_cost

    # 6️⃣ Reorder decision (consider pending stock too)
    pipeline_inventory = sum([order[1] for order in pending_orders])
    effective_inventory = daily_inventory + pipeline_inventory

    if effective_inventory < reorder_point:
        order_qty = min(reorder_quantity, capacity - daily_inventory)
        arrival_day = day + lead_time
        pending_orders.append((arrival_day, order_qty))

# -----------------------------
# FINAL RESULTS
# -----------------------------
total_cost = total_holding_cost + total_wastage_cost + total_shortage_cost
service_level = 1 - (total_shortage_units / total_demand)

print("----- BASELINE RESULTS -----")
print(f"Total Cost: {round(total_cost,2)}")
print(f"Total Holding Cost: {round(total_holding_cost,2)}")
print(f"Total Wastage Units: {total_wastage_units}")
print(f"Total Shortage Units: {total_shortage_units}")
print(f"Total Wastage Cost: {round(total_wastage_cost,2)}")
print(f"Total Shortage Cost: {round(total_shortage_cost,2)}")
print(f"Service Level: {round(service_level*100,2)}%")
