import pandas as pd
import numpy as np

# Load data
demand_df = pd.read_csv("1_data/raw/synthetic_blood_multi_product.csv")
cost_df = pd.read_csv("cost_parameters.csv")
demand_df['Date'] = pd.to_datetime(demand_df['Date'])

# Convert cost dataframe to dictionary
costs = {}
for _, row in cost_df.iterrows():
    costs[row['Component']] = row.to_dict()


def simulate_product(product_name, demand_col, emergency_col, regular_col):

    params = costs[product_name]
    shelf_life = int(params["Shelf_Life_Days"])
    holding_cost = params["Holding_Cost_per_Unit_per_Day"]
    shortage_emergency = params["Shortage_Penalty_Emergency"]
    shortage_regular = params["Shortage_Penalty_Regular"]
    wastage_cost = params["Wastage_Cost_per_Unit"]
    capacity = int(params["Storage_Capacity"])

    inventory = []  # FIFO inventory: list of (quantity, age)

    total_holding = 0
    total_shortage = 0
    total_wastage = 0
    total_demand = 0
    total_served = 0

    for i in range(len(demand_df)):

        # ==========================
        # Replenishment (Static Policy)
        # ==========================
        total_inventory = sum(q for q, _ in inventory)
        replenish_qty = capacity - total_inventory
        if replenish_qty > 0:
            inventory.append([replenish_qty, 0])

        # ==========================
        # Aging Inventory
        # ==========================
        for item in inventory:
            item[1] += 1

        # Remove expired
        new_inventory = []
        for qty, age in inventory:
            if age > shelf_life:
                total_wastage += qty * wastage_cost
            else:
                new_inventory.append([qty, age])
        inventory = new_inventory

        # ==========================
        # Demand Fulfillment
        # ==========================
        emergency_demand = demand_df.loc[i, emergency_col]
        regular_demand = demand_df.loc[i, regular_col]

        total_demand += emergency_demand + regular_demand

        # Serve Emergency First
        for demand_type, penalty in [(emergency_demand, shortage_emergency),
                                     (regular_demand, shortage_regular)]:

            remaining = demand_type

            while remaining > 0 and inventory:
                qty, age = inventory[0]

                if qty <= remaining:
                    remaining -= qty
                    total_served += qty
                    inventory.pop(0)
                else:
                    inventory[0][0] -= remaining
                    total_served += remaining
                    remaining = 0

            if remaining > 0:
                total_shortage += remaining * penalty

        # ==========================
        # Holding Cost
        # ==========================
        current_inventory = sum(q for q, _ in inventory)
        total_holding += current_inventory * holding_cost

    service_level = (total_served / total_demand) * 100

    return {
        "Holding Cost": round(total_holding, 2),
        "Shortage Cost": round(total_shortage, 2),
        "Wastage Cost": round(total_wastage, 2),
        "Total Cost": round(total_holding + total_shortage + total_wastage, 2),
        "Service Level (%)": round(service_level, 2)
    }


# ==========================
# RUN SIMULATION
# ==========================

rbc_results = simulate_product("RBC", "RBC_Demand", "Emergency_RBC", "Regular_RBC")
plt_results = simulate_product("Platelet", "Platelet_Demand", "Emergency_PLT", "Regular_PLT")

print("\n===== MULTI-PRODUCT BASELINE RESULTS =====\n")
print("RBC →", rbc_results)
print("Platelet →", plt_results)
