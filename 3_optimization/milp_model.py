import pandas as pd
import pulp

# ===============================
# LOAD DATA
# ===============================

demand_df = pd.read_csv("1_data/processed/forecast_sarimax_output.csv")
cost_df = pd.read_csv("3_optimization/cost_parameters.csv")

products = ["RBC", "Platelet"]

# Convert cost table to dictionary
costs = {}
for _, row in cost_df.iterrows():
    costs[row["Component"]] = row.to_dict()

T = len(demand_df)

# ===============================
# ROBUST PARAMETERS
# ===============================

alpha = 0.15      # Demand variability (15%)
z = 1.65          # 95% confidence
inflation = 1 + z * alpha   # ≈ 1.2475

# ===============================
# CREATE MODEL
# ===============================

model = pulp.LpProblem("Robust_FIFO_Multi_Product_ServiceLevel", pulp.LpMinimize)

# ===============================
# DECISION VARIABLES
# ===============================

Q = {}
I = {}
X = {}
ShortE = {}
ShortR = {}
W = {}

for p in products:

    shelf = int(costs[p]["Shelf_Life_Days"])

    for t in range(T):

        Q[p, t] = pulp.LpVariable(f"Q_{p}_{t}", lowBound=0)

        ShortE[p, t] = pulp.LpVariable(f"ShortE_{p}_{t}", lowBound=0)
        ShortR[p, t] = pulp.LpVariable(f"ShortR_{p}_{t}", lowBound=0)

        W[p, t] = pulp.LpVariable(f"W_{p}_{t}", lowBound=0)

        for a in range(1, shelf + 1):
            I[p, t, a] = pulp.LpVariable(f"I_{p}_{t}_{a}", lowBound=0)
            X[p, t, a] = pulp.LpVariable(f"X_{p}_{t}_{a}", lowBound=0)

# ===============================
# OBJECTIVE FUNCTION
# ===============================

total_cost = []

for p in products:

    params = costs[p]
    holding = params["Holding_Cost_per_Unit_per_Day"]
    penE = params["Shortage_Penalty_Emergency"]
    penR = params["Shortage_Penalty_Regular"]
    waste_cost = params["Wastage_Cost_per_Unit"]
    shelf = int(params["Shelf_Life_Days"])

    for t in range(T):

        total_cost.append(
            holding * pulp.lpSum(I[p, t, a] for a in range(1, shelf + 1))
        )

        total_cost.append(penE * ShortE[p, t])
        total_cost.append(penR * ShortR[p, t])
        total_cost.append(waste_cost * W[p, t])

model += pulp.lpSum(total_cost)

# ===============================
# CONSTRAINTS
# ===============================

for p in products:

    params = costs[p]
    shelf = int(params["Shelf_Life_Days"])
    capacity = params["Storage_Capacity"]

    for t in range(T):

        # ---------------------------
        # Demand (Robust Inflated)
        # ---------------------------
        if p == "RBC":
            emergency = demand_df.loc[t, "Emergency_RBC"]
            regular = demand_df.loc[t, "Regular_RBC"]
        else:
            emergency = demand_df.loc[t, "Emergency_PLT"]
            regular = demand_df.loc[t, "Regular_PLT"]

        robust_emergency = emergency * inflation
        robust_regular = regular * inflation

        total_demand = robust_emergency + robust_regular

        # ---------------------------
        # Demand satisfaction
        # ---------------------------
        model += (
            pulp.lpSum(X[p, t, a] for a in range(1, shelf + 1))
            + ShortE[p, t]
            + ShortR[p, t]
            == total_demand
        )

        # Cannot consume more than available
        for a in range(1, shelf + 1):
            model += X[p, t, a] <= I[p, t, a]

        # Capacity constraint
        model += (
            pulp.lpSum(I[p, t, a] for a in range(1, shelf + 1))
            <= capacity
        )

        # ---------------------------
        # Inventory Flow (1-Day Lead Time)
        # ---------------------------

        if t == 0:

            model += I[p, t, 1] == 0

            for a in range(2, shelf + 1):
                model += I[p, t, a] == 0

            model += W[p, t] == 0

        else:

            model += I[p, t, 1] == Q[p, t-1]

            for a in range(2, shelf + 1):
                model += (
                    I[p, t, a]
                    == I[p, t-1, a-1] - X[p, t-1, a-1]
                )

            model += (
                W[p, t]
                == I[p, t-1, shelf] - X[p, t-1, shelf]
            )

# ===============================
# SERVICE LEVEL CONSTRAINT (95% Emergency)
# ===============================

for p in products:

    if p == "RBC":
        total_emergency = demand_df["Emergency_RBC"].sum()
    else:
        total_emergency = demand_df["Emergency_PLT"].sum()

    model += (
        pulp.lpSum(ShortE[p, t] for t in range(T))
        <= 0.05 * total_emergency
    )

# ===============================
# SOLVE
# ===============================

model.solve()

# ===============================
# RESULTS
# ===============================

print("\n===== ROBUST + SERVICE LEVEL RESULTS=====")

def safe(v):
    return 0 if v is None else v

for p in products:

    total_order = sum(safe(Q[p, t].varValue) for t in range(T))

    total_shortE = sum(safe(ShortE[p, t].varValue) for t in range(T))
    total_shortR = sum(safe(ShortR[p, t].varValue) for t in range(T))
    total_waste = sum(safe(W[p, t].varValue) for t in range(T))

    print(f"\nProduct: {p}")
    print("Total Ordered:", round(total_order, 2))
    print("Emergency Shortage:", round(total_shortE, 2))
    print("Regular Shortage:", round(total_shortR, 2))
    print("Total Wastage:", round(total_waste, 2))

print("\nTotal Cost:", round(pulp.value(model.objective), 2))