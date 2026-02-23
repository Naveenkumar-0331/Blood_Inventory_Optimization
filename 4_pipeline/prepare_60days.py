import pandas as pd

df = pd.read_csv("1_data/raw/synthetic_blood_multi_product.csv")
df_60 = df.iloc[:60]

df_60.to_csv("1_data/processed/synthetic_blood_60days.csv", index=False)

print("60-day dataset created.")
