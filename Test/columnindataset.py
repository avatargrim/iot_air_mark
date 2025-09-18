import pandas as pd

df = pd.read_csv("IoT_Indoor_Air_Quality_Dataset_Clean.csv")
print(df["Ventilation Status"].unique()[:50])  # ดู 50 ค่าแรก
print("จำนวน missing:", df["Ventilation Status"].isna().sum())
print("จำนวนทั้งหมด:", len(df))
