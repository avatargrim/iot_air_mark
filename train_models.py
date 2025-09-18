import pandas as pd
import joblib, json, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# โหลดข้อมูล
df = pd.read_csv("IoT_Indoor_Air_Quality_Dataset_Clean.csv")

# ✅ Normalize ชื่อคอลัมน์
df = df.rename(columns={
    "Temperature (?C)": "Temperature (°C)",
    "PM2.5 (?g/m?)": "PM2.5 (µg/m³)",
    "PM10 (?g/m?)": "PM10 (µg/m³)"
})

# ✅ ลบคอลัมน์ที่ไม่จำเป็น
df = df.drop(columns=["Timestamp", "Period", "Unnamed: 12"], errors="ignore")

# ✅ ลบแถวที่ Ventilation Status เป็น NaN
df = df.dropna(subset=["Ventilation Status"])

# Features
X = df[[
    "Temperature (°C)", "Humidity (%)", "CO2 (ppm)", "PM2.5 (µg/m³)", "PM10 (µg/m³)",
    "TVOC (ppb)", "CO (ppm)", "Light Intensity (lux)", "Motion Detected", "Occupancy Count"
]]

# ✅ ตรวจสอบ target ว่าเป็น string ("Closed"/"Open") หรือ numeric (0/1)
if df["Ventilation Status"].dtype == object:
    y = df["Ventilation Status"].map({"Closed": 0, "Open": 1})
else:
    y = df["Ventilation Status"].astype(int)

print("Target unique values:", y.unique())
print("Missing y:", y.isna().sum())

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Candidate models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True),
    "k-NN": KNeighborsClassifier(n_neighbors=5)
}

results = {}

# Train + Evaluate
for name, model in models.items():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = {
        "accuracy": round(acc, 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3)
    }

    print(f"{name}: acc={acc:.3f}, f1={f1:.3f}")

# Save top 3 models
top_models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42)
}

os.makedirs("models", exist_ok=True)

for name, model in top_models.items():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, f"models/{name}.joblib")

# Save metrics.json
with open("models/metrics.json", "w") as f:
    json.dump(results, f, indent=2)

print("✅ Training finished. Models and metrics.json saved.")
