from flask import Flask, render_template, request
import joblib, json, os

app = Flask(__name__)

MODEL_DIR = "models"
MODEL_PATHS = {
    "Logistic Regression": os.path.join(MODEL_DIR, "logistic_regression.joblib"),
    "Random Forest": os.path.join(MODEL_DIR, "random_forest.joblib"),
    "Gradient Boosting": os.path.join(MODEL_DIR, "gradient_boosting.joblib"),
}
MODELS = {name: joblib.load(path) for name, path in MODEL_PATHS.items() if os.path.exists(path)}

METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
METRICS = {}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        METRICS = json.load(f)

FEATURE_ORDER = [
    "Temperature (°C)", "Humidity (%)", "CO2 (ppm)", "PM2.5 (µg/m³)", "PM10 (µg/m³)",
    "TVOC (ppb)", "CO (ppm)", "Light Intensity (lux)", "Motion Detected", "Occupancy Count"
]

def best_model_name(predictions):
    if not predictions:
        return None
    return max(
        predictions.items(),
        key=lambda kv: kv[1].get("accuracy", 0)
    )[0]

@app.route("/", methods=["GET", "POST"])
def index():
    predictions = {}
    best_name = None
    if request.method == "POST":
        try:
            inputs = {
                "Temperature (°C)":    float(request.form.get("Temperature", 0)),
                "Humidity (%)":        float(request.form.get("Humidity", 0)),
                "CO2 (ppm)":           float(request.form.get("CO2", 0)),
                "PM2.5 (µg/m³)":       float(request.form.get("PM25", 0)),
                "PM10 (µg/m³)":        float(request.form.get("PM10", 0)),
                "TVOC (ppb)":          float(request.form.get("TVOC", 0)),
                "CO (ppm)":            float(request.form.get("CO", 0)),
                "Light Intensity (lux)": float(request.form.get("Light", 0)),
                "Motion Detected":     int(request.form.get("Motion", 0)),
                "Occupancy Count":     int(request.form.get("Occupancy", 0)),
            }
            X = [[inputs[col] for col in FEATURE_ORDER]]
            for name, model in MODELS.items():
                y = model.predict(X)[0]
                predictions[name] = {
                    "label": "Open" if y == 1 else "Closed",
                    "accuracy": METRICS.get(name, {}).get("accuracy", None)
                }
            best_name = best_model_name(predictions)
        except Exception as e:
            predictions = {"Error": {"label": str(e), "accuracy": None}}
    return render_template("index.html", predictions=predictions, metrics=METRICS, best_name=best_name)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
