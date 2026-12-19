import os
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
P = np.load(os.path.join(BASE_DIR, "weights.npz"), allow_pickle=True)
MEAN, SCALE = P["scaler_mean"], P["scaler_scale"]
ACTS = [str(a) for a in P["acts"]]

FEATURES = ["Age", "Gender", "Tenure", "MonthlyCharges", "Contract",
            "PaymentMethod", "TotalCharges"]
LIMITS = {"Age": (18, 100), "Tenure": (0, 120),
          "MonthlyCharges": (0, 1000), "TotalCharges": (0, 100000)}
CHOICES = {"Gender": [0, 1], "Contract": [0, 1, 2], "PaymentMethod": [0, 1, 2, 3]}


def activate(x, name):
    if name == "relu":
        return np.maximum(0, x)
    if name == "sigmoid":
        return 1 / (1 + np.exp(-x))
    if name == "tanh":
        return np.tanh(x)
    return x


def predict(values):
    x = (np.array(values, dtype=float) - MEAN) / SCALE
    for i, name in enumerate(ACTS):
        x = activate(x @ P[f"W{i}"] + P[f"b{i}"], name)
    return float(x.ravel()[0])


def validate(form):
    values = []
    for f in FEATURES:
        raw = (form.get(f) or "").strip()
        if raw == "":
            return None, f"Please fill in {f}."
        try:
            v = float(raw)
        except ValueError:
            return None, f"{f} must be a number."
        if f in LIMITS and not (LIMITS[f][0] <= v <= LIMITS[f][1]):
            return None, f"{f} must be between {LIMITS[f][0]} and {LIMITS[f][1]}."
        if f in CHOICES and v not in CHOICES[f]:
            return None, f"Invalid choice for {f}."
        values.append(v)
    return values, None


@app.route("/")
def home():
    return render_template("index.html", error=None, form={})


@app.route("/predict", methods=["POST"])
def predict_route():
    values, error = validate(request.form)
    if error:
        return render_template("index.html", error=error, form=request.form)
    prob = predict(values)
    return render_template("result.html", churn=prob >= 0.5, prob=round(prob * 100, 2))


if __name__ == "__main__":
    app.run()
