"""
02_DL/dl_pipeline.py
---------------------
Deep Learning model for spill-event prediction, benchmarked against the
ML (RandomForest) baseline.

Implementation note:
  This script implements a Feedforward Neural Network FROM SCRATCH using
  NumPy (forward + backward propagation, Adam optimizer) so that it runs
  in any environment without requiring GPU/heavy frameworks to be installed.
  A PyTorch version (`dl_pipeline_torch.py`) with an identical architecture
  is also provided in this folder for environments where `pip install torch`
  is available - the API and results are equivalent.

Architecture: Input(15) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Sigmoid)

Run:
    python dl_pipeline.py
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sensor_data.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "dl")
os.makedirs(OUT_DIR, exist_ok=True)

np.random.seed(42)


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = ((df["hour"] >= 20) | (df["hour"] <= 5)).astype(int)
    df["dispersion_risk"] = df["concentration_ppm"] / (df["wind_speed_kmh"] + 1)
    df["exposure_risk"] = df["population_density"] * df["concentration_ppm"]
    df["water_proximity_risk"] = 1 / (df["distance_to_water_m"] + 1)

    for c in ["zone", "chemical_type"]:
        df[c + "_enc"] = LabelEncoder().fit_transform(df[c])

    feature_cols = [
        "concentration_ppm", "wind_speed_kmh", "wind_direction_deg",
        "temperature_c", "humidity_pct", "population_density",
        "distance_to_water_m", "hour", "day_of_week", "is_night",
        "dispersion_risk", "exposure_risk", "water_proximity_risk",
        "zone_enc", "chemical_type_enc"
    ]
    return df, feature_cols


class DenseLayer:
    def __init__(self, in_dim, out_dim):
        limit = np.sqrt(6 / (in_dim + out_dim))
        self.W = np.random.uniform(-limit, limit, (in_dim, out_dim))
        self.b = np.zeros(out_dim)
        self.mW, self.vW = np.zeros_like(self.W), np.zeros_like(self.W)
        self.mb, self.vb = np.zeros_like(self.b), np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad_out):
        self.dW = self.x.T @ grad_out / len(self.x)
        self.db = grad_out.mean(axis=0)
        return grad_out @ self.W.T

    def step(self, lr, t):
        self.mW = 0.9 * self.mW + 0.1 * self.dW
        self.vW = 0.999 * self.vW + 0.001 * (self.dW ** 2)
        mW_hat = self.mW / (1 - 0.9 ** t)
        vW_hat = self.vW / (1 - 0.999 ** t)
        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)

        self.mb = 0.9 * self.mb + 0.1 * self.db
        self.vb = 0.999 * self.vb + 0.001 * (self.db ** 2)
        mb_hat = self.mb / (1 - 0.9 ** t)
        vb_hat = self.vb / (1 - 0.999 ** t)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class SpillNetNumpy:
    def __init__(self, input_dim):
        self.l1 = DenseLayer(input_dim, 64)
        self.l2 = DenseLayer(64, 32)
        self.l3 = DenseLayer(32, 16)
        self.l4 = DenseLayer(16, 1)
        self.t = 0

    def forward(self, x):
        self.z1 = self.l1.forward(x); self.a1 = relu(self.z1)
        self.z2 = self.l2.forward(self.a1); self.a2 = relu(self.z2)
        self.z3 = self.l3.forward(self.a2); self.a3 = relu(self.z3)
        self.z4 = self.l4.forward(self.a3)
        return sigmoid(self.z4).ravel()

    def backward_and_step(self, y_true, y_pred, lr):
        self.t += 1
        grad_z4 = (y_pred - y_true).reshape(-1, 1)
        grad_a3 = self.l4.backward(grad_z4)
        grad_z3 = grad_a3 * relu_grad(self.z3)
        grad_a2 = self.l3.backward(grad_z3)
        grad_z2 = grad_a2 * relu_grad(self.z2)
        grad_a1 = self.l2.backward(grad_z2)
        grad_z1 = grad_a1 * relu_grad(self.z1)
        self.l1.backward(grad_z1)
        for layer in [self.l1, self.l2, self.l3, self.l4]:
            layer.step(lr, self.t)

    def predict_proba(self, x):
        return self.forward(x)


def bce_loss(y_true, y_pred, eps=1e-9):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train_nn(X_train, y_train, X_val, y_val, epochs=40, batch_size=64, lr=0.01):
    model = SpillNetNumpy(X_train.shape[1])
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    n = len(X_train)

    for epoch in range(epochs):
        perm = np.random.permutation(n)
        X_shuf, y_shuf = X_train[perm], y_train[perm]
        epoch_loss = 0
        for start in range(0, n, batch_size):
            xb = X_shuf[start:start + batch_size]
            yb = y_shuf[start:start + batch_size]
            y_pred = model.forward(xb)
            loss = bce_loss(yb, y_pred)
            epoch_loss += loss * len(xb)
            model.backward_and_step(yb, y_pred, lr)
        train_loss = epoch_loss / n

        val_pred = model.predict_proba(X_val)
        val_loss = bce_loss(y_val, val_pred)
        val_acc = ((val_pred > 0.5).astype(int) == y_val).mean()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch+1:02d}/{epochs} - train_loss: {train_loss:.4f} "
              f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}")

    return model, history


def evaluate(model, X_test, y_test):
    proba = model.predict_proba(X_test)
    preds = (proba > 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def main():
    df, feature_cols = load_data()
    X = df[feature_cols].values
    y = df["spill_event"].values.astype(float)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    print("Training Deep Learning model (NumPy Feedforward Neural Network)...")
    model, history = train_nn(X_train_s, y_train, X_val_s, y_val, epochs=40)

    dl_results = evaluate(model, X_test_s, y_test)
    print("\nDL Test Results:", json.dumps(dl_results, indent=2))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.legend(); plt.title("Loss Curve"); plt.xlabel("Epoch")
    plt.subplot(1, 2, 2)
    plt.plot(history["val_acc"], label="val_acc", color="green")
    plt.legend(); plt.title("Validation Accuracy"); plt.xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_curves.png"))
    plt.close()

    ml_summary_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "ml", "ml_results_summary.json")
    comparison = {"DeepLearning_FNN": dl_results}
    if os.path.exists(ml_summary_path):
        with open(ml_summary_path) as f:
            ml_summary = json.load(f)
        comparison.update(ml_summary["binary_classification_results"])

    with open(os.path.join(OUT_DIR, "dl_vs_ml_comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    models = list(comparison.keys())
    x = np.arange(len(metrics))
    width = 0.25
    plt.figure(figsize=(10, 5))
    for i, m in enumerate(models):
        vals = [comparison[m][metric] for metric in metrics]
        plt.bar(x + i * width, vals, width, label=m)
    plt.xticks(x + width, metrics)
    plt.legend()
    plt.title("Model Comparison: DL vs ML Baselines (Spill Detection)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model_comparison.png"))
    plt.close()

    np.savez(os.path.join(OUT_DIR, "spillnet_numpy_weights.npz"),
              W1=model.l1.W, b1=model.l1.b, W2=model.l2.W, b2=model.l2.b,
              W3=model.l3.W, b3=model.l3.b, W4=model.l4.W, b4=model.l4.b)
    print(f"\nAll DL artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
