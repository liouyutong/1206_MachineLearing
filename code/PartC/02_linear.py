"""Train and evaluate Part C Linear Regression baseline (save as .joblib)."""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler


SEED = 42
TRAIN_RATIO = 0.85
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "student_dataset", "student_dataset", "climate_train.npz")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    np.random.seed(SEED)

    with np.load(DATA_PATH, allow_pickle=True) as data:
        raw_X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)

    train_end = int(len(y) * TRAIN_RATIO)
    val_end = len(y)
    train_raw = raw_X[:train_end]
    val_raw = raw_X[train_end:val_end]
    y_train = y[:train_end]
    y_val = y[train_end:val_end]

    scaler = StandardScaler()
    scaler.fit(train_raw.reshape(-1, train_raw.shape[-1]))
    train_X = scaler.transform(
        train_raw.reshape(-1, train_raw.shape[-1])
    ).reshape(train_raw.shape).astype(np.float32)
    val_X = scaler.transform(
        val_raw.reshape(-1, val_raw.shape[-1])
    ).reshape(val_raw.shape).astype(np.float32)

    flattened_train = train_X.reshape(train_end, -1)
    flattened_val = val_X.reshape(val_end - train_end, -1)

    linear = LinearRegression()
    start_time = time.perf_counter()
    linear.fit(flattened_train, y_train)
    training_seconds = time.perf_counter() - start_time
    val_prediction = linear.predict(flattened_val)

    val_rmse = rmse(y_val, val_prediction)
    val_mae = float(mean_absolute_error(y_val, val_prediction))
    param_count = int(linear.coef_.size + 1)

    result_df = pd.DataFrame([{
        "Model": "Linear Regression",
        "Val RMSE (°C)": val_rmse,
        "Val MAE (°C)": val_mae,
        "Parameters": param_count,
        "Training time (s)": training_seconds,
        "Best epoch": "—",
        "Stopped epoch": "—",
    }])

    print("=== Linear Regression Validation Result ===")
    print(result_df.to_string(index=False))

    output_csv = os.path.join(ROOT, "partC_linear_metrics.csv")
    result_df.to_csv(output_csv, index=False)

    # Fit deployment scaler strictly on train_raw to prevent data leakage
    models_dir = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    deployment_scaler = StandardScaler()
    deployment_scaler.fit(train_raw.reshape(-1, train_raw.shape[-1]))
    deployment_X = deployment_scaler.transform(
        raw_X.reshape(-1, raw_X.shape[-1])
    ).reshape(raw_X.shape).astype(np.float32)

    deployment_linear = LinearRegression()
    deployment_linear.fit(deployment_X.reshape(len(y), -1), y)

    scaler_path = os.path.join(models_dir, "climate_scaler_linear.joblib")
    model_path = os.path.join(models_dir, "climate_model_linear.joblib")
    joblib.dump(deployment_scaler, scaler_path)
    joblib.dump(
        {
            "model_type": "Linear Regression",
            "model": deployment_linear,
            "training_samples": len(y),
            "validation_rmse": val_rmse,
        },
        model_path,
    )
    print(f"Saved model to {model_path}, scaler to {scaler_path}, and metrics to {output_csv}")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_val[:300], label="True temperature")
    ax.plot(val_prediction[:300], label="Linear Regression prediction")
    ax.set_title("Validation: Linear Regression predicted vs. true temperature")
    ax.set_xlabel("Validation sample")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "partC_linear_pred_vs_true.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()