"""Train and evaluate Part C LSTM model (save as .joblib)."""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

try:
    from predict import RNNModel
except ImportError:
    class RNNModel(nn.Module):
        def __init__(self, rnn_type="LSTM", input_size=14, hidden_size=64,
                     num_layers=2, dropout=0.2, bidirectional=False):
            super().__init__()
            self.rnn_type = rnn_type
            self.bidirectional = bidirectional
            rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[rnn_type]
            self.rnn = rnn_cls(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
            output_size = hidden_size * (2 if bidirectional else 1)
            self.fc = nn.Linear(output_size, 1)

        def forward(self, x):
            out, state = self.rnn(x)
            if self.bidirectional:
                hidden = state[0] if self.rnn_type == "LSTM" else state
                final_state = torch.cat((hidden[-2], hidden[-1]), dim=1)
            else:
                final_state = out[:, -1, :]
            return self.fc(final_state)


MODEL_NAME = "LSTM"
SEED = 43
TRAIN_RATIO = 0.85
MAX_EPOCHS = 50
PATIENCE = 5
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
RNN_CONFIG = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2, "bidirectional": False}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "student_dataset", "student_dataset", "climate_train.npz")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def predict_rnn(model, features):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(features), 256):
            batch = torch.from_numpy(features[start:start + 256]).to(DEVICE)
            predictions.append(model(batch).cpu().numpy().reshape(-1))
    return np.concatenate(predictions)


def fit_rnn(train_X, train_y, val_X, val_y, seed):
    torch.manual_seed(seed)
    model = RNNModel(rnn_type=MODEL_NAME, input_size=14, **RNN_CONFIG).to(DEVICE)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_X),
            torch.from_numpy(train_y.reshape(-1, 1)),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stopped_epoch = MAX_EPOCHS
    stale_epochs = 0
    train_curve = []
    val_curve = []

    start_time = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_squared_error = 0.0
        train_count = 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_squared_error += loss.item() * len(xb)
            train_count += len(xb)

        train_curve.append(float(np.sqrt(train_squared_error / train_count)))
        val_prediction = predict_rnn(model, val_X)
        val_loss = mean_squared_error(val_y, val_prediction)
        val_curve.append(float(np.sqrt(val_loss)))
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                stopped_epoch = epoch
                break

    training_seconds = time.perf_counter() - start_time
    if best_state is None:
        raise RuntimeError(f"{MODEL_NAME} did not produce an early-stopping checkpoint")
    model.load_state_dict(best_state)
    val_prediction = predict_rnn(model, val_X)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return {
        "Model": MODEL_NAME,
        "Val RMSE (°C)": rmse(val_y, val_prediction),
        "Val MAE (°C)": float(mean_absolute_error(val_y, val_prediction)),
        "Parameters": parameter_count,
        "Training time (s)": training_seconds,
        "Best epoch": best_epoch,
        "Stopped epoch": stopped_epoch,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "val_prediction": val_prediction,
    }


def fit_final_rnn(features, targets, epochs, seed):
    torch.manual_seed(seed)
    model = RNNModel(rnn_type=MODEL_NAME, input_size=14, **RNN_CONFIG).to(DEVICE)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(features),
            torch.from_numpy(targets.reshape(-1, 1)),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 1))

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

    result = fit_rnn(train_X, y_train, val_X, y_val, SEED)
    train_curve = result.pop("train_curve")
    val_curve = result.pop("val_curve")
    val_prediction = result.pop("val_prediction")

    result_df = pd.DataFrame([result])
    print(f"=== {MODEL_NAME} Validation Result ===")
    print(result_df.to_string(index=False))

    output_csv = os.path.join(ROOT, "partC_lstm_metrics.csv")
    result_df.to_csv(output_csv, index=False)

    # Fit deployment scaler strictly on train_raw to prevent data leakage
    models_dir = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    deployment_scaler = StandardScaler()
    deployment_scaler.fit(train_raw.reshape(-1, train_raw.shape[-1]))
    deployment_X = deployment_scaler.transform(
        raw_X.reshape(-1, raw_X.shape[-1])
    ).reshape(raw_X.shape).astype(np.float32)

    final_epoch = int(result["Best epoch"])
    final_model = fit_final_rnn(deployment_X, y, final_epoch, SEED + 100)

    scaler_path = os.path.join(models_dir, "climate_scaler_lstm.joblib")
    model_path = os.path.join(models_dir, "climate_model_lstm.joblib")
    joblib.dump(deployment_scaler, scaler_path)
    joblib.dump(
        {
            "model_type": MODEL_NAME,
            "rnn_type": MODEL_NAME,
            "input_size": 14,
            **RNN_CONFIG,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.0,
            "batch_size": BATCH_SIZE,
            "state_dict": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
            "training_samples": len(y),
            "selected_epoch": final_epoch,
            "validation_rmse": float(result["Val RMSE (°C)"]),
        },
        model_path,
    )
    print(f"Saved model to {model_path}, scaler to {scaler_path}, and metrics to {output_csv}")

    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(train_curve) + 1)
    ax.plot(epochs, train_curve, label="Train RMSE")
    ax.plot(epochs, val_curve, label="Validation RMSE")
    ax.axvline(final_epoch, color="green", linestyle="--", label=f"Best epoch={final_epoch}")
    ax.set_title(MODEL_NAME)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (°C)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "partC_lstm_training_curve.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()