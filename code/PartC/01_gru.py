"""Train and evaluate Part C GRU model (save as .joblib)."""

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


class ResidualGRUModel(nn.Module):
    def __init__(self, input_size=18, hidden_size=64, num_layers=1,
                 dropout=0.15, temp_feature_idx=None, temp_mean=0.0, temp_std=1.0):
        super().__init__()
        self.temp_feature_idx = temp_feature_idx
        self.register_buffer("temp_mean", torch.tensor(float(temp_mean), dtype=torch.float32))
        self.register_buffer("temp_std", torch.tensor(float(temp_std), dtype=torch.float32))

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        mean_hidden = out.mean(dim=1)
        feat = self.dropout(self.norm(torch.cat([last_hidden, mean_hidden], dim=1)))
        delta = self.fc(feat)
        if self.temp_feature_idx is not None:
            last_temp = (
                x[:, -1, self.temp_feature_idx:self.temp_feature_idx + 1] * self.temp_std
                + self.temp_mean
            )
            return last_temp + delta
        return delta


MODEL_NAME = "GRU"
SEEDS = [42, 44, 202, 777]
TRAIN_RATIO = 0.85
MAX_EPOCHS = 80
PATIENCE = 10
WARMUP_EPOCHS = 8
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
HUBER_DELTA = 3.0
GRAD_CLIP_NORM = 1.0
RNN_CONFIG = {
    "hidden_size": 64,
    "num_layers": 1,
    "dropout": 0.15,
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "student_dataset", "student_dataset", "climate_train.npz")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def find_feature_idx(feature_names, candidates):
    for idx, name in enumerate(feature_names):
        lower = str(name).lower().strip()
        if lower in candidates or any(c in lower for c in candidates):
            return idx
    return None


def build_engineered_raw_X(raw_X, feature_names):
    """Add dew-point spread, 24h rolling temp anomaly, and 24h diurnal sin/cos."""
    n_samples, seq_len, _ = raw_X.shape
    t_idx = find_feature_idx(feature_names, ["t (degc)", "temperature", "temp"])
    if t_idx is None:
        t_idx = 1
    tdew_idx = find_feature_idx(feature_names, ["tdew (degc)", "tdew", "dew"])

    temp = raw_X[:, :, t_idx]
    if tdew_idx is not None:
        dew_spread = (temp - raw_X[:, :, tdew_idx])[..., None]
    else:
        dew_spread = np.zeros((n_samples, seq_len, 1), dtype=np.float32)

    roll24 = np.zeros_like(temp, dtype=np.float32)
    win = min(24, seq_len)
    for t in range(seq_len):
        start = max(0, t - win + 1)
        roll24[:, t] = temp[:, start:t + 1].mean(axis=1)
    temp_anom24 = (temp - roll24)[..., None]

    steps = np.arange(seq_len, dtype=np.float32)
    angle = 2.0 * np.pi * steps / 24.0
    sin24 = np.broadcast_to(np.sin(angle)[None, :, None], (n_samples, seq_len, 1))
    cos24 = np.broadcast_to(np.cos(angle)[None, :, None], (n_samples, seq_len, 1))

    return np.concatenate([raw_X, dew_spread, temp_anom24, sin24, cos24], axis=-1).astype(np.float32)


def predict_rnn(model, features):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(features), 256):
            batch = torch.from_numpy(features[start:start + 256]).to(DEVICE)
            predictions.append(model(batch).cpu().numpy().reshape(-1))
    return np.concatenate(predictions)


def fit_single_seed(train_X, train_y, val_X, val_y, input_size, temp_idx, temp_mean, temp_std, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ResidualGRUModel(
        input_size=input_size,
        temp_feature_idx=temp_idx,
        temp_mean=temp_mean,
        temp_std=temp_std,
        **RNN_CONFIG,
    ).to(DEVICE)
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
    huber_crit = nn.HuberLoss(delta=HUBER_DELTA)
    mse_crit = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stopped_epoch = MAX_EPOCHS
    stale_epochs = 0
    train_curve = []
    val_curve = []

    start_time = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        crit = huber_crit if epoch <= WARMUP_EPOCHS else mse_crit
        model.train()
        train_squared_error = 0.0
        train_count = 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = crit(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()
            with torch.no_grad():
                sq_err = torch.nn.functional.mse_loss(pred, yb, reduction="sum").item()
            train_squared_error += sq_err
            train_count += len(xb)

        train_curve.append(float(np.sqrt(train_squared_error / train_count)))
        val_prediction = predict_rnn(model, val_X)
        val_loss = mean_squared_error(val_y, val_prediction)
        val_curve.append(float(np.sqrt(val_loss)))
        scheduler.step(val_loss)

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

    elapsed = time.perf_counter() - start_time
    if best_state is None:
        raise RuntimeError(f"{MODEL_NAME} seed {seed} did not produce a checkpoint")
    model.load_state_dict(best_state)
    val_prediction = predict_rnn(model, val_X)
    return {
        "seed": seed,
        "model": model,
        "val_rmse": rmse(val_y, val_prediction),
        "val_mae": float(mean_absolute_error(val_y, val_prediction)),
        "elapsed": elapsed,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "val_prediction": val_prediction,
    }


def fit_final_rnn(features, targets, input_size, temp_idx, temp_mean, temp_std, epochs, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ResidualGRUModel(
        input_size=input_size,
        temp_feature_idx=temp_idx,
        temp_mean=temp_mean,
        temp_std=temp_std,
        **RNN_CONFIG,
    ).to(DEVICE)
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
    huber_crit = nn.HuberLoss(delta=HUBER_DELTA)
    mse_crit = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    for epoch in range(1, epochs + 1):
        crit = huber_crit if epoch <= WARMUP_EPOCHS else mse_crit
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()
    return model


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    with np.load(DATA_PATH, allow_pickle=True) as data:
        orig_X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)
        feature_names = list(data["feature_names"]) if "feature_names" in data else []

    temp_idx = find_feature_idx(feature_names, ["t (degc)", "temperature", "temp"])
    if temp_idx is None:
        temp_idx = 1

    eng_X = build_engineered_raw_X(orig_X, feature_names)
    input_size = eng_X.shape[-1]

    train_end = int(len(y) * TRAIN_RATIO)
    val_end = len(y)
    train_raw = eng_X[:train_end]
    val_raw = eng_X[train_end:val_end]
    y_train = y[:train_end]
    y_val = y[train_end:val_end]

    scaler = StandardScaler()
    scaler.fit(train_raw.reshape(-1, input_size))
    train_X = scaler.transform(
        train_raw.reshape(-1, input_size)
    ).reshape(train_raw.shape).astype(np.float32)
    val_X = scaler.transform(
        val_raw.reshape(-1, input_size)
    ).reshape(val_raw.shape).astype(np.float32)

    temp_mean = float(scaler.mean_[temp_idx])
    temp_std = float(scaler.scale_[temp_idx])

    seed_runs = [
        fit_single_seed(train_X, y_train, val_X, y_val, input_size, temp_idx, temp_mean, temp_std, s)
        for s in SEEDS
    ]

    inv_mse = np.array([1.0 / max(r["val_rmse"] ** 2, 1e-8) for r in seed_runs], dtype=np.float64)
    weights = inv_mse / np.sum(inv_mse)

    preds = np.stack([r["val_prediction"] for r in seed_runs], axis=0)
    ensemble_val_pred = np.sum(preds * weights[:, None], axis=0)
    ens_rmse = rmse(y_val, ensemble_val_pred)
    ens_mae = float(mean_absolute_error(y_val, ensemble_val_pred))
    avg_best_epoch = int(round(np.sum(np.array([r["best_epoch"] for r in seed_runs]) * weights)))
    avg_stopped_epoch = int(round(np.mean([r["stopped_epoch"] for r in seed_runs])))
    total_time = sum(r["elapsed"] for r in seed_runs)
    parameter_count = sum(p.numel() for p in seed_runs[0]["model"].parameters())

    result = {
        "Model": MODEL_NAME,
        "Val RMSE (°C)": ens_rmse,
        "Val MAE (°C)": ens_mae,
        "Parameters": parameter_count,
        "Training time (s)": total_time,
        "Best epoch": avg_best_epoch,
        "Stopped epoch": avg_stopped_epoch,
    }
    result_df = pd.DataFrame([result])
    print(result_df.to_string(index=False))

    output_csv = os.path.join(ROOT, "partC_gru_metrics.csv")
    result_df.to_csv(output_csv, index=False)

    models_dir = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    # Fit deployment scaler strictly on train_raw to prevent data leakage
    deployment_scaler = StandardScaler()
    deployment_scaler.fit(train_raw.reshape(-1, input_size))
    deployment_X = deployment_scaler.transform(
        eng_X.reshape(-1, input_size)
    ).reshape(eng_X.shape).astype(np.float32)

    dep_temp_mean = float(deployment_scaler.mean_[temp_idx])
    dep_temp_std = float(deployment_scaler.scale_[temp_idx])

    final_state_dicts = []
    for idx, s in enumerate(SEEDS):
        ep = max(1, int(seed_runs[idx]["best_epoch"]))
        m = fit_final_rnn(
            deployment_X, y, input_size, temp_idx, dep_temp_mean, dep_temp_std, ep, s + 100
        )
        final_state_dicts.append({k: v.detach().cpu() for k, v in m.state_dict().items()})

    best_seed_idx = int(np.argmax(weights))
    scaler_path = os.path.join(models_dir, "climate_scaler_gru.joblib")
    model_path = os.path.join(models_dir, "climate_model_gru.joblib")
    joblib.dump(deployment_scaler, scaler_path)
    joblib.dump(
        {
            "model_type": MODEL_NAME,
            "rnn_type": MODEL_NAME,
            "arch": "ResidualGRUModel",
            "pooling": "last_and_mean",
            "loss": f"Huber({HUBER_DELTA})_warmup_{WARMUP_EPOCHS}ep->MSE",
            "use_engineered_features": True,
            "feature_engineering_version": "v1_18feat",
            "feature_names": feature_names,
            "seeds": SEEDS,
            "ensemble_weights": [float(w) for w in weights],
            "input_size": input_size,
            "temp_feature_idx": temp_idx,
            "temp_mean": dep_temp_mean,
            "temp_std": dep_temp_std,
            **RNN_CONFIG,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "state_dict": final_state_dicts[best_seed_idx],
            "ensemble_state_dicts": final_state_dicts,
            "training_samples": len(y),
            "selected_epoch": avg_best_epoch,
            "validation_rmse": ens_rmse,
        },
        model_path,
    )
    print(f"Saved model to {model_path}, scaler to {scaler_path}, and metrics to {output_csv}")

    ref_run = seed_runs[int(np.argmax(weights))]
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(ref_run["train_curve"]) + 1)
    ax.plot(epochs, ref_run["train_curve"], label="Train RMSE")
    ax.plot(epochs, ref_run["val_curve"], label="Validation RMSE")
    ax.axvline(ref_run["best_epoch"], color="green", linestyle="--", label=f"Best epoch={ref_run['best_epoch']}")
    ax.set_title(MODEL_NAME)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (°C)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "partC_gru_training_curve.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()