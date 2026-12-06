"""
助教評分專用預測程式 (predict.py)
執行方式:
    python predict.py --data-dir <folder> --out-dir <output folder>

讀取 <data-dir> 的 cifar_hidden_X.npz、housing_hidden_X.npz、climate_hidden_X.npz，
載入 models/ 中已訓練的模型與前處理器 (不重新訓練)，輸出四個 CSV (標題列 id,pred):
    pred_cifar_classical.csv, pred_cifar_cnn.csv, pred_housing.csv, pred_climate.csv

models/ 需包含:
    cifar_best_classical.joblib, cifar_cnn.joblib (或 cifar_cnn.pth),
    housing_best_model.joblib, climate_model_gru.joblib, climate_scaler_gru.joblib
"""
import argparse
import os
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# 共用工具
# ============================================================
def load_npz(path):
    """讀取 id 與 X，並檢查筆數與 id 是否重複"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到輸入檔案: {path}")
    with np.load(path, allow_pickle=True) as data:
        if "id" not in data or "X" not in data:
            raise KeyError(f"{path} 必須包含 'id' 與 'X' 欄位，目前 keys: {data.files}")
        ids = np.asarray(data["id"]).ravel()
        X = np.asarray(data["X"])
        feature_names = list(data["feature_names"]) if "feature_names" in data else None
    if len(ids) != len(X):
        raise ValueError(f"id 數量 ({len(ids)}) 與 X 筆數 ({len(X)}) 不一致")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{path} 中包含重複的 id")
    return ids, X, feature_names


def save_predictions(ids, preds, out_path, as_int=False):
    preds = np.asarray(preds).reshape(-1)
    if len(preds) != len(ids):
        raise ValueError(f"預測筆數 ({len(preds)}) 與 id 數量 ({len(ids)}) 不一致")
    if as_int:
        preds = preds.astype(int)
    else:
        preds = preds.astype(np.float64)
        if not np.isfinite(preds).all():
            raise ValueError(f"預測結果包含 NaN 或 Inf: {out_path}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pd.DataFrame({"id": ids, "pred": preds}).to_csv(out_path, index=False)
    print(f"[+] 已產生: {out_path} (共 {len(preds)} 筆)")


# ============================================================
# Part A: CIFAR-10
# ============================================================
def conv_block(in_ch, out_ch, dropout):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Dropout(dropout),
    )


class SimpleCNN(nn.Module):
    """必須與 cnn_improved.py 訓練時的架構一致"""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))
        self.features = nn.Sequential(
            conv_block(3, width, 0.1),
            conv_block(width, width * 2, 0.2),
            conv_block(width * 2, width * 4, 0.3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 4 * 4 * 4, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.classifier(self.features(x))


def load_cnn(weights_path):
    if weights_path.endswith(".joblib"):
        state = joblib.load(weights_path)
    else:
        state = torch.load(weights_path, map_location="cpu")
    width = state["features.0.0.weight"].shape[0]  # 自動判斷通道數
    model = SimpleCNN(width)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_cifar_classical(data_dir, out_dir, models_dir):
    print("[*] 執行 CIFAR-10 傳統模型預測...")
    ids, X_raw, _ = load_npz(os.path.join(data_dir, "cifar_hidden_X.npz"))
    X_flat = X_raw.reshape(len(X_raw), -1).astype(np.float32) / 255.0
    model = joblib.load(os.path.join(models_dir, "cifar_best_classical.joblib"))  # PCA + SVM Pipeline
    save_predictions(ids, model.predict(X_flat), os.path.join(out_dir, "pred_cifar_classical.csv"), as_int=True)


def predict_cifar_cnn(data_dir, out_dir, models_dir):
    print("[*] 執行 CIFAR-10 CNN 模型預測...")
    ids, X_raw, _ = load_npz(os.path.join(data_dir, "cifar_hidden_X.npz"))
    X_tensor = torch.tensor(X_raw.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0

    cnn_path = os.path.join(models_dir, "cifar_cnn.joblib")
    if not os.path.exists(cnn_path):
        cnn_path = os.path.join(models_dir, "cifar_cnn.pth")
    cnn = load_cnn(cnn_path)

    preds = []
    with torch.no_grad():
        for i in range(0, len(X_tensor), 256):
            preds.append(cnn(X_tensor[i:i + 256]).argmax(1).numpy())
    save_predictions(ids, np.concatenate(preds), os.path.join(out_dir, "pred_cifar_cnn.csv"), as_int=True)


# ============================================================
# Part B: 房價
# ============================================================
def predict_housing(data_dir, out_dir, models_dir):
    print("[*] 執行 Part B 房價預測...")
    ids, X, _ = load_npz(os.path.join(data_dir, "housing_hidden_X.npz"))
    model = joblib.load(os.path.join(models_dir, "housing_best_model.joblib"))
    save_predictions(ids, model.predict(X), os.path.join(out_dir, "pred_housing.csv"))


# ============================================================
# Part C: 氣溫 (GRU)
# ============================================================
def _find_feature_idx(feature_names, candidates, fallback=None):
    for idx, name in enumerate(feature_names or []):
        lower = str(name).lower().strip()
        if lower in candidates or any(c in lower for c in candidates):
            return idx
    return fallback


def _build_climate_features(raw_X, bundle, npz_feature_names=None):
    raw_X = raw_X.astype(np.float32)
    if not bundle.get("use_engineered_features", False):
        if not bundle.get("use_diff_features", False):
            return raw_X
        diff_1h = np.zeros_like(raw_X, dtype=np.float32)
        diff_1h[:, 1:, :] = raw_X[:, 1:, :] - raw_X[:, :-1, :]
        diff_24h = np.zeros_like(raw_X, dtype=np.float32)
        diff_24h[:, 24:, :] = raw_X[:, 24:, :] - raw_X[:, :-24, :]
        return np.concatenate([raw_X, diff_1h, diff_24h], axis=-1).astype(np.float32)

    feature_names = (
        list(npz_feature_names)
        if npz_feature_names is not None and len(npz_feature_names) > 0
        else list(bundle.get("feature_names") or [])
    )
    n_samples, seq_len, _ = raw_X.shape
    t_idx = _find_feature_idx(feature_names, ["t (degc)", "temperature", "temp"], fallback=1)
    tdew_idx = _find_feature_idx(feature_names, ["tdew (degc)", "tdew", "dew"], fallback=None)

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


def _predict_with_state_dict(state_dict, X_scaled, bundle, batch_size=256):
    model = ResidualGRUModel(
        input_size=bundle["input_size"],
        hidden_size=bundle["hidden_size"],
        num_layers=bundle["num_layers"],
        dropout=bundle.get("dropout", 0.15),
        temp_feature_idx=bundle.get("temp_feature_idx"),
        temp_mean=bundle.get("temp_mean", 0.0),
        temp_std=bundle.get("temp_std", 1.0),
    )
    model.load_state_dict(state_dict)
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X_scaled), batch_size):
            xb = torch.from_numpy(X_scaled[start:start + batch_size]).float()
            preds.append(model(xb).cpu().numpy().reshape(-1))
    return np.concatenate(preds)


def predict_climate(data_dir, out_dir, models_dir):
    print("[*] 執行 Part C 氣溫預測...")
    ids, X, npz_feature_names = load_npz(os.path.join(data_dir, "climate_hidden_X.npz"))
    X = X.astype(np.float32)

    scaler = joblib.load(os.path.join(models_dir, "climate_scaler_gru.joblib"))
    bundle = joblib.load(os.path.join(models_dir, "climate_model_gru.joblib"))
    N = len(X)
    model_type = bundle.get("model_type") or bundle.get("rnn_type")

    if bundle.get("arch") == "ResidualGRUModel" or bundle.get("use_engineered_features", False):
        feat_X = _build_climate_features(X, bundle, npz_feature_names=npz_feature_names)
        X_scaled = scaler.transform(
            feat_X.reshape(-1, feat_X.shape[-1])
        ).reshape(feat_X.shape).astype(np.float32)

        state_dicts = bundle.get("ensemble_state_dicts")
        if state_dicts:
            weights = bundle.get("ensemble_weights")
            if weights is None or len(weights) != len(state_dicts):
                weights = np.ones(len(state_dicts), dtype=np.float64) / len(state_dicts)
            else:
                weights = np.asarray(weights, dtype=np.float64)
                weights = weights / np.sum(weights)
            member_preds = np.stack(
                [_predict_with_state_dict(sd, X_scaled, bundle) for sd in state_dicts], axis=0)
            preds = np.sum(member_preds * weights[:, None], axis=0)
        else:
            preds = _predict_with_state_dict(bundle["state_dict"], X_scaled, bundle)
    elif model_type == "Linear Regression":
        feat_X = _build_climate_features(X, bundle, npz_feature_names=npz_feature_names)
        X_scaled = scaler.transform(
            feat_X.reshape(-1, feat_X.shape[-1])
        ).reshape(feat_X.shape).astype(np.float32)
        preds = bundle["model"].predict(X_scaled.reshape(N, -1))
        if bundle.get("use_residual", False):
            preds = X[:, -1, bundle.get("temp_col_idx", 0)].astype(np.float32) + preds
    else:
        raise ValueError(f"Unsupported Part C model_type: {model_type}")

    save_predictions(ids, preds, os.path.join(out_dir, "pred_climate.csv"))


# ============================================================
# 主程式
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="TA Evaluation Predict Script")
    parser.add_argument("--data-dir", required=True, help="輸入隱藏測試集資料夾路徑")
    parser.add_argument("--out-dir", required=True, help="輸出預測 CSV 資料夾路徑")
    parser.add_argument(
        "--models-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="已訓練模型與前處理器資料夾 (預設為 predict.py 旁的 models/)",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tasks = [
        ("CIFAR 傳統模型", predict_cifar_classical),
        ("CIFAR CNN", predict_cifar_cnn),
        ("房價", predict_housing),
        ("氣溫", predict_climate),
    ]
    failed = []
    # 任一項失敗不影響其他三項，最後再回報
    for name, fn in tasks:
        try:
            fn(args.data_dir, args.out_dir, args.models_dir)
        except Exception:
            failed.append(name)
            print(f"[!] {name} 預測失敗:")
            traceback.print_exc()

    if failed:
        print(f"\n[X] 以下項目失敗: {', '.join(failed)}")
        sys.exit(1)
    print("\n[V] 四個預測檔案皆已產生！")


if __name__ == "__main__":
    main()