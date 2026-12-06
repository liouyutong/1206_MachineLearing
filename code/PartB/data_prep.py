import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
DEFAULT_DATA_PATH = os.path.join("student_dataset", "student_dataset", "housing_train.npz")


def load_housing_splits(data_path: str = DEFAULT_DATA_PATH, seed: int = SEED, verbose: bool = False):
    data = np.load(data_path, allow_pickle=True)
    X = data["X"]
    y = np.asarray(data["y"]).ravel()
    feature_names = (
        [str(f) for f in data["feature_names"]]
        if "feature_names" in data
        else [f"feature_{i}" for i in range(X.shape[1])]
    )

    if verbose:
        print("Keys in housing_train.npz:", data.files)
        print(f"X shape: {X.shape}, dtype: {X.dtype}")
        print(f"y shape: {y.shape}, dtype: {y.dtype}, min={y.min():.4f}, max={y.max():.4f}")
        print("Feature names:", feature_names)

    # 70% train / 15% validation / 15% held-out test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=seed
    )
    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_ratio, random_state=seed
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    X_tr_final = np.vstack([X_train, X_val])
    y_tr_final = np.concatenate([y_train, y_val])

    if verbose:
        print(f"Split counts -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_train_s": X_train_s,
        "X_val_s": X_val_s,
        "X_tr_final": X_tr_final,
        "y_tr_final": y_tr_final,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
    }