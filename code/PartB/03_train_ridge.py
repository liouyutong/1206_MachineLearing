import argparse
import time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from data_prep import DEFAULT_DATA_PATH, SEED, load_housing_splits


def train_ridge(data_path: str = DEFAULT_DATA_PATH, seed: int = SEED, splits: dict = None):
    if splits is None:
        splits = load_housing_splits(data_path=data_path, seed=seed)

    alphas = np.logspace(-3, 2.5, 25)
    ridge_val_rmse = []

    for a in alphas:
        r_model = Ridge(alpha=a, random_state=seed)
        r_model.fit(splits["X_train_s"], splits["y_train"])
        ridge_val_rmse.append(root_mean_squared_error(splits["y_val"], r_model.predict(splits["X_val_s"])))

    best_alpha = float(alphas[int(np.argmin(ridge_val_rmse))])
    tuned_model = Ridge(alpha=best_alpha, random_state=seed).fit(splits["X_train_s"], splits["y_train"])
    print(f"[Ridge] Best alpha: {best_alpha:.5f} (Val RMSE={min(ridge_val_rmse):.4f})")

    final_model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha, random_state=seed))
    t0 = time.perf_counter()
    final_model.fit(splits["X_tr_final"], splits["y_tr_final"])
    elapsed = time.perf_counter() - t0

    y_pred_test = final_model.predict(splits["X_test"])
    rmse = float(root_mean_squared_error(splits["y_test"], y_pred_test))
    mae = float(mean_absolute_error(splits["y_test"], y_pred_test))
    model_name = f"Ridge (alpha={best_alpha:.3g})"

    print(f"[{model_name}] Test RMSE={rmse:.4f}, Test MAE={mae:.4f}, Time={elapsed:.3f}s")
    return {
        "Model": model_name,
        "best_alpha": best_alpha,
        "coef": tuned_model.coef_,
        "model": final_model,
        "Test RMSE": round(rmse, 4),
        "Test MAE": round(mae, 4),
        "Train Time (s)": round(float(elapsed), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Ridge Regression for Part B.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    train_ridge(data_path=args.data_path)


if __name__ == "__main__":
    main()