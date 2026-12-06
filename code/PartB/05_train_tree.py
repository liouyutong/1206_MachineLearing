import argparse
import time
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from data_prep import DEFAULT_DATA_PATH, SEED, load_housing_splits


def train_tree(data_path: str = DEFAULT_DATA_PATH, seed: int = SEED, splits: dict = None):
    if splits is None:
        splits = load_housing_splits(data_path=data_path, seed=seed)

    model = DecisionTreeRegressor(max_depth=12, min_samples_leaf=15, random_state=seed)

    t0 = time.perf_counter()
    model.fit(splits["X_tr_final"], splits["y_tr_final"])
    elapsed = time.perf_counter() - t0

    y_pred_test = model.predict(splits["X_test"])
    rmse = float(root_mean_squared_error(splits["y_test"], y_pred_test))
    mae = float(mean_absolute_error(splits["y_test"], y_pred_test))
    model_name = "Regression Tree"

    print(f"[{model_name}] Test RMSE={rmse:.4f}, Test MAE={mae:.4f}, Time={elapsed:.3f}s")
    return {
        "Model": model_name,
        "model": model,
        "Test RMSE": round(rmse, 4),
        "Test MAE": round(mae, 4),
        "Train Time (s)": round(float(elapsed), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Decision Tree Regressor for Part B.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    train_tree(data_path=args.data_path)


if __name__ == "__main__":
    main()