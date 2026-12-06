import argparse
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from data_prep import DEFAULT_DATA_PATH, SEED, load_housing_splits


def train_polynomial(
    data_path: str = DEFAULT_DATA_PATH,
    figures_dir: str = "figures_part_b",
    save_plot: bool = True,
    seed: int = SEED,
    splits: dict = None,
):
    if splits is None:
        splits = load_housing_splits(data_path=data_path, seed=seed)

    degrees = list(range(1, 7))
    poly_train_rmse = []
    poly_val_rmse = []

    for d in degrees:
        poly_model = make_pipeline(
            PolynomialFeatures(degree=d, include_bias=False),
            StandardScaler(),
            LinearRegression(),
        )
        poly_model.fit(splits["X_train"], splits["y_train"])
        poly_train_rmse.append(root_mean_squared_error(splits["y_train"], poly_model.predict(splits["X_train"])))
        poly_val_rmse.append(root_mean_squared_error(splits["y_val"], poly_model.predict(splits["X_val"])))

    best_degree = degrees[int(np.argmin(poly_val_rmse))]
    print(f"\n[Polynomial] Best degree (by Val RMSE): {best_degree}")
    for d, tr_r, va_r in zip(degrees, poly_train_rmse, poly_val_rmse):
        print(f"  degree={d}: Train RMSE={tr_r:.4f}, Val RMSE={va_r:.4f}")

    if save_plot:
        os.makedirs(figures_dir, exist_ok=True)
        plt.figure(figsize=(7.5, 4.5))
        plt.plot(degrees, poly_train_rmse, marker="o", label="Train RMSE")
        plt.plot(degrees, poly_val_rmse, marker="s", label="Validation RMSE")
        plt.axvline(best_degree, color="gray", linestyle="--", linewidth=1, label=f"Best Degree ({best_degree})")
        plt.title("California Housing: Polynomial Degree vs. RMSE")
        plt.xlabel("Polynomial Degree")
        plt.ylabel("RMSE (in $100,000 USD)")
        plt.xticks(degrees)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "part_b_poly_degree.png"), dpi=150)
        plt.close()

    final_model = make_pipeline(
        PolynomialFeatures(degree=best_degree, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    t0 = time.perf_counter()
    final_model.fit(splits["X_tr_final"], splits["y_tr_final"])
    elapsed = time.perf_counter() - t0

    y_pred_test = final_model.predict(splits["X_test"])
    rmse = float(root_mean_squared_error(splits["y_test"], y_pred_test))
    mae = float(mean_absolute_error(splits["y_test"], y_pred_test))
    model_name = f"Polynomial Regression (deg={best_degree})"

    print(f"[{model_name}] Test RMSE={rmse:.4f}, Test MAE={mae:.4f}, Time={elapsed:.3f}s")
    return {
        "Model": model_name,
        "best_degree": best_degree,
        "model": final_model,
        "Test RMSE": round(rmse, 4),
        "Test MAE": round(mae, 4),
        "Train Time (s)": round(float(elapsed), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Polynomial Regression for Part B.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--figures-dir", default="figures_part_b")
    args = parser.parse_args()
    train_polynomial(data_path=args.data_path, figures_dir=args.figures_dir)


if __name__ == "__main__":
    main()