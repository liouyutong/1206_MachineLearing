import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_prep import DEFAULT_DATA_PATH, SEED, load_housing_splits
from train_linear import train_linear
from train_polynomial import train_polynomial
from train_ridge import train_ridge
from train_lasso import train_lasso
from train_tree import train_tree
from train_rf import train_rf


def main():
    parser = argparse.ArgumentParser(description="Part B: Evaluate all models & run residual analysis")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--figures-dir", default="figures_part_b")
    parser.add_argument("--show-plots", action="store_true")
    args = parser.parse_args()

    if args.show_plots:
        plt.switch_backend("TkAgg")

    np.random.seed(SEED)
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    splits = load_housing_splits(data_path=args.data_path, seed=SEED, verbose=True)
    feature_names = splits["feature_names"]
    X_test = splits["X_test"]
    y_test = splits["y_test"]

    res_linear = train_linear(data_path=args.data_path, seed=SEED, splits=splits)
    res_poly = train_polynomial(
        data_path=args.data_path, figures_dir=args.figures_dir, save_plot=True, seed=SEED, splits=splits
    )
    res_ridge = train_ridge(data_path=args.data_path, seed=SEED, splits=splits)
    res_lasso = train_lasso(data_path=args.data_path, seed=SEED, splits=splits)
    res_tree = train_tree(data_path=args.data_path, seed=SEED, splits=splits)
    res_rf = train_rf(data_path=args.data_path, seed=SEED, splits=splits)

    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Ridge_Coef": res_ridge["coef"],
        "Lasso_Coef": res_lasso["coef"],
    })
    print("\nFeature Coefficients Comparison (standardized features):")
    print(coef_df.to_string(index=False))

    x_idx = np.arange(len(feature_names))
    width = 0.36
    plt.figure(figsize=(9, 4.8))
    plt.bar(x_idx - width / 2, res_ridge["coef"], width, label=f"Ridge (alpha={res_ridge['best_alpha']:.3g})")
    plt.bar(x_idx + width / 2, res_lasso["coef"], width, label=f"Lasso (alpha={res_lasso['best_alpha']:.3g})")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Standardized Coefficients: Ridge vs. Lasso")
    plt.xlabel("Features")
    plt.ylabel("Coefficient Value")
    plt.xticks(x_idx, feature_names, rotation=25, ha="right")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.figures_dir, "part_b_ridge_lasso_coef.png"), dpi=150)
    if args.show_plots:
        plt.show()
    plt.close()

    all_results = [res_linear, res_poly, res_ridge, res_lasso, res_tree, res_rf]
    fitted_models = {item["Model"]: item["model"] for item in all_results}
    comparison_rows = [
        {k: v for k, v in item.items() if k not in ("model", "coef", "best_degree", "best_alpha")}
        for item in all_results
    ]

    comp_df = pd.DataFrame(comparison_rows).sort_values("Test RMSE").reset_index(drop=True)
    print("\nPart B Model Comparison on Held-out Test Set:")
    print(comp_df.to_string(index=False))

    best_model_name = comp_df.loc[0, "Model"]
    best_model = fitted_models[best_model_name]
    print(f"\nSelected Best Model: {best_model_name}")

    best_model_path = os.path.join(args.models_dir, "housing_best_model.joblib")
    joblib.dump(best_model, best_model_path)
    print("Saved best model to:", best_model_path)

    y_pred_best = best_model.predict(X_test)
    residuals = y_test - y_pred_best

    plt.figure(figsize=(7.5, 4.8))
    plt.scatter(y_pred_best, residuals, alpha=0.35, s=14)
    plt.axhline(0, color="red", linestyle="--", linewidth=1.2)
    plt.title(f"Residual Plot ({best_model_name})")
    plt.xlabel("Predicted Median House Value ($100,000 USD)")
    plt.ylabel("Residual (True - Predicted)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.figures_dir, "part_b_residuals.png"), dpi=150)
    if args.show_plots:
        plt.show()
    plt.close()

    price_bins = [-np.inf, 1.5, 3.0, 4.999, np.inf]
    price_labels = ["< 150k", "150k - 300k", "300k - 500k", ">= 500k (Capped?)"]
    bin_idx = pd.cut(y_test, bins=price_bins, labels=price_labels)

    err_df = pd.DataFrame({
        "Price_Bin": bin_idx,
        "y_true": y_test,
        "y_pred": y_pred_best,
        "residual": residuals,
        "abs_err": np.abs(residuals),
    })

    bin_summary = err_df.groupby("Price_Bin", observed=False).agg(
        Count=("y_true", "count"),
        MAE=("abs_err", "mean"),
        RMSE=("residual", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        Mean_Residual=("residual", "mean"),
    )
    print("\nError Breakdown by True Price Range:")
    print(bin_summary.round(4).to_string())

    top10_idx = np.argsort(-np.abs(residuals))[:10]
    cols_preview = {fname: X_test[top10_idx, i] for i, fname in enumerate(feature_names)}
    cols_preview["True_y"] = y_test[top10_idx]
    cols_preview["Pred_y"] = y_pred_best[top10_idx]
    cols_preview["Residual"] = residuals[top10_idx]
    print("\nTop 10 Largest Absolute Errors on Test Set:")
    print(pd.DataFrame(cols_preview).round(4).to_string(index=False))
    print(f"\nSaved all figures to: {os.path.abspath(args.figures_dir)}")


if __name__ == "__main__":
    main()