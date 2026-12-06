import argparse
import glob
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

SEED = 42
DEFAULT_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def find_cifar_train_npz(base_dir: str) -> str:
    candidates = [
        os.path.join(base_dir, "student_dataset", "student_dataset", "cifar_train.npz"),
        os.path.join(base_dir, "student_dataset", "cifar_train.npz"),
        os.path.join(base_dir, "cifar_train.npz"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p

    for pattern in [
        os.path.join(base_dir, "**", "*cifar*train*.npz"),
        os.path.join(base_dir, "**", "*train*.npz"),
    ]:
        matches = glob.glob(pattern, recursive=True)
        for m in matches:
            if "housing" not in os.path.basename(m).lower() and "climate" not in os.path.basename(m).lower():
                return m

    raise FileNotFoundError(
        f"找不到 Part A 訓練資料 .npz，請用 --data-path 指定路徑（目前搜尋起點: {base_dir}）"
    )


def load_train_samples(npz_path: str, n_samples: int = 10000, seed: int = SEED):
    with np.load(npz_path, allow_pickle=True) as data:
        keys = list(data.files)
        x_key = "X" if "X" in data else ("x" if "x" in data else None)
        y_key = "y" if "y" in data else ("Y" if "Y" in data else ("labels" if "labels" in data else None))
        if x_key is None or y_key is None:
            raise KeyError(f"{npz_path} 必須包含特徵與標籤欄位，目前 keys: {keys}")

        X_all = np.asarray(data[x_key])
        y_all = np.asarray(data[y_key]).ravel()

        label_names = None
        for name_key in ["label_names", "class_names", "classes"]:
            if name_key in data:
                label_names = [str(v) for v in np.asarray(data[name_key]).ravel()]
                break

    if len(X_all) != len(y_all):
        raise ValueError(f"X 筆數 ({len(X_all)}) 與 y 筆數 ({len(y_all)}) 不一致")

    n_take = min(n_samples, len(X_all))
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X_all), size=n_take, replace=False))

    X_sub = X_all[idx].reshape(n_take, -1).astype(np.float64)
    y_sub = y_all[idx]
    return X_sub, y_sub, label_names


def choose_best_k(k_values, inertias, silhouettes):
    best_idx = int(np.argmax(silhouettes))
    return int(k_values[best_idx])


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Run Part A4 Clustering (PCA + K-Means + t-SNE).")
    parser.add_argument(
        "--data-path",
        default=None,
        help="Path to CIFAR/Part A training .npz file (auto-detected if omitted)",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(base_dir, "outputs_a4"),
        help="Directory to save plots, tables, and summary metrics",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10000,
        help="Number of training samples to use (default: 10000)",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help="Number of PCA components (default: 50)",
    )
    parser.add_argument(
        "--k-min",
        type=int,
        default=2,
        help="Minimum K for K-Means (default: 2)",
    )
    parser.add_argument(
        "--k-max",
        type=int,
        default=15,
        help="Maximum K for K-Means (default: 15)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = args.data_path if args.data_path else find_cifar_train_npz(base_dir)
    print(f"[Info] Using dataset: {npz_path}")

    # 1. Sample, standardize, and reduce to 50 dims with PCA (no labels used)
    X_sub, y_sub, label_names = load_train_samples(npz_path, n_samples=args.n_samples, seed=SEED)
    print(f"[Info] Sampled shape: {X_sub.shape}, labels shape: {y_sub.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    n_comp = min(args.pca_components, X_scaled.shape[1], X_scaled.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    explained_ratio_sum = float(np.sum(pca.explained_variance_ratio_))
    print(f"[PCA] Kept {n_comp} components -> Cumulative explained variance: {explained_ratio_sum * 100:.2f}%")

    # 2. K-Means for k in [k_min, k_max] (strictly without using labels)
    k_values = list(range(args.k_min, args.k_max + 1))
    inertias = []
    silhouettes = []
    models_by_k = {}

    t0 = time.time()
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        cluster_labels = km.fit_predict(X_pca)
        inertias.append(float(km.inertia_))
        sil = float(silhouette_score(X_pca, cluster_labels, sample_size=min(5000, len(X_pca)), random_state=SEED))
        silhouettes.append(sil)
        models_by_k[k] = (km, cluster_labels)
        print(f"  k={k:2d} | Inertia={km.inertia_:12.2f} | Silhouette={sil:.4f}")

    print(f"[Info] K-Means sweep finished in {time.time() - t0:.2f}s")

    chosen_k = choose_best_k(k_values, inertias, silhouettes)
    _, chosen_clusters = models_by_k[chosen_k]

    ari = float(adjusted_rand_score(y_sub, chosen_clusters))
    nmi = float(normalized_mutual_info_score(y_sub, chosen_clusters))
    print(f"[Selection] Chosen k={chosen_k} | ARI={ari:.4f} | NMI={nmi:.4f}")

    # Plot Elbow & Silhouette curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(k_values, inertias, marker="o")
    axes[0].axvline(chosen_k, linestyle="--", color="red", label=f"Chosen k={chosen_k}")
    axes[0].set_title("Elbow Method (Inertia vs. k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
    axes[0].set_xticks(k_values)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(k_values, silhouettes, marker="s", color="tab:orange")
    axes[1].axvline(chosen_k, linestyle="--", color="red", label=f"Chosen k={chosen_k}")
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_values)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(f"Part A4: K-Means on {len(X_pca)} Samples (50-D PCA, Explained Var={explained_ratio_sum*100:.2f}%)")
    fig.tight_layout()
    elbow_sil_path = os.path.join(args.out_dir, "a4_elbow_silhouette.png")
    fig.savefig(elbow_sil_path, dpi=150)
    plt.close(fig)

    # 3. Compare K-Means clusters with true labels
    ct = pd.crosstab(
        index=[f"Cluster {c}" for c in chosen_clusters],
        columns=y_sub,
        rownames=["Cluster"],
        colnames=["True_Label"]
    )
    ct_path = os.path.join(args.out_dir, "a4_cluster_vs_true_crosstab.csv")
    ct.to_csv(ct_path)

    metrics_df = pd.DataFrame({
        "k": k_values,
        "inertia": inertias,
        "silhouette": silhouettes,
    })
    metrics_path = os.path.join(args.out_dir, "a4_kmeans_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)

    total_correct = 0
    purity_rows = []
    for c in sorted(np.unique(chosen_clusters)):
        mask = (chosen_clusters == c)
        vals, cnts = np.unique(y_sub[mask], return_counts=True)
        top_idx = int(np.argmax(cnts))
        dom_label = vals[top_idx]
        dom_count = int(cnts[top_idx])
        cluster_size = int(np.sum(mask))
        total_correct += dom_count
        purity_rows.append({
            "cluster": int(c),
            "size": cluster_size,
            "dominant_true_label": dom_label,
            "dominant_count": dom_count,
            "purity": round(dom_count / max(cluster_size, 1), 4),
        })

    overall_purity = total_correct / len(y_sub)
    purity_df = pd.DataFrame(purity_rows)
    purity_path = os.path.join(args.out_dir, "a4_cluster_purity.csv")
    purity_df.to_csv(purity_path, index=False)

    print("\n=== Cluster vs. True Label Summary ===")
    print(f"Overall Purity : {overall_purity:.4f}")
    print(f"Adjusted Rand  : {ari:.4f}")
    print(f"Normalized MI  : {nmi:.4f}")
    print(purity_df.to_string(index=False))

    # 4. t-SNE (2D visualization ONLY; never used as input to K-Means)
    print("\n[t-SNE] Projecting 50-D PCA features to 2D...")
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=SEED)
    X_tsne = tsne.fit_transform(X_pca)

    unique_true = np.sort(np.unique(y_sub))
    label_text_map = {}
    for u in unique_true:
        try:
            idx_int = int(u)
            if label_names is not None and 0 <= idx_int < len(label_names):
                label_text_map[u] = f"{idx_int}: {label_names[idx_int]}"
            elif 0 <= idx_int < len(DEFAULT_CLASS_NAMES):
                label_text_map[u] = f"{idx_int}: {DEFAULT_CLASS_NAMES[idx_int]}"
            else:
                label_text_map[u] = str(u)
        except (ValueError, TypeError):
            label_text_map[u] = str(u)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for u in unique_true:
        m = (y_sub == u)
        axes[0].scatter(X_tsne[m, 0], X_tsne[m, 1], s=8, alpha=0.65, label=label_text_map[u])
    axes[0].set_title("t-SNE Colored by True Label")
    axes[0].set_xlabel("t-SNE Dimension 1")
    axes[0].set_ylabel("t-SNE Dimension 2")
    axes[0].legend(markerscale=2.5, fontsize=8, loc="best")
    axes[0].grid(True, alpha=0.25)

    for c in sorted(np.unique(chosen_clusters)):
        m = (chosen_clusters == c)
        axes[1].scatter(X_tsne[m, 0], X_tsne[m, 1], s=8, alpha=0.65, label=f"Cluster {c}")
    axes[1].set_title(f"t-SNE Colored by K-Means Cluster (k={chosen_k})")
    axes[1].set_xlabel("t-SNE Dimension 1")
    axes[1].set_ylabel("t-SNE Dimension 2")
    axes[1].legend(markerscale=2.5, fontsize=8, loc="best")
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Part A4: 2D t-SNE Visualization (from 50-D PCA; Visualization Only)")
    fig.tight_layout()
    tsne_path = os.path.join(args.out_dir, "a4_tsne_comparison.png")
    fig.savefig(tsne_path, dpi=150)
    plt.close(fig)

    # Save text report summary
    report_txt_path = os.path.join(args.out_dir, "a4_report_summary.txt")
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("Part A4 Clustering Summary\n")
        f.write("=" * 40 + "\n")
        f.write(f"Dataset path              : {npz_path}\n")
        f.write(f"Samples used              : {len(X_sub)}\n")
        f.write(f"PCA components            : {n_comp}\n")
        f.write(f"PCA explained variance    : {explained_ratio_sum * 100:.2f}%\n")
        f.write(f"Chosen k                  : {chosen_k}\n")
        f.write(f"Chosen k Silhouette       : {silhouettes[k_values.index(chosen_k)]:.4f}\n")
        f.write(f"Chosen k Inertia          : {inertias[k_values.index(chosen_k)]:.2f}\n")
        f.write(f"Overall Cluster Purity    : {overall_purity:.4f}\n")
        f.write(f"Adjusted Rand Index (ARI) : {ari:.4f}\n")
        f.write(f"Normalized MI (NMI)       : {nmi:.4f}\n")
        f.write("\nSaved files:\n")
        f.write(f"  - {elbow_sil_path}\n")
        f.write(f"  - {tsne_path}\n")
        f.write(f"  - {ct_path}\n")
        f.write(f"  - {purity_path}\n")
        f.write(f"  - {metrics_path}\n")

    print(f"\n[Done] All A4 outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
