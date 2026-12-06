"""
CIFAR-10 共用資料前處理與載入工具 (dataset_utils.py)
提供統一的分層抽樣（Stratified Sampling 70/15/15）、像素歸一化與 PCA 降維功能。
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

SEED = 42

def load_cifar_data(apply_pca=True, n_components=50, seed=SEED):
    """
    載入 cifar_train.npz 資料集並進行分層切分與預處理。
    
    參數:
        apply_pca (bool): 是否對展平後的像素進行 PCA 降維（適合傳統模型）
        n_components (int): PCA 保留的主成分數量（預設 50）
        seed (int): 隨機種子（預設 42）
        
    回傳:
        若 apply_pca=True:
            X_train, X_val, X_test, y_train, y_val, y_test
            (特徵形狀為 (N, 50))
        若 apply_pca=False:
            X_train, X_val, X_test, y_train, y_val, y_test, (X_train_raw, X_val_raw, X_test_raw)
            (X_* 為展平向量 (N, 3072)，X_*_raw 為原始影像 (N, 32, 32, 3))
    """
    print(f"[*] 載入 cifar_train.npz (Seed={seed})...")
    data = np.load('cifar_train.npz')
    X_raw = data['X']  # (58000, 32, 32, 3), uint8
    y_raw = data['y']  # (58000,), uint8
    
    # 分層切分：Train 70%, Val 15%, Test 15%
    X_train_raw, X_temp, y_train, y_temp = train_test_split(
        X_raw, y_raw, test_size=0.30, stratify=y_raw, random_state=seed
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    
    # 展平並像素歸一化至 [0, 1]
    X_train_flat = X_train_raw.reshape(len(X_train_raw), -1).astype(np.float32) / 255.0
    X_val_flat = X_val_raw.reshape(len(X_val_raw), -1).astype(np.float32) / 255.0
    X_test_flat = X_test_raw.reshape(len(X_test_raw), -1).astype(np.float32) / 255.0
    
    if apply_pca:
        print(f"[*] 執行 PCA 降維至 {n_components} 個主成分...")
        pca = PCA(n_components=n_components, random_state=seed)
        X_train_pca = pca.fit_transform(X_train_flat)
        X_val_pca = pca.transform(X_val_flat)
        X_test_pca = pca.transform(X_test_flat)
        explained = pca.explained_variance_ratio_.sum()
        os.makedirs('models', exist_ok=True)
        joblib.dump(pca, os.path.join('models', 'cifar_pca.joblib'))
        print(f"[*] PCA 完成，解釋變異量: {explained*100:.2f}% (已儲存至 models/cifar_pca.joblib)")
        return X_train_pca, X_val_pca, X_test_pca, y_train, y_val, y_test
    else:
        return X_train_flat, X_val_flat, X_test_flat, y_train, y_val, y_test, (X_train_raw, X_val_raw, X_test_raw)


MODEL_ORDER = [
    'Logistic Regression',
    'KNN',
    'RBF-SVM',
    'Random Forest',
    'HistGradientBoosting',
    'Hard Voting (LR+RF+Boosting)',
    'Soft Voting (LR+RF+Boosting)',
    'MLP (Baseline: ReLU + Adam)',
    'CNN (3 Conv Blocks + BN + FC)',
]


def update_comparison_csv(model_name, val_acc, test_acc, macro_f1, train_time, inf_time,
                          replace_names=None, csv_path=os.path.join('results', 'models_comparison.csv')):
    """
    將單一模型的最新評估結果寫入（新增或覆寫）results/models_comparison.csv。
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    columns = ['Model', 'Val Accuracy', 'Test Accuracy', 'Macro-F1', 'Train Time (s)', 'Inference Time (s)']

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(columns=columns)

    names_to_remove = {model_name}
    if replace_names:
        names_to_remove.update(replace_names)
    df = df[~df['Model'].isin(names_to_remove)]

    new_row = pd.DataFrame([{
        'Model': model_name,
        'Val Accuracy': float(val_acc),
        'Test Accuracy': float(test_acc),
        'Macro-F1': float(macro_f1),
        'Train Time (s)': round(float(train_time), 2),
        'Inference Time (s)': round(float(inf_time), 4),
    }])
    df = pd.concat([df, new_row], ignore_index=True)

    order_map = {name: idx for idx, name in enumerate(MODEL_ORDER)}
    df['_order'] = df['Model'].map(lambda x: order_map.get(x, len(MODEL_ORDER)))
    df = df.sort_values('_order', kind='stable').drop(columns=['_order']).reset_index(drop=True)

    df.to_csv(csv_path, index=False)
    print(f"[+] 已更新評估比較表: {csv_path} ({model_name})")
