"""
A1 傳統模型 (3): RBF-SVM (放射狀基底核支援向量機)
- 資料切分：70% 訓練集、15% 驗證集、15% 測試集（分層抽樣，固定隨機種子 42）
- 特徵前處理：影像攤平 + 像素正規化 [0, 1] + PCA 降維
- 超參數調整：10,000 筆分層子集上以 3 折交叉驗證網格搜尋 PCA 維度、C 與 gamma
- 最終模型：使用完整訓練集訓練
- 評估指標：Accuracy, Macro-F1, 訓練時間, 推論時間
"""
import os
import time
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from dataset_utils import load_cifar_data, update_comparison_csv, CLASS_NAMES, SEED

# Windows 使用者名稱含中文時，改用純英文暫存路徑
if os.name == 'nt':
    os.environ['JOBLIB_TEMP_FOLDER'] = r'C:\joblib_temp'

PARAM_GRID = {
    'pca__n_components': [150, 200],
    'svm__C': [1.5, 2.0, 3.0],
    'svm__gamma': [0.01, 0.013, 0.016],
}


def flatten(X_raw):
    """(N, 32, 32, 3) uint8 -> (N, 3072) [0, 1]，與 predict.py 的處理相同"""
    return X_raw.reshape(len(X_raw), -1).astype(np.float32) / 255.0


def main():
    print("=" * 60)
    print("CIFAR-10 分類: RBF-SVM (像素 + PCA)")
    print("=" * 60)

    # 1. 載入原始影像，攤平並正規化
    _, _, _, y_train, y_val, y_test, (X_tr_raw, X_v_raw, X_te_raw) = load_cifar_data(apply_pca=False, seed=SEED)
    X_train, X_val, X_test = flatten(X_tr_raw), flatten(X_v_raw), flatten(X_te_raw)

    # 2. 網格搜尋 (分層抽樣子集)
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=10000, stratify=y_train, random_state=SEED)

    # PCA 放在 Pipeline 內，每一折只用該折的訓練資料擬合
    pipe = Pipeline([
        ('pca', PCA(random_state=SEED)),
        ('svm', SVC(kernel='rbf', cache_size=500)),
    ])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    print("\n[*] 進行 3-fold 網格搜尋超參數 ...")
    grid = GridSearchCV(pipe, PARAM_GRID, cv=cv, scoring='accuracy',
                        n_jobs=-1, refit=False, verbose=1)
    t0 = time.time()
    grid.fit(X_sub, y_sub)
    print(f"[+] 網格搜尋完成 (耗時 {time.time() - t0:.2f}s)")

    print("[+] CV 準確率前 5 名:")
    scores = grid.cv_results_['mean_test_score']
    for i in np.argsort(scores)[::-1][:5]:
        print(f"    {scores[i]:.4f} | {grid.cv_results_['params'][i]}")
    print(f"[+] 最佳超參數組合: {grid.best_params_}")

    # 3. 使用最佳超參數在完整訓練集上訓練
    print(f"\n[*] 在完整訓練集 ({len(y_train):,} 筆) 上訓練 RBF-SVM ...")
    pipe.set_params(**grid.best_params_, svm__cache_size=2000)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"[+] 訓練完成，耗時: {train_time:.2f} 秒")

    os.makedirs('models', exist_ok=True)
    joblib.dump(pipe, os.path.join('models', 'model_03_rbf_svm.joblib'))
    joblib.dump(pipe, os.path.join('models', 'cifar_best_classical.joblib'))
    print("[+] 模型已成功儲存至 models/model_03_rbf_svm.joblib 以及 models/cifar_best_classical.joblib")

    # 4. 驗證集與測試集評估 (訓練集準確率抽 2,000 筆估計)
    idx = np.random.RandomState(SEED).choice(len(X_train), size=2000, replace=False)
    train_acc = accuracy_score(y_train[idx], pipe.predict(X_train[idx]))
    val_acc = accuracy_score(y_val, pipe.predict(X_val))

    t0 = time.time()
    y_pred_test = pipe.predict(X_test)
    inf_time = time.time() - t0

    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test, average='macro')

    print("\n" + "=" * 40)
    print("評估結果 (RBF-SVM):")
    print("=" * 40)
    print(f"訓練集準確率 (抽樣 2,000 筆): {train_acc*100:.2f}%")
    print(f"驗證集準確率 (Val Accuracy)  : {val_acc*100:.2f}%")
    print(f"測試集準確率 (Test Accuracy) : {test_acc*100:.2f}%")
    print(f"測試集 Macro-F1              : {test_f1:.4f}")
    print(f"訓練時間 (Training Time)     : {train_time:.2f} 秒")
    print(f"推論時間 (Inference Time)    : {inf_time:.4f} 秒")
    print("=" * 40)
    update_comparison_csv('RBF-SVM', val_acc, test_acc, test_f1, train_time, inf_time)
    print("\n各類別詳細分類報告 (Classification Report):")
    print(classification_report(y_test, y_pred_test, target_names=CLASS_NAMES))


if __name__ == '__main__':
    main()