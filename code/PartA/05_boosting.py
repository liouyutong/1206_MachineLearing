"""
A1 傳統模型 (5): Boosting 方法 (HistGradientBoosting / 梯度提升樹)
- 資料切分：70% 訓練集、15% 驗證集、15% 測試集（分層抽樣，固定隨機種子 42）
- 特徵前處理：像素正規化 [0, 1] + PCA 降維至 50 維
- 超參數調整：3 折交叉驗證 (Stratified K-Fold CV) 網格搜尋參數 learning_rate 與 max_iter
- 評估指標：Accuracy, Macro-F1, 訓練時間, 推論時間
"""
import os
import time
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report
from dataset_utils import load_cifar_data, update_comparison_csv, CLASS_NAMES, SEED

def main():
    print("=" * 60)
    print("CIFAR-10 分類: Boosting 方法 (HistGradientBoosting)")
    print("=" * 60)
    
    # 1. 載入資料 (PCA 50 維)
    X_train, X_val, X_test, y_train, y_val, y_test = load_cifar_data(apply_pca=True, n_components=50, seed=SEED)
    
    # 2. 網格搜尋超參數 learning_rate 與 max_iter
    sub_size = 8000
    idx_sub = np.random.RandomState(SEED).choice(len(X_train), size=sub_size, replace=False)
    X_sub, y_sub = X_train[idx_sub], y_train[idx_sub]
    
    param_grid = {
        'learning_rate': [0.05, 0.1],
        'max_iter': [50, 100]
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    
    print("\n[*] 進行 3-fold 網格搜尋超參數 learning_rate: [0.05, 0.1], max_iter: [50, 100] ...")
    grid = GridSearchCV(
        HistGradientBoostingClassifier(random_state=SEED),
        param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=1,
        verbose=1
    )
    t0 = time.time()
    grid.fit(X_sub, y_sub)
    tune_time = time.time() - t0
    
    print(f"[+] 網格搜尋完成 (耗時 {tune_time:.2f}s)")
    print(f"[+] 最佳超參數組合: {grid.best_params_}")
    print(f"[+] 最佳 CV 準確率: {grid.best_score_:.4f}")
    
    # 3. 使用最佳超參數在完整訓練集 (40,600 筆) 上擬合
    best_params = grid.best_params_
    print(f"\n[*] 在完整訓練集上訓練最佳 HistGradientBoosting 模型 {best_params} ...")
    model = HistGradientBoostingClassifier(
        learning_rate=best_params['learning_rate'],
        max_iter=best_params['max_iter'],
        random_state=SEED
    )
    
    t_train_start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t_train_start
    print(f"[+] 訓練完成，耗時: {train_time:.2f} 秒")
    
    # 儲存模型至 models/
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, os.path.join('models', 'model_05_hist_boosting.joblib'))
    print(f"[+] 模型已成功儲存至 models/model_05_hist_boosting.joblib")
    
    # 4. 驗證集與測試集評估
    y_pred_val = model.predict(X_val)
    val_acc = accuracy_score(y_val, y_pred_val)
    
    t_inf_start = time.time()
    y_pred_test = model.predict(X_test)
    inf_time = time.time() - t_inf_start
    
    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test, average='macro')
    
    print("\n" + "=" * 40)
    print("評估結果 (HistGradientBoosting):")
    print("=" * 40)
    print(f"驗證集準確率 (Val Accuracy) : {val_acc*100:.2f}%")
    print(f"測試集準確率 (Test Accuracy): {test_acc*100:.2f}%")
    print(f"測試集 Macro-F1             : {test_f1:.4f}")
    print(f"訓練時間 (Training Time)    : {train_time:.2f} 秒")
    print(f"推論時間 (Inference Time)   : {inf_time:.4f} 秒")
    print("=" * 40)
    update_comparison_csv('HistGradientBoosting', val_acc, test_acc, test_f1, train_time, inf_time)
    print("\n各類別詳細分類報告 (Classification Report):")
    print(classification_report(y_test, y_pred_test, target_names=CLASS_NAMES))

if __name__ == '__main__':
    main()
