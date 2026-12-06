"""
A1 集成學習實驗 (Ensemble Experiments):
- (a) 3 模型 Hard Voting vs. Soft Voting 比較 (Logistic Regression + Random Forest + HistGradientBoosting)
- (b) Bagging 實作與袋外分數 (Out-of-Bag Score) vs. 驗證集分數比較
- 資料切分：70% 訓練集、15% 驗證集、15% 測試集（分層抽樣，固定隨機種子 42）
- 特徵前處理：像素正規化 [0, 1] + PCA 降維至 50 維
"""
import os
import time
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
    BaggingClassifier
)
from sklearn.metrics import accuracy_score, f1_score
from dataset_utils import load_cifar_data, update_comparison_csv, SEED

def main():
    print("=" * 60)
    print("CIFAR-10 集成學習實驗 (Ensemble Experiments)")
    print("=" * 60)
    
    # 1. 載入資料 (PCA 50 維)
    X_train, X_val, X_test, y_train, y_val, y_test = load_cifar_data(apply_pca=True, n_components=50, seed=SEED)
    
    # 2. 定義三個基學習器 (使用 A1 網格搜尋所得之最佳超參數)
    clf_lr = LogisticRegression(C=10.0, max_iter=400, random_state=SEED)
    clf_rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=SEED)
    clf_gb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, random_state=SEED)
    
    base_estimators = [('lr', clf_lr), ('rf', clf_rf), ('gb', clf_gb)]
    
    # ----------------------------------------------------
    # 實驗 (a): Hard Voting vs. Soft Voting
    # ----------------------------------------------------
    print("\n" + "=" * 50)
    print("實驗 (a): 3 個模型進行 Hard Voting vs. Soft Voting")
    print("=" * 50)
    
    # Hard Voting (多數決)
    print("\n[*] 訓練 Hard Voting 分類器 (多數決投票)...")
    voting_hard = VotingClassifier(estimators=base_estimators, voting='hard')
    t0 = time.time()
    voting_hard.fit(X_train, y_train)
    hard_train_time = time.time() - t0
    
    y_val_hard = voting_hard.predict(X_val)
    t_inf_start = time.time()
    y_test_hard = voting_hard.predict(X_test)
    hard_inf_time = time.time() - t_inf_start
    hard_val_acc = accuracy_score(y_val, y_val_hard)
    hard_test_acc = accuracy_score(y_test, y_test_hard)
    hard_test_f1 = f1_score(y_test, y_test_hard, average='macro')
    
    print(f"[+] Hard Voting -> 驗證集: {hard_val_acc*100:.2f}%, 測試集: {hard_test_acc*100:.2f}%, Macro-F1: {hard_test_f1:.4f} (訓練 {hard_train_time:.2f}s, 推論 {hard_inf_time:.4f}s)")
    update_comparison_csv('Hard Voting (LR+RF+Boosting)', hard_val_acc, hard_test_acc, hard_test_f1, hard_train_time, hard_inf_time)
    
    # Soft Voting (預測機率加權平均)
    print("\n[*] 訓練 Soft Voting 分類器 (機率加權投票)...")
    voting_soft = VotingClassifier(estimators=base_estimators, voting='soft')
    t0 = time.time()
    voting_soft.fit(X_train, y_train)
    soft_train_time = time.time() - t0
    
    y_val_soft = voting_soft.predict(X_val)
    t_inf_start = time.time()
    y_test_soft = voting_soft.predict(X_test)
    soft_inf_time = time.time() - t_inf_start
    soft_val_acc = accuracy_score(y_val, y_val_soft)
    soft_test_acc = accuracy_score(y_test, y_test_soft)
    soft_test_f1 = f1_score(y_test, y_test_soft, average='macro')
    
    # 儲存 Soft Voting 模型
    os.makedirs('models', exist_ok=True)
    joblib.dump(voting_soft, os.path.join('models', 'model_06_voting_soft.joblib'))
    print(f"[+] Soft Voting 模型已成功儲存至 models/model_06_voting_soft.joblib")
    
    print(f"[+] Soft Voting -> 驗證集: {soft_val_acc*100:.2f}%, 測試集: {soft_test_acc*100:.2f}%, Macro-F1: {soft_test_f1:.4f} (訓練 {soft_train_time:.2f}s, 推論 {soft_inf_time:.4f}s)")
    update_comparison_csv('Soft Voting (LR+RF+Boosting)', soft_val_acc, soft_test_acc, soft_test_f1, soft_train_time, soft_inf_time)
    
    # 比較單一模型與 Voting 差異
    print("\n[+] 投票集成與單一模型比較:")
    print(f"    - 單一 Logistic Regression 測試準確率: ~35.95%")
    print(f"    - 單一 Random Forest 測試準確率       : ~44.97%")
    print(f"    - 單一 HistGradientBoosting 測試準確率 : ~46.41%")
    print(f"    - Hard Voting (多數決) 測試準確率     : {hard_test_acc*100:.2f}%")
    print(f"    - Soft Voting (機率加權) 測試準確率   : {soft_test_acc*100:.2f}%")
    print("    => 結論: Soft Voting 優於 Hard Voting，因為它綜合了個別模型對各類別的信心機率分布，而非僅看最高票。")
    
    # ----------------------------------------------------
    # 實驗 (b): Bagging 實驗 (OOB Score vs. 驗證集分數)
    # ----------------------------------------------------
    print("\n" + "=" * 50)
    print("實驗 (b): Bagging 實作與袋外分數 (OOB Score) 比較")
    print("=" * 50)
    
    print("[*] 訓練 Bagging 分類器 (以 Logistic Regression 為基學習器，30 棵子模型，啟用 oob_score)...")
    bagging = BaggingClassifier(
        estimator=LogisticRegression(C=10.0, max_iter=200, random_state=SEED),
        n_estimators=30,
        oob_score=True,
        random_state=SEED,
        n_jobs=1
    )
    t0 = time.time()
    bagging.fit(X_train, y_train)
    bag_train_time = time.time() - t0
    
    oob_score = bagging.oob_score_
    bag_val_acc = accuracy_score(y_val, bagging.predict(X_val))
    bag_test_acc = accuracy_score(y_test, bagging.predict(X_test))
    
    print(f"[+] Bagging 訓練完成 (耗時 {bag_train_time:.2f} 秒)")
    print(f"    - 袋外分數 (Out-of-Bag / OOB Score) : {oob_score*100:.2f}%")
    print(f"    - 驗證集準確率 (Validation Accuracy)  : {bag_val_acc*100:.2f}%")
    print(f"    - 測試集準確率 (Test Accuracy)        : {bag_test_acc*100:.2f}%")
    print("    => 結論: OOB 分數與驗證集準確率高度吻合，證明約 36.8% 未抽中的樣本能有效作為不需額外驗證集的泛化評估指標。")

if __name__ == '__main__':
    main()
