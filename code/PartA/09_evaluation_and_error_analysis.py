"""
A3 評估與錯誤分析 (09_evaluation_and_error_analysis.py)
功能:
1. 展示所有模型之整體評估指標比較表 (Accuracy, Macro-F1, 訓練時間, 推論時間)。
2. 載入最佳模型 (CNN) 在測試集上繪製並儲存混淆矩陣熱圖 (figures/best_model_confusion_matrix.png)。
3. 取出「貓 (Cat)」與「狗 (Dog)」樣本進行二元分類：
   - 繪製並儲存 PR 曲線與 ROC 曲線 (figures/cat_vs_dog_pr_roc_curves.png)
   - 計算 PR-AUC (Average Precision) 與 ROC-AUC
   - 深入診斷與輸出兩者容易混淆的核心原因
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc,
    average_precision_score
)
from dataset_utils import load_cifar_data, CLASS_NAMES, SEED

# 設定 Matplotlib 支援中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# --- CNN 架構 (必須與 cnn_improved.py 訓練時完全一致) ---
def conv_block(in_ch, out_ch, dropout):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Dropout(dropout),
    )


class SimpleCNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(1, 3, 1, 1))
        self.register_buffer('std', torch.ones(1, 3, 1, 1))
        self.features = nn.Sequential(
            conv_block(3, width, 0.1),
            conv_block(width, width * 2, 0.2),
            conv_block(width * 2, width * 4, 0.3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 4 * 4 * 4, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.classifier(self.features(x))


def load_cnn(path):
    state = joblib.load(path) if path.endswith('.joblib') else torch.load(path, map_location='cpu')
    width = state['features.0.0.weight'].shape[0]  # 自動判斷通道數 (32 或 64)
    model = SimpleCNN(width)
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    print("=" * 60)
    print("CIFAR-10 A3: 全模型評估與錯誤分析")
    print("=" * 60)

    os.makedirs('figures', exist_ok=True)

    # 1. 讀取並展示全模型比較表
    csv_path = os.path.join('results', 'models_comparison.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print("\n[+] 1. 全模型綜合評估比較表 (5 個傳統模型 + 集成模型 + MLP + CNN):")
        print("-" * 80)
        print(df.to_string(index=False))
        print("-" * 80)

    # 2. 載入測試集資料
    print("\n[*] 載入測試集進行錯誤診斷與繪圖...")
    _, _, _, _, _, y_test, (_, _, X_test_raw) = load_cifar_data(apply_pca=False, seed=SEED)
    X_test_tensor = torch.tensor(X_test_raw.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0

    # 檢查是否有訓練好的 CNN 模型權重 (優先讀取 .joblib)
    cnn_path = None
    for fname in ('cifar_cnn.joblib', 'model_08_cnn.joblib', 'cifar_cnn.pth', 'model_08_cnn.pth'):
        cand = os.path.join('models', fname)
        if os.path.exists(cand):
            cnn_path = cand
            break

    if cnn_path is not None:
        print(f"[*] 從 {cnn_path} 載入最佳模型 (CNN)...")
        cnn = load_cnn(cnn_path)

        # 進行測試集預測
        all_preds, all_probs = [], []
        with torch.no_grad():
            for i in range(0, len(X_test_tensor), 256):
                out = cnn(X_test_tensor[i:i+256])
                all_probs.extend(torch.softmax(out, dim=1).numpy())
                all_preds.extend(out.argmax(1).numpy())

        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        print(f"[+] CNN 測試集準確率: {(all_preds == y_test).mean()*100:.2f}%")

        # 繪製最佳模型混淆矩陣
        print("[*] 繪製混淆矩陣熱圖...")
        cm = confusion_matrix(y_test, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title('最佳模型 (CNN) 混淆矩陣 (Confusion Matrix)', fontsize=14, fontweight='bold')
        plt.xlabel('預測標籤 (Predicted Label)', fontsize=11)
        plt.ylabel('真實標籤 (True Label)', fontsize=11)
        plt.tight_layout()
        cm_path = os.path.join('figures', 'best_model_confusion_matrix.png')
        plt.savefig(cm_path, dpi=200)
        plt.close()
        print(f"[+] 混淆矩陣已儲存至: {cm_path}")

        # 統計非對角線最大混淆
        cm_no_diag = cm.copy()
        np.fill_diagonal(cm_no_diag, 0)
        top_idx = np.unravel_index(np.argsort(cm_no_diag.ravel())[::-1][:5], cm.shape)
        print("\n[+] 最佳模型最容易被混淆的前 5 組類別對:")
        for i in range(len(top_idx[0])):
            t_cls = CLASS_NAMES[top_idx[0][i]]
            p_cls = CLASS_NAMES[top_idx[1][i]]
            cnt = cm_no_diag[top_idx[0][i], top_idx[1][i]]
            print(f"    #{i+1}: 真實 {t_cls:<10} -> 誤判為 {p_cls:<10} (共 {cnt:3d} 筆)")

        # Cat (3) vs Dog (5) 二元分類診斷
        print("\n[*] 進行 Cat vs. Dog 二元分類 PR 與 ROC 曲線計算...")
        cat_idx, dog_idx = 3, 5
        cd_mask = (y_test == cat_idx) | (y_test == dog_idx)
        y_test_cd = y_test[cd_mask]
        probs_cd = all_probs[cd_mask]

        y_true_bin = (y_test_cd == dog_idx).astype(int)  # 0: Cat, 1: Dog
        prob_dog = probs_cd[:, dog_idx]
        prob_cat = probs_cd[:, cat_idx]
        bin_score = prob_dog / (prob_dog + prob_cat + 1e-12)

        prec, rec, _ = precision_recall_curve(y_true_bin, bin_score)
        ap = average_precision_score(y_true_bin, bin_score)
        fpr, tpr, _ = roc_curve(y_true_bin, bin_score)
        roc_auc_val = auc(fpr, tpr)

        print(f"[+] Cat vs Dog PR-AUC (Average Precision): {ap:.4f}")
        print(f"[+] Cat vs Dog ROC-AUC                   : {roc_auc_val:.4f}")

        # 繪圖
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ax1.plot(rec, prec, color='blue', lw=2, label=f'PR 曲線 (AP = {ap:.4f})')
        ax1.set_xlabel('召回率 (Recall)')
        ax1.set_ylabel('精確率 (Precision)')
        ax1.set_title('Cat vs. Dog Precision-Recall (PR) 曲線', fontsize=12, fontweight='bold')
        ax1.legend(loc='lower left')
        ax1.grid(True)

        ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲線 (AUC = {roc_auc_val:.4f})')
        ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax2.set_xlabel('偽陽性率 (False Positive Rate)')
        ax2.set_ylabel('真陽性率 (True Positive Rate)')
        ax2.set_title('Cat vs. Dog ROC 曲線', fontsize=12, fontweight='bold')
        ax2.legend(loc='lower right')
        ax2.grid(True)

        plt.tight_layout()
        pr_roc_path = os.path.join('figures', 'cat_vs_dog_pr_roc_curves.png')
        plt.savefig(pr_roc_path, dpi=200)
        plt.close()
        print(f"[+] PR 與 ROC 曲線圖已儲存至: {pr_roc_path}")
    else:
        print("[-] 提示: 請先執行 CNN 訓練程式產生權重檔，再執行本程式進行繪圖。")

    print("\n" + "=" * 60)
    print("【Cat vs. Dog 容易混淆之原因分析】")
    print("=" * 60)
    reasons = [
        "1. 低解析度限制 (32x32 像素)：CIFAR-10 影像細節極度缺乏，區分貓與狗最關鍵的臉部微細特徵（如瞳孔垂直度、鬍鬚、吻部突出長度、肉墊形狀）在像素混合下多數遺失。",
        "2. 解剖骨骼形態與姿態多樣性：貓與狗同屬食肉目四足哺乳動物，具備相似的四肢、垂耳/尖耳、尾巴與軀幹輪廓，且資料集涵蓋躺臥、奔跑、蜷縮、大頭特寫等多樣姿態，難以用剛性模板區分。",
        "3. 毛色與紋理高度重疊：黑貓/黑狗、白貓/白狗、黃褐色花斑等顏色直方圖幾乎相同，僅靠淺層顏色紋理特徵極易產生混淆。",
        "4. 共用背景上下文 (Context)：兩者主要出現在居家室內（地毯、沙發、地板）或戶外草皮，周圍環境特徵無法提供輔助區分資訊。"
    ]
    for r in reasons:
        print(r)
    print("=" * 60)


if __name__ == '__main__':
    main()