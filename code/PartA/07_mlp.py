"""
A2 神經網路 (1): MLP (多層感知器) 比較實驗
- 架構配置：輸入層 (3072) -> 隱藏層1 (512) -> 隱藏層2 (256) -> 輸出層 (10) + Softmax (2 個隱藏層)
- 基準模型：ReLU + Adam (lr=0.001)
- 兩組單變數比較實驗：
  1. 激活函數比較：將 ReLU 替換為 Sigmoid (保持 Adam)
  2. 優化器比較：將 Adam 替換為 SGD (保持 ReLU, lr=0.01, momentum=0.9)
- 繪製並儲存訓練與驗證的 Loss 與 Accuracy 比較曲線圖
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from dataset_utils import load_cifar_data, update_comparison_csv, SEED

torch.manual_seed(SEED)

class FlexibleMLP(nn.Module):
    """
    自適應多層感知器，支援切換 'relu' 或 'sigmoid' 激活函數。
    """
    def __init__(self, activation='relu'):
        super().__init__()
        act = nn.ReLU() if activation == 'relu' else nn.Sigmoid()
        self.net = nn.Sequential(
            nn.Linear(3072, 512),
            act,
            nn.Linear(512, 256),
            act,
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.net(x)

def train_epoch(model, dataloader, optimizer, criterion):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for X_b, y_b in dataloader:
        optimizer.zero_grad()
        out = model(X_b)
        loss = criterion(out, y_b)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * X_b.size(0)
        _, preds = out.max(1)
        total += y_b.size(0)
        correct += preds.eq(y_b).sum().item()
    return running_loss / total, correct / total

def eval_epoch(model, dataloader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X_b, y_b in dataloader:
            out = model(X_b)
            loss = criterion(out, y_b)
            running_loss += loss.item() * X_b.size(0)
            _, preds = out.max(1)
            total += y_b.size(0)
            correct += preds.eq(y_b).sum().item()
    return running_loss / total, correct / total

def run_experiment(model, optimizer, criterion, train_loader, val_loader, epochs=12, desc=""):
    print(f"\n[*] 開始訓練模型: {desc} (Epochs={epochs})")
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    t0 = time.time()
    for ep in range(epochs):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(val_acc)
        print(f"  Epoch {ep+1:02d}/{epochs:02d} | Train Loss: {tr_loss:.4f}, Acc: {tr_acc*100:.2f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%")
    print(f"[+] {desc} 完成，耗時: {time.time()-t0:.2f} 秒")
    return history

def main():
    print("=" * 60)
    print("CIFAR-10 神經網路: MLP 比較實驗 (ReLU vs Sigmoid, Adam vs SGD)")
    print("=" * 60)
    
    # 1. 載入原始像素展平向量 (不進行 PCA，讓神經網路學習高維特徵)
    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_cifar_data(apply_pca=False, seed=SEED)
    
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    
    batch_size = 128
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    criterion = nn.CrossEntropyLoss()
    epochs = 20
    os.makedirs('figures', exist_ok=True)
    
    # --- 基準模型: ReLU + Adam ---
    mlp_baseline = FlexibleMLP(activation='relu')
    opt_adam = optim.Adam(mlp_baseline.parameters(), lr=0.001)
    t_mlp_start = time.time()
    hist_baseline = run_experiment(mlp_baseline, opt_adam, criterion, train_loader, val_loader, epochs, "基準模型 (ReLU + Adam)")
    mlp_train_time = time.time() - t_mlp_start
    
    # --- 比較實驗 1: Sigmoid + Adam ---
    mlp_sigmoid = FlexibleMLP(activation='sigmoid')
    opt_adam_sig = optim.Adam(mlp_sigmoid.parameters(), lr=0.001)
    hist_sigmoid = run_experiment(mlp_sigmoid, opt_adam_sig, criterion, train_loader, val_loader, epochs, "比較實驗 1 (Sigmoid + Adam)")
    
    # --- 比較實驗 2: ReLU + SGD ---
    mlp_sgd = FlexibleMLP(activation='relu')
    opt_sgd = optim.SGD(mlp_sgd.parameters(), lr=0.01, momentum=0.9)
    hist_sgd = run_experiment(mlp_sgd, opt_sgd, criterion, train_loader, val_loader, epochs, "比較實驗 2 (ReLU + SGD)")
    
    # 測試集評估基準模型
    mlp_baseline.eval()
    all_preds, all_targets = [], []
    t_start = time.time()
    with torch.no_grad():
        for X_b, y_b in test_loader:
            out = mlp_baseline(X_b)
            _, p = out.max(1)
            all_preds.extend(p.cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())
    inf_time = time.time() - t_start
    test_acc = accuracy_score(all_targets, all_preds)
    test_f1 = f1_score(all_targets, all_preds, average='macro')
    
    print("\n" + "=" * 50)
    print(f"MLP 基準模型測試集準確率 (Test Accuracy): {test_acc*100:.2f}%")
    print(f"MLP 基準模型測試集 Macro-F1             : {test_f1:.4f}")
    print(f"MLP 推論時間 (Inference Time)           : {inf_time:.4f} 秒")
    print(f"MLP 總參數量                            : {sum(p.numel() for p in mlp_baseline.parameters()):,}")
    print("=" * 50)
    
    # 儲存基準模型權重至 models/
    os.makedirs('models', exist_ok=True)
    torch.save(mlp_baseline.state_dict(), os.path.join('models', 'model_07_mlp.pth'))
    print(f"[+] MLP 基準模型權重已儲存至 models/model_07_mlp.pth")
    update_comparison_csv('MLP (Baseline: ReLU + Adam)', hist_baseline['val_acc'][-1], test_acc, test_f1, mlp_train_time, inf_time)
    
    # 繪製圖 1: ReLU vs Sigmoid
    epochs_range = range(1, epochs + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(epochs_range, hist_baseline['train_loss'], 'b-', label='Train Loss (ReLU)')
    ax1.plot(epochs_range, hist_baseline['val_loss'], 'b--', label='Val Loss (ReLU)')
    ax1.plot(epochs_range, hist_sigmoid['train_loss'], 'r-', label='Train Loss (Sigmoid)')
    ax1.plot(epochs_range, hist_sigmoid['val_loss'], 'r--', label='Val Loss (Sigmoid)')
    ax1.set_title('MLP Activation Comparison: Loss (ReLU vs. Sigmoid)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs_range, hist_baseline['train_acc'], 'b-', label='Train Acc (ReLU)')
    ax2.plot(epochs_range, hist_baseline['val_acc'], 'b--', label='Val Acc (ReLU)')
    ax2.plot(epochs_range, hist_sigmoid['train_acc'], 'r-', label='Train Acc (Sigmoid)')
    ax2.plot(epochs_range, hist_sigmoid['val_acc'], 'r--', label='Val Acc (Sigmoid)')
    ax2.set_title('MLP Activation Comparison: Accuracy (ReLU vs. Sigmoid)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('figures/mlp_relu_vs_sigmoid.png', dpi=200)
    plt.close()
    print("[+] 繪製並儲存 figures/mlp_relu_vs_sigmoid.png")
    
    # 繪製圖 2: Adam vs SGD
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(epochs_range, hist_baseline['train_loss'], 'b-', label='Train Loss (Adam)')
    ax1.plot(epochs_range, hist_baseline['val_loss'], 'b--', label='Val Loss (Adam)')
    ax1.plot(epochs_range, hist_sgd['train_loss'], 'g-', label='Train Loss (SGD)')
    ax1.plot(epochs_range, hist_sgd['val_loss'], 'g--', label='Val Loss (SGD)')
    ax1.set_title('MLP Optimizer Comparison: Loss (Adam vs. SGD)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs_range, hist_baseline['train_acc'], 'b-', label='Train Acc (Adam)')
    ax2.plot(epochs_range, hist_baseline['val_acc'], 'b--', label='Val Acc (Adam)')
    ax2.plot(epochs_range, hist_sgd['train_acc'], 'g-', label='Train Acc (SGD)')
    ax2.plot(epochs_range, hist_sgd['val_acc'], 'g--', label='Val Acc (SGD)')
    ax2.set_title('MLP Optimizer Comparison: Accuracy (Adam vs. SGD)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('figures/mlp_adam_vs_sgd.png', dpi=200)
    plt.close()
    print("[+] 繪製並儲存 figures/mlp_adam_vs_sgd.png")

if __name__ == '__main__':
    main()
