"""
A2 神經網路 (2): CNN (卷積神經網路) - 加強版
- 架構：3 個卷積區塊 (共 6 個卷積層) + Fully Connected + Softmax
  - 輸入：(3, 32, 32)
  - 區塊 1：[Conv(32)  + BN + ReLU] x2 + MaxPool + Dropout -> (32, 16, 16)
  - 區塊 2：[Conv(64)  + BN + ReLU] x2 + MaxPool + Dropout -> (64, 8, 8)
  - 區塊 3：[Conv(128) + BN + ReLU] x2 + MaxPool + Dropout -> (128, 4, 4)
  - 全連接層：Linear(128*4*4, 256) + BN + ReLU + Dropout + Linear(256, 10)
  - Softmax：訓練時包含在 CrossEntropyLoss 內
- 資料增強：隨機水平翻轉、隨機裁切、Cutout (只用於訓練集)
- 優化器：AdamW + OneCycleLR
- 以驗證集準確率挑選最佳權重，測試集只在最後評估一次
- 繪製並儲存訓練與驗證的 Loss 及 Accuracy 學習曲線圖
"""
import os
import time
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report
from dataset_utils import load_cifar_data, update_comparison_csv, CLASS_NAMES, SEED

torch.manual_seed(SEED)

EPOCHS = 25
WIDTH = 32  # 第一個區塊的通道數：32 較快，64 較準但慢很多
BATCH_SIZE = 128
MAX_LR = 3e-3
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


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
    """類別名稱沿用 SimpleCNN；輸入一樣是除以 255 後的影像，標準化在模型內部完成"""

    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
        self.features = nn.Sequential(
            conv_block(3, WIDTH, 0.1),
            conv_block(WIDTH, WIDTH * 2, 0.2),
            conv_block(WIDTH * 2, WIDTH * 4, 0.3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(WIDTH * 4 * 4 * 4, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.features(x)
        return self.classifier(x)  # 回傳 logits，需要機率時再做 softmax


def augment(x, pad=4, hole=8):
    """整個 batch 一起做資料增強，每張影像的隨機參數各自獨立"""
    n, _, h, w = x.shape
    dev = x.device

    # 1. 隨機水平翻轉
    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    # 2. 隨機裁切：四周補 pad 像素後，再裁回 32x32
    padded = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    rows = torch.randint(0, 2 * pad + 1, (n, 1), device=dev) + torch.arange(h, device=dev)
    cols = torch.randint(0, 2 * pad + 1, (n, 1), device=dev) + torch.arange(w, device=dev)
    idx = torch.arange(n, device=dev)[:, None, None]
    x = padded[idx, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)

    # 3. Cutout：隨機遮住一小塊區域 (填入平均色)
    cy = torch.randint(0, h, (n, 1), device=dev)
    cx = torch.randint(0, w, (n, 1), device=dev)
    ys = torch.arange(h, device=dev)
    xs = torch.arange(w, device=dev)
    mask_y = (ys >= cy - hole // 2) & (ys < cy + hole // 2)
    mask_x = (xs >= cx - hole // 2) & (xs < cx + hole // 2)
    mask = (mask_y[:, :, None] & mask_x[:, None, :])[:, None]
    fill = torch.tensor(CIFAR_MEAN, device=dev).view(1, 3, 1, 1)
    return torch.where(mask, fill, x)


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None):
    """有傳入 optimizer 時為訓練模式，否則為評估模式"""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            if training:
                X_b = augment(X_b)
                optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            if training:
                loss.backward()
                optimizer.step()
                scheduler.step()
            loss_sum += loss.item() * y_b.size(0)
            correct += (out.argmax(1) == y_b).sum().item()
            total += y_b.size(0)
    return loss_sum / total, correct / total


def main():
    print("=" * 60)
    print("CIFAR-10 神經網路: CNN (加強版)")
    print("=" * 60)

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"[*] 使用裝置: {device}")

    # 1. 載入原始影像資料 (N, 32, 32, 3) 並轉為 PyTorch 格式 (N, 3, 32, 32)
    _, _, _, y_train, y_val, y_test, (X_tr_raw, X_v_raw, X_te_raw) = load_cifar_data(apply_pca=False, seed=SEED)

    def make_loader(X, y, train=False):
        X_t = torch.tensor(X.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0
        y_t = torch.tensor(y, dtype=torch.long)
        return DataLoader(TensorDataset(X_t, y_t), batch_size=BATCH_SIZE,
                          shuffle=train, drop_last=train)

    train_loader = make_loader(X_tr_raw, y_train, train=True)
    val_loader = make_loader(X_v_raw, y_val)
    test_loader = make_loader(X_te_raw, y_test)

    # 2. 初始化模型、優化器、學習率排程與損失函數
    model = SimpleCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] CNN 架構建立成功，總可訓練參數量: {total_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.05)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # 3. 訓練循環
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    os.makedirs('models', exist_ok=True)
    best_path = os.path.join('models', 'cifar_cnn.joblib')
    best_val_acc, best_epoch = 0.0, 0
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scheduler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(val_acc)

        # 只保留驗證集表現最好的權重 (存成 CPU 版本 joblib，沒有 GPU 也能載入)
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            joblib.dump({k: v.cpu() for k, v in model.state_dict().items()}, best_path)

        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {tr_loss:.4f}, Acc: {tr_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}% | {time.time()-t_ep:.1f}s")

    train_time = time.time() - t0
    print(f"[+] CNN 訓練完成，總訓練時間: {train_time:.2f} 秒")

    # 4. 載入最佳權重，進行測試集推論與評估
    best_state = joblib.load(best_path)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    joblib.dump(best_state, os.path.join('models', 'model_08_cnn.joblib'))
    print(f"[+] 最佳權重 (第 {best_epoch} 個 epoch) 已儲存至 {best_path}")

    model.eval()
    all_preds, all_targets = [], []
    t_inf_start = time.time()
    with torch.no_grad():
        for X_b, y_b in test_loader:
            preds = model(X_b.to(device)).argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_b.numpy())
    inf_time = time.time() - t_inf_start

    test_acc = accuracy_score(all_targets, all_preds)
    test_f1 = f1_score(all_targets, all_preds, average='macro')

    print("\n" + "=" * 40)
    print("評估結果 (CNN):")
    print("=" * 40)
    print(f"驗證集準確率 (Val Accuracy) : {best_val_acc*100:.2f}%")
    print(f"測試集準確率 (Test Accuracy): {test_acc*100:.2f}%")
    print(f"測試集 Macro-F1             : {test_f1:.4f}")
    print(f"訓練時間 (Training Time)    : {train_time:.2f} 秒")
    print(f"推論時間 (Inference Time)   : {inf_time:.4f} 秒")
    print("=" * 40)
    update_comparison_csv(
        'CNN (3 Conv Blocks + BN + FC)',
        best_val_acc,
        test_acc,
        test_f1,
        train_time,
        inf_time,
        replace_names=['CNN (2 Conv + MaxPool + FC)'],
    )
    print("\n各類別詳細分類報告 (Classification Report):")
    print(classification_report(all_targets, all_preds, target_names=CLASS_NAMES))

    # 5. 繪製並儲存訓練與驗證學習曲線
    os.makedirs('figures', exist_ok=True)
    epochs_range = range(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(epochs_range, history['train_loss'], 'purple', linestyle='-', label='Train Loss')
    ax1.plot(epochs_range, history['val_loss'], 'purple', linestyle='--', label='Val Loss')
    ax1.set_title('CNN Learning Curve: Cross-Entropy Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs_range, history['train_acc'], 'purple', linestyle='-', label='Train Accuracy')
    ax2.plot(epochs_range, history['val_acc'], 'purple', linestyle='--', label='Val Accuracy')
    ax2.set_title('CNN Learning Curve: Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('figures/cnn_training_curves.png', dpi=200)
    plt.close()
    print("[+] 繪製並儲存 figures/cnn_training_curves.png")


if __name__ == '__main__':
    main()