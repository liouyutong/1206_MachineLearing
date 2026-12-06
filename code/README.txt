程式碼架構說明

code/
├── README.txt                                       # 專案程式碼說明文件
├── requirement.txt                                  # Python 套件相依清單
│
├── PartA/                                           # CIFAR-10 影像分類與無監督分群
│   ├── dataset_utils.py                            # 共用資料載入、切分、PCA 降維與結果表更新工具
│   ├── 01_logistic_regression.py                   # 訓練 Logistic Regression 模型
│   ├── 02_knn.py                                   # 訓練 KNN 模型
│   ├── 03_rbf_svm.py                               # 訓練 RBF-SVM 模型（含 PCA Pipeline）
│   ├── 04_random_forest.py                         # 訓練 Random Forest 模型
│   ├── 05_boosting.py                              # 訓練 HistGradientBoosting 模型
│   ├── 06_ensemble.py                              # 執行 Voting（Hard/Soft）與 Bagging 集成實驗
│   ├── 07_mlp.py                                   # 訓練 MLP 模型並比較激活函數（ReLU/Sigmoid）與優化器（Adam/SGD）
│   ├── 08_cnn.py                                   # 訓練 CNN 模型（含資料增強與學習曲線繪製）
│   ├── 09_evaluation_and_error_analysis.py         # 全模型比較、CNN 混淆矩陣與 Cat vs. Dog 錯誤分析(要跑完所有訓練模型才能執行)
│   └── part_a4_clustering.py                       # 執行 PCA + K-Means 無監督分群與 t-SNE 視覺化
│
├── PartB/                                           # California Housing 房價迴歸預測
│   ├── data_prep.py                                # 共用房價資料載入、切分與標準化工具
│   ├── 01_train_linear.py                          # 訓練 Linear Regression 模型
│   ├── 02_train_polynomial.py                      # 訓練 Polynomial Regression 模型（測試 degree 1~6）
│   ├── 03_train_ridge.py                           # 訓練 Ridge Regression 模型
│   ├── 04_train_lasso.py                           # 訓練 Lasso Regression 模型
│   ├── 05_train_tree.py                            # 訓練 Decision Tree 迴歸模型
│   ├── 06_train_rf.py                              # 訓練 Random Forest 迴歸模型
│   └── evaluate_all.py                             # 評估比較所有 Part B 模型、選出最佳模型並進行殘差分析(要跑完所有訓練模型才能執行)
│
└── PartC/                                           # 氣候溫度時間序列預測
    ├── 01_gru.py                                    # 訓練 GRU 模型（含特徵工程與多種子集成）
    ├── 02_linear.py                                 # 訓練 Linear Regression 基準模型
    ├── 03_lstm.py                                   # 訓練 LSTM 模型
    └── 04_rnn.py                                    # 訓練 RNN 模型
