# P3｜主要模型與消融實驗

主要模型是 **HistGradientBoostingClassifier（scikit-learn）**，在 P1 的三折 expanding-window 上調參，用 P2 鎖定的 Set A／B／C（v1）做消融。所有設定只用 2021–2024 年決定，最後才用 2025 年測試一次。
書面初稿（§5.2、§7.2）與給組員的交接在 [docs/report_drafts.md](docs/report_drafts.md)。

## 結果摘要

| | Set A · 原始 13 欄 | Set B · MI 前 6 | **Set C · 自訂 30 欄** |
|---|---|---|---|
| CV AP（3 折平均 ± 標準差） | 0.676 ± 0.024 | 0.668 ± 0.015 | **0.722 ± 0.017** |
| CV ROC-AUC | 0.772 | 0.765 | **0.809** |
| CV Brier（越低越好） | 0.192 | 0.194 | **0.174** |
| 2025 測試 AP [95% CI] | 0.603 [0.531, 0.671] | 0.597 [0.527, 0.662] | **0.626 [0.564, 0.694]** |
| 2025 測試 ROC-AUC | 0.763 | 0.759 | **0.786** |

- **CV：Set C − A = +0.046**，三折都進步（+0.040／+0.044／+0.054），weekly block bootstrap 95% CI [0.030, 0.064]，約為各折標準差的 2 倍。**C − B = +0.054**，CI [0.033, 0.075]。A − B = +0.008，CI 包含 0。
- **2025 測試**：C 仍是三組最高，但 C − A 縮小為 +0.023，CI [−0.008, 0.058] **包含 0**；C − B +0.029，CI [−0.002, 0.064]。2025 的事件率是 31.8%，低於開發期約 40%。
- 調參對每組的提升差不多（A +0.010、B +0.011、C +0.010），所以 C 的優勢不是因為調參不公平。把三組都固定用 C 的超參數，結論相同（C − A +0.050）。
- 從 Set C 拿掉一組的 AP 損失：G1 0.014（CI [0.002, 0.026]）、G5s 0.009、G5w 0.008、G3 0.001（CI 包含 0）。

決策門檻由 Set C 的 CV out-of-fold 機率決定（沒有用 2025）：max-F1 = 0.369、Recall ≥ 0.80 = 0.392。**正式門檻由 P4 決定**，若不同，用保存的機率重算即可，不需要重跑模型。

## 主要模型與調參

| 項目 | 設定 |
|---|---|
| 模型 | `HistGradientBoostingClassifier`，原生處理 NaN，`early_stopping=False`，`random_state=0` |
| 搜尋方式 | 7 個超參數的離散網格，固定 seed 抽 60 組 + P2 的 proxy 設定 = 61 組；A、B、C 用完全相同的 61 組 |
| 選擇規則 | 三折驗證 AP 平均最高 |
| 搜尋範圍 | learning_rate {0.02, 0.03, 0.05, 0.08, 0.12} · max_iter {100, 200, 300, 500, 800} · max_leaf_nodes {7, 15, 31, 63} · max_depth {3, 5, 8, None} · min_samples_leaf {20, 40, 80, 160, 320} · l2_regularization {0, 0.1, 1, 3, 10} · max_features {0.5, 0.75, 1.0} |
| Set C 最終設定 | learning_rate 0.02 · max_iter 200 · max_leaf_nodes 31 · max_depth 8 · min_samples_leaf 320 · l2 3.0 · max_features 0.75 |
| Set A、B 最終設定 | learning_rate 0.03 · max_iter 300 · max_leaf_nodes 15 · max_depth 5 · min_samples_leaf 320 · l2 1.0 · max_features 0.5 |

61 組在 Set C 上的 AP 介於 0.694–0.722，大多數設定差距不大；單一超參數的調參曲線見 `P3_02`。

## 執行方式

在專案根目錄，Python 3.11 以上（本次在 3.13 執行），不需要額外套件：

```sh
python -m pip install -r data/requirements.txt -r EDA/requirements.txt
python -m model.main.run_all          # 全部依序執行，約 10 分鐘
```

也可以分步驟執行：`tune` → `ablation` → `model_family` → `final_test` → `pipeline_figure`（例如 `python -m model.main.tune`）。模型是決定性的，重跑會得到相同數字。

給 P5：最終模型不另存 pickle，用下面這行在約 2 秒內重建同一個模型，做 permutation importance／SHAP／錯誤分析：

```python
from model.main.final_test import fit_final
model, X_train, X_test, y_train, y_test, names = fit_final("C")
```

## 檔案

| 程式 | 內容 |
|---|---|
| [common.py](common.py) | 模型、資料、指標、weekly block bootstrap（與 P2_03 相同的方法） |
| [tune.py](tune.py) | 隨機搜尋（A、B、C）與 Set C 調參曲線 |
| [ablation.py](ablation.py) | A／B／C 消融、固定超參數敏感度、leave-one-group-out、OOF 預測、門檻 |
| [model_family.py](model_family.py) | 選模理由的補充檢查：Logistic Regression、Random Forest、HGB 在 Set C 上的比較 |
| [final_test.py](final_test.py) | 2021–2024 重訓、2025 測試一次、逐筆預測 |
| [pipeline_figure.py](pipeline_figure.py) | 方法流程圖 |

| 輸出（[results/main](../../results/main/)） | 內容 |
|---|---|
| `selected_params.json` | 搜尋範圍、選擇規則、各組最終設定 |
| `thresholds.json` | 由 CV OOF 決定的門檻與 OOF 成績 |
| `tables/tuning_trials.csv`、`tuning_sweeps.csv` | 183 次試驗的逐折 AP；Set C 單參數掃描 |
| `tables/ablation_folds.csv`、`ablation_summary.csv`、`ablation_comparisons.csv` | 消融逐折成績、摘要、成對差異與 bootstrap CI |
| `tables/ablation_operating_points.csv` | 各組在三種門檻下的逐折 Precision／Recall／F1 |
| `tables/model_family_summary.csv` | 模型族比較 |
| `tables/test_metrics_2025.csv`、`test_ablation_2025.csv` | 正式測試成績與 A／B／C 差異 |
| `predictions/cv_oof_predictions.csv` | 2022–2024 每筆的 A／B／C 驗證機率（P4、P5 用） |
| `predictions/test_predictions_2025.csv` | 2025 每筆的實際值、A／B／C 機率、Set C 在三種門檻下的預測、絕對誤差 |
| `figures/P3_01_method_pipeline` | 完整方法流程圖（取代 figR2 的 Model 格） |
| `figures/P3_02_tuning_curves` | Set C 調參曲線 |
| `figures/P3_03_ablation_abc` | A／B／C 消融圖 |

## 避免資料洩漏

- 調參、消融、門檻都只用 2021–2024；2025 只在 `final_test.py` 使用一次，結果沒有回頭影響任何選擇。
- 關閉 HGB 內建 early stopping：它會隨機抽 10% 訓練列當停止集，同一週相鄰日期會跨進去；樹的數量改由時間順序的 CV 決定。
- Set B 的 MI 排名在每折只用該折訓練列（P2 的 `get_fold_data`）。
- 不做補值：HGB 直接處理 NaN，沒有需要在折內 fit 的前處理。改用中位數補值的 AP 是 0.7227，與原生 NaN 的 0.7223 差不多。

**書面**　§5.2 模型選擇與調參、§7.2 特徵消融實驗（A／B／C 部分）
**簡報素材**　主要模型、方法流程、實作挑戰與消融結果

[回模型目錄](../) · [回專案首頁](../../)
