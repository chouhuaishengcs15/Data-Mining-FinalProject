# P2｜EDA 與特徵工程

這裡放探索式資料分析、研究假說、特徵產生程式與三組特徵（Set A／B／C）。圖表與結果表在 [results/EDA](../results/EDA/)。

**目前狀態**：Set C **v1 已鎖定**（30 欄），不再更動。P3、P4 可以直接用下面的介面取得任一折的訓練與驗證矩陣。
一頁版的交接說明在 [docs/P2_handoff_summary.md](docs/P2_handoff_summary.md)。

## 給 P3／P4：一行取得特徵

在專案根目錄，用 Python 3.11 安裝 `python -m pip install -r data/requirements.txt -r EDA/requirements.txt`。

```python
from EDA.feature_pipeline import get_fold_data

X_train, X_val, y_train, y_val, feature_names = get_fold_data(fold=1, feature_set="C")
print(X_train.shape, X_val.shape)   # (4090, 30) (4101, 30)
```

| 參數 | 可用的值 |
|---|---|
| `fold` | `1`、`2`、`3`（P1 的 expanding window）或 `"final"`（2021–2024 訓練 → 2025 測試） |
| `feature_set` | `"A"` 原始 13 欄 · `"B"` 逐折 Top-6 · `"C"` 自訂特徵 · `"A+G1+G5s+G5w"` 這類群組組合 · 或直接給欄位名稱清單 |

使用時請注意：

- `X` 以 `row_id` 為索引，方便把逐筆預測對回原始資料；**`row_id` 不是模型輸入**。
- `X` **保留 NaN**。補值、標準化請放在各折自己的 pipeline 內，只用訓練列 fit。Set C 的 `wind_aware_upwind_pm25` 有約 8% 缺值（上風處沒有測站）。
- Set B 每次呼叫都只用該折訓練列重新排名，所以各折選到的欄位不同（見 [各折排名](../results/EDA/tables/set_b_topk_ranking.csv)）。
- 對照用的版本：`"A+G1+G5s+G5w"`（去掉 G3 的 25 欄精簡版）、`"A+G1+G3+G5w"`（不含測站座標的 28 欄）、`"B+"`（Top-6 的候選池含衍生特徵）。正式消融請用 `"A"`、`"B"`、`"C"`。
- `fold="final"` 會讀到 2025 年資料，方法與決策門檻確定後才使用。
- `pm25_daytime_exceeded`（今天白天是否超標）不在 Set C 裡，但在特徵表中，可用 `get_fold_data(fold, ["pm25_daytime_exceeded"])` 取得，作為 Persistence Baseline。

## 三組特徵

| 組別 | 欄數 | 內容 | 驗證 AP（Proxy，三折平均 ± 標準差） |
|---|---:|---|---|
| A｜原始特徵 | 13 | P1 的 `SET_A`：16:00 的 11 個觀測值、月份、星期 | 0.667 ± 0.011 |
| B｜Top-k | 6 | 從 13 欄中依 Mutual Information 取前 6（k = 6，約保留一半）。每折只用訓練列：Median Imputation → MI（10 個固定 seed 平均）→ 取前 6 | 0.657 ± 0.009 |
| C｜自訂特徵 v1 | 30 | Set A + G1 時間持續性（8）+ G3 氣象歷史（5）+ G5s 靜態地理位置（2）+ G5w 以風向為條件的鄰站資訊（2） | **0.712 ± 0.012** |

AP 為 `HistGradientBoostingClassifier` 固定超參數下的 Average Precision，只用來篩選特徵；正式結果以 P3／P4 為準。
Set C 相對 Set A 三折分別 +0.046、+0.047、+0.044，weekly block bootstrap 95% 區間 [0.030, 0.063]（區塊改為 3 或 14 天結論相同）。
**AP 的改善不等於 Recall 的提高**：固定門檻 0.5 下，Recall 是 0.662 → 0.664，改善的是 Precision（0.614 → 0.666）。

Set C 的內容鎖定在 [feature_pipeline.py](feature_pipeline.py) 的 `SET_C_VERSION`、`SET_C_GROUPS`、`SET_C_EXCLUDE`。**若要更動，請改版本號並通知 P3／P4**，避免不同版本的結果混用。
每個特徵的定義、單位、時間窗、對應假說與取得成本見 [feature_manifest.csv](features/feature_manifest.csv)。

## 研究假說與結論

| 假說 | 特徵群組 | EDA 觀察（2021 年訓練資料） | 消融實驗（三折） | Set C |
|---|---|---|---|---|
| H1 歷史濃度提供額外資訊 | G1 lag、rolling | 事件率隨 24 小時平均由 7% 升到 88% | 單獨 +0.030，支持 | 保留 |
| H2 趨勢與 anomaly | G2 | 同濃度下，正在下降的站日風險較高；差異大部分可由近期污染水準解釋 | 單獨 +0.023；沒有 G1 以外的明確增量 | 不放 |
| H3 氣象歷史 | G3 | 24 小時內有雨 30%、無雨 56% | 單獨 +0.004，證據偏弱 | 保留（可精簡） |
| H4 風向週期編碼 | G4 sin/cos | 事件率隨風向非單調變化 | ±0.000，不支持 | 不放 |
| H5 空間資訊 | G5、G5s、G5w | 同濃度下鄰站較高者風險較高 | 靜態地理位置 +0.0045、以風向為條件的鄰站資訊 +0.0074；預測上支持，不能證明物理傳輸 | 保留 G5s、G5w |
| H6 歷史超標型態 | G6 | 今天超標 → 隔天 73%，未超標 → 31% | 單獨 +0.023，但與 G1 重複 | 不放 |
| H7 跨污染物 | G7 | 邊際關聯弱 | 單獨 +0.016，增量不穩定 | 不放 |

## 檔案

| 檔案 | 內容 |
|---|---|
| [P2_01_EDA_and_Hypotheses.ipynb](P2_01_EDA_and_Hypotheses.ipynb) | 探索分析與假說。只用 Fold 1 訓練部分（2021 年，4,090 筆） |
| [P2_02_Feature_Engineering.ipynb](P2_02_Feature_Engineering.ipynb) | 每個特徵的數學定義、一筆樣本的完整手算、特徵表、Set A／B／C、Leakage 測試 |
| [P2_03_Feature_Group_Ablation.ipynb](P2_03_Feature_Group_Ablation.ipynb) | 特徵群組消融（E00–E12）、block bootstrap、Set C 的選擇規則與結果、回溯性的選擇穩定性檢查、座標年份敏感度 |
| [feature_pipeline.py](feature_pipeline.py) | 所有特徵邏輯的唯一來源；Notebook 與 P3／P4 都呼叫它 |
| [tests/test_feature_pipeline.py](tests/test_feature_pipeline.py) | Leakage 與正確性測試（25 項） |
| [features/feature_table_dev.csv](features/feature_table_dev.csv) | 開發資料特徵表：16,499 列，`row_id` + Set A + 全部衍生特徵，不含 `target` |
| [features/feature_manifest.csv](features/feature_manifest.csv) | 特徵清單：群組、假說、定義、單位、成本、所屬特徵組 |
| [metadata/station_metadata.csv](metadata/station_metadata.csv) | 環境部 [AQX_P_07](https://data.moenv.gov.tw/dataset/detail/AQX_P_07) 測站基本資料快照（2026-12-21 取得，20 站） |
| [metadata/station_coordinate_history.csv](metadata/station_coordinate_history.csv) | 2018–2026 年 11 個時間點的官方公告座標（取自 Internet Archive 保存的環境部資料），用來檢查座標快照的適用期間 |
| [docs/](docs/) | 交接摘要、文獻對照、假說與特徵對照、§4 與 §5.1 初稿 |

## 重現方式

在專案根目錄執行。三本 Notebook 都可以 Restart Kernel & Run All；`P2_03` 約需 3 分鐘。

```sh
python -m pytest EDA/tests -q
jupyter nbconvert --to notebook --execute --inplace EDA/P2_01_EDA_and_Hypotheses.ipynb
jupyter nbconvert --to notebook --execute --inplace EDA/P2_02_Feature_Engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace EDA/P2_03_Feature_Group_Ablation.ipynb
```

## 避免資料洩漏的做法

- 所有衍生特徵只使用 `timestamp ≤ feature_cutoff`（預測日 16:00）的逐時觀測；逐站計算，使用全年逐時時間軸。
- 不使用 centered rolling、backward fill、隔日氣象或任何目標日的觀測。
- Rolling 統計量要求窗內至少 75% 有效小時，不足則為 NaN；不因缺值刪除樣本，列數與 `row_id` 順序和 P1 完全相同。
- Set B 的排名、補值、標準化只在當折訓練列 fit。
- EDA 只用 Fold 1 訓練部分。2025 Holdout 沒有用於開發階段的 EDA、Feature Selection、Hyperparameter Tuning、Threshold Tuning 或模型成效評估；
  2025 年的資料只在完整性檢查中被讀取過（P1 的 `data.check_data` 與 P2 的兩項測試），沒有檢視標籤統計。

**書面**　§4 探索式特徵分析、§5.1 特徵工程（初稿在 [docs/report_drafts.md](docs/report_drafts.md)）  
**簡報素材**　資料探索、重要發現、研究假說與特徵設計（圖在 [results/EDA/figures](../results/EDA/figures/)）

[回專案首頁](../)
