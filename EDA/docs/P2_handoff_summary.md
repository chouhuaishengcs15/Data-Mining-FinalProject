# P2 Handoff Summary

給 P3、P4、P5（以及 P1、W1）的一頁交接。細節在 [EDA/README.md](../README.md) 與三本 Notebook；這裡只放開始工作需要知道的事。

**狀態**：Set C **v1 已鎖定（30 欄），不再更動**。2025 Holdout 仍然封存。

## 1. 怎麼取得特徵

在專案根目錄執行（Python 3.11，`pip install -r data/requirements.txt -r EDA/requirements.txt`）：

```python
from EDA.feature_pipeline import get_fold_data

X_train, X_val, y_train, y_val, feature_names = get_fold_data(fold=1, feature_set="C")
```

| `feature_set` | 欄數 | 內容 | 用途 |
|---|---:|---|---|
| `"A"` | 13 | P1 的原始欄位 | 正式消融的 Set A |
| `"B"` | 6 | 13 個原始欄位中 Mutual Information 前 6 名，每折用訓練列重新排名 | 正式消融的 Set B |
| `"C"` | 30 | Set A + G1（8）+ G3（5）+ G5s（2）+ G5w（2） | 正式消融的 Set C |
| `"B+"` | 6 | 同樣取前 6 名，但候選池含全部衍生特徵 | 補充對照 |
| `"A+G1+G5s+G5w"` | 25 | Set C 去掉 G3 | 精簡方案、成本分析 |
| `"A+G1+G3+G5w"` | 28 | Set C 去掉測站座標 | 不含座標的對照 |
| `["pm25_daytime_exceeded"]` | 1 | 今天白天是否超標 | Persistence Baseline（P4） |

`fold` 可為 `1`、`2`、`3` 或 `"final"`（2021–2024 訓練 → 2025 測試；**方法與決策門檻全部確定後才使用**）。

四件必須知道的事：

1. `X` 以 `row_id` 為索引，用來把逐筆預測對回原始資料。**`row_id` 不是模型輸入。**
2. `X` **保留 NaN**。補值、標準化、任何會從資料學參數的步驟，都要放在各折自己的 pipeline 裡、只用訓練列 fit。
   Set C 中 `wind_aware_upwind_pm25` 與 `upwind_local_pm25_diff` 約有 8% 是 NaN（當時的風向下沒有位於上風側的測站），這是有意義的缺值。
3. Set B 每次呼叫都只用該折訓練列重新排名，各折選到的欄位不同（Fold 1：`pm25`、`pm10`、`o3`、`wind_direction`、`rh`、`month`；
   Fold 2 把 `rh` 換成 `so2`；Fold 3 再把 `month` 換成 `temperature`）。排名是 10 個固定 seed 的平均，完全可重現。
4. Set C 鎖定在 `feature_pipeline.py` 的 `SET_C_VERSION = "v1"`。如果之後一定要改，請改版本號並通知所有人，不同版本的結果不能混用。

## 2. 實際數值

以下全部是 **Proxy Model**（固定超參數的 `HistGradientBoostingClassifier` 與 `LogisticRegression`）在 P1 三折上的結果，只用來篩選特徵。
**報告的正式數字請以 P3、P4 的實驗為準。** 來源：`P2_03_Feature_Group_Ablation.ipynb`、`results/EDA/tables/`。

| 特徵組 | 欄數 | Tree proxy AP（平均 ± 標準差） | Linear proxy AP |
|---|---:|---|---|
| Set A | 13 | 0.667 ± 0.011 | 0.660 ± 0.023 |
| Set B | 6 | 0.657 ± 0.009 | 0.656 ± 0.023 |
| Set B+ | 6 | 0.669 ± 0.023 | 0.683 ± 0.032 |
| **Set C v1** | 30 | **0.712 ± 0.012** | **0.714 ± 0.027** |
| Set C 去掉 G3（精簡） | 25 | 0.711 ± 0.012 | 0.712 ± 0.027 |
| Set C 去掉測站座標 | 28 | 0.702 ± 0.015 | 0.709 ± 0.031 |

- **Set C − Set A**：+0.046，三折分別 +0.046／+0.047／+0.044。Weekly block bootstrap 的 95% 區間 [0.030, 0.063]；
  區塊改成 3 天或 14 天，區間下界仍是 0.030–0.031。
- **Set C − Set B**：+0.056，區間 [0.038, 0.075]。**Set C − Set B+**：+0.043，區間 [0.026, 0.061]。
- **從 Set C 移除一組的 AP 損失**：G1 0.013、G5s 0.011、G5w 0.007、G3 0.002。
- **AP 的改善不等於 Recall 的提高**。事前固定的門檻 0.5 下：

  | | Precision | Recall | F1 |
  |---|---|---|---|
  | Set A | 0.614 | 0.662 | 0.637 |
  | Set C | 0.666 | 0.664 | 0.665 |

  Recall 幾乎沒有變，改善的是 Precision。在相同的 Recall 下 Set C 的 Precision 較高（Recall ≥ 0.8 時 0.567 → 0.606），
  所以若要提高 Recall，需要另外選門檻。這些是驗證資料上的描述，不是建議的門檻。

Average Precision 用的是 `sklearn.metrics.average_precision_score`。它和梯形法的 PR-AUC 是不同的算法，報告中請不要混稱。

## 3. 限制

- **Selection Bias**：Set C 是看著三折的驗證成績選出來的；G5s（測站座標）是第一輪結果出來之後才加入的候選。
  「只用前兩折重做選擇」得到同一組（Retrospective Temporal Selection Stability Check），但那是回溯性的穩定性檢查，不是獨立驗證。
  獨立的證據只能來自所有設定鎖定後的 2025 Holdout。
- **0.003 是工程上的篩選門檻**，不是統計顯著性的判準。Bootstrap 是探索性的，沒有校正多重比較。
- **Proxy Model 沒有調參**，這裡的差距不保證主要模型調參後仍然相同。
- **觀察性證據**：所有結論都是預測上的關聯。G5w 的改善不能證明污染的物理傳輸；H2 的現象不能解釋為因果。
- **測站座標的年份**：座標快照與 2023-03 之後的官方資料一致。2021–2022 年有 9 站的公告座標不同（桃園約 1 km、臺南約 1.8 km，其餘在 230 m 以內），
  無法確認是遷站還是資料更正。用 2020-12 的舊座標重算，Set C 的 AP 是 0.713（原 0.712），結論不受影響。紀錄在 `EDA/metadata/station_coordinate_history.csv`。
- **鄰站只取自本研究的 20 站**，不是環境部的全部測站。
- **30.5 μg/m³ 與 1 m/s** 都是本研究的操作性門檻，不是官方 AQI 或法規標準。
- **2025 Holdout** 沒有用於開發階段的 EDA、Feature Selection、Hyperparameter Tuning、Threshold Tuning 或模型成效評估。
  2025 年的資料只在完整性檢查中被讀取過（P1 的 `data.check_data` 與 P2 的兩項測試），沒有檢視標籤統計。

## 4. 給各角色

**P3（主要模型、§5.2、§7.2）**

- 正式消融用 `"A"`、`"B"`、`"C"`。Set B 的定義是「原始 13 欄的 Top-6」；`"B+"` 只是補充對照。**這一點請和 P2 確認後再開始。**
- 模型要能處理 NaN，或在每折內補值。
- 流程圖 `results/EDA/figures/figR2_pipeline.pdf` 的 Model 那一格請換成實際採用的模型。

**P4（Baseline、評估、§6.2、§7.1）**

- Persistence Baseline：`get_fold_data(fold, ["pm25_daytime_exceeded"])`。約 2.6% 為 NaN（當天白天有效觀測不足 8 筆），需要決定這些樣本怎麼處理。
  在 2021 年的訓練資料上，「明天 = 今天」的準確率是 71.0%。
- 訂決策門檻時請注意上面的 Precision／Recall 數字：目前的改善不會自動變成更高的 Recall。

**P5（§8.1、§8.2、§7.2 的分群與成本）**

需要在最終模型與 2025 Holdout 上回頭驗證的假說：

| 假說 | Set C 中的特徵 | 預期 | 目前的證據（Proxy、三折） |
|---|---|---|---|
| H1 Temporal Persistence | G1：`pm25_lag_{1,6,24,48}h`、`pm25_mean_{6,24,72}h`、`pm25_max_24h` | 正向；這一組合起來最重要 | 移除後 AP −0.013，3／3 折 |
| H3 Meteorological History | G3：`wind_speed_mean_24h`、`rainfall_sum_24h`、`rh_mean_24h`、`temperature_diff_24h`、`calm_wind_ratio_24h` | 雨量、濕度為負；整體效果小 | 移除後 AP −0.002，1／3 折（證據偏弱） |
| H5 Static Geographic Context | G5s：`station_latitude`、`station_longitude` | 越北風險越低 | 移除後 AP −0.011，3／3 折 |
| H5 Wind-conditioned Neighbour Information | G5w：`wind_aware_upwind_pm25`、`upwind_local_pm25_diff` | 正向 | 移除後 AP −0.007，3／3 折 |

不在 Set C 裡、但報告需要交代的假說（最終模型的特徵重要性看不到它們，請引用 `P2_03` 的篩選結果）：

- **H2 趨勢與 anomaly**：同濃度下有條件的預測資訊（方向為負），但沒有 G1 以外的明確增量。單獨加到 Set A：+0.023。
- **H6 歷史超標型態**：單獨 +0.023；加在 G1–G4 之上 −0.003。
- **H7 跨污染物**：單獨 +0.016；增量不穩定。
- **H4 風向 sin／cos**：沒有效果（tree ±0.000、linear −0.003），是負面結果。

另外請確認：

- 分群：初步檢查中 Set C 在五個空品區的四個改善，北部空品區（只有桃園一站，三折合計 622 筆）退步 0.022。
- 方向反轉：`pm25` 與各種歷史平均高度相關，解讀單一特徵的係數或 SHAP 時，固定歷史平均後 `pm25` 偏低不代表風險低。
- 成本：G1、G3 只需本站既有資料；G5w 需要同一監測網其他測站的即時資料；G5s 是一次性的靜態查表。
  只算 Set C 的四個群組約 1 秒以內（不含讀取逐時 CSV；計時範圍見 `results/EDA/tables/feature_generation_timing.csv`）。

**P1（資料）**

- 官方資料中，桃園、臺南、前金的測站地址在 2018–2024 年間改變過，公告座標在研究期間內也有變動。如果這些站實際遷過站，
  該站的時間序列可能有不連續。P2 無法由 metadata 判定，請評估是否需要在 §3 或限制中說明。

**W1（Related Work、References）**

- 文獻查核結果在 `EDA/docs/literature_to_feature_mapping.md`。**沒有確認過的內容不要引用**：Paraschiv et al. (2026) 只讀到摘要，
  Tran et al. (2023) 與 Jairi et al. (2026) 的期刊全文被擋，需要有人在瀏覽器讀過全文才能引用其特徵設計。

## 5. 三項主要研究成果

| | 一句話 | 數字 | 圖 |
|---|---|---|---|
| **F1** | 單一時間點的濃度不夠，歷史污染特徵提供額外的預測資訊 | 單特徵 ROC-AUC：16:00 讀數 0.760，白天平均 0.796；加入 G1 後 AP +0.030（區間 [0.018, 0.042]，3／3 折） | `figR1_eda_main` (a)(c)、`fig15` |
| **F2** | 同樣的 16:00 濃度下，下降組的隔日事件率高於上升組，而這個差異和近期的污染水準有關 | 16–25 μg/m³：下降 64.1%、上升 38.1%；兩組的 24 h 平均是 28.7 對 17.1；控制 24 h 平均後趨勢的 partial ρ 由 −0.24 降到 −0.09 | `figR1_eda_main` (b)、`fig08` |
| **F3** | 時間與空間特徵互補；多個歷史污染群組彼此高度冗餘 | G1、G2、G6、G7 單獨 +0.016 到 +0.030，七組全加只有 +0.036；在 G1 + G3 之上，G5s +0.0045、G5w +0.0074；Set C 0.712 對 Set A 0.667 | `fig15`、`fig16`、`figR4` |
