# §4 與 §5.1 書面初稿、簡報文字

給 W1／I1 整合用的初稿。所有數字都可以在註明的 Notebook 輸出或結果 CSV 中找到；引用前請對照最新版本的 Notebook。
英文段落是照 ACL 短文的篇幅寫的，可直接貼進範本再刪減。

數字來源：

- §4：`EDA/P2_01_EDA_and_Hypotheses.ipynb`（只用 Fold 1 訓練部分）、`results/EDA/tables/eda_*.csv`
- §5.1：`EDA/P2_02_Feature_Engineering.ipynb`、`EDA/features/feature_manifest.csv`
- 消融結果（供 §7.2、§8.1 參考）：`EDA/P2_03_Feature_Group_Ablation.ipynb`、`results/EDA/tables/`

撰寫時請遵守的四個用語規則（GPT Review #1）：

1. 這些都是**預測上的關聯**，不是因果。機制說明（午後擴散、區域性移入）只能寫成 plausible explanation。
2. **AP 的改善不等於 Recall 的提高**。固定門檻 0.5 下 Recall 幾乎沒變，改善的是 Precision。
3. 2025 Holdout 的敘述請用：*was not used for exploratory analysis, feature selection, hyperparameter tuning, threshold tuning or performance evaluation during development*。不要寫「從未載入」。
4. 沒有讀過全文的文獻不引用其特徵設計。

---

## 三項主要研究成果（報告與簡報的主軸）

### F1 · 單一時間點的濃度不夠，歷史污染特徵提供額外的預測資訊

- **數字**：單特徵 ROC-AUC，16:00 讀數 0.760，白天（08–16 時）平均 0.796；61 個候選中 MI 前 10 名全是衍生特徵。
  把 G1（lag 與 rolling 統計）加到 Set A：AP +0.030（95% 區間 [0.018, 0.042]，3／3 折）。
- **圖**：`figR1_eda_main` 的 (a)、(c)；`fig15_feature_group_screening`
- **假說**：H1（EDA 觀察 + Proxy 模型實驗）
- **論文段落**：The single 16:00 reading already separates the classes (ROC-AUC 0.760), but summaries of the recent history do better: the 08:00–16:00 mean reaches 0.796, and the ten candidates with the highest mutual information are all engineered. Adding lags and rolling statistics of PM2.5 (G1) to the raw inputs raises cross-validated average precision by 0.030 (95% interval [0.018, 0.042]) in all three folds.
- **簡報文字**：只看下午 4 點：AUC 0.760 → 看一整個白天：0.796。加入歷史濃度特徵，AP +0.030，三折都進步。

### F2 · 同樣的 16:00 濃度下，下降組的隔日事件率高於上升組，而這個差異和近期的污染水準有關

- **數字**：16–25 μg/m³ 這一層，過去 6 小時下降超過 5 的站日事件率 64.1%，上升超過 5 的 38.1%。
  兩組的 16:00 濃度相同（約 20），但過去 24 小時平均是 28.7 對 17.1。控制 16:00 濃度後趨勢的 partial Spearman 是 −0.24；
  再控制 24 小時平均後降到 −0.09。全網逐時平均以 16:00 最低（22.5 μg/m³，08:00 為 26.7）。
- **圖**：`figR1_eda_main` 的 (b)；`fig08_h2_trend_anomaly`
- **假說**：H2（EDA 觀察）。模型實驗：G2 單獨 +0.023，但在 G1 之上沒有明確增量。
- **論文段落**：At the same 16:00 concentration (16–25 μg/m³), station-days whose PM2.5 fell by more than 5 μg/m³ over the last six hours had a higher next-day event rate than those where it rose (64.1% vs. 38.1%). The two groups differ in their recent history rather than in the last reading: their 24-hour means are 28.7 and 17.1 μg/m³. Controlling for the 16:00 level, the partial rank correlation of the 6-hour change with the target is −0.24; controlling for the 24-hour mean as well, it shrinks to −0.09. In the design data 16:00 is the hour with the lowest network-mean PM2.5, so a single reading at the cutoff understates the recent level; afternoon dispersion is a plausible explanation that we did not test.
- **簡報文字**：同樣是 16–25 μg/m³：正在下降 → 64% 隔天超標；正在上升 → 38%。差別在最近 24 小時的平均：28.7 對 17.1。

### F3 · 時間與空間特徵互補；多個歷史污染群組彼此高度冗餘

- **數字**：G1、G2、G6、G7 單獨加到 Set A 各有 +0.016 到 +0.030，但七個群組全加只有 +0.036。
  在 G1 + G3 之上，靜態地理位置（G5s）+0.0045、以風向為條件的鄰站資訊（G5w）再 +0.0074，皆 3／3 折。
  Set C（30 欄）AP 0.712，Set A 0.667，Set B 0.657。從 Set C 移除一組的損失：G1 0.013、G5s 0.011、G5w 0.007、G3 0.002。
- **圖**：`fig15_feature_group_screening`、`fig16_leave_one_group_out`、`figR4_set_abc_ablation`
- **假說**：H1、H5（支持）；H2、H6、H7（單獨有效但冗餘）；H3（偏弱）；H4（不支持）
- **論文段落**：Feature groups built from recent PM2.5 are close substitutes: G1, G2, G6 and G7 each add 0.016–0.030 to Set A, yet all seven groups together add only 0.036. What remains complementary is information from a different source. On top of the temporal and weather groups, the station's coordinates add 0.0045 and wind-conditioned neighbour PM2.5 a further 0.0074, in all three folds. These are predictive gains and do not demonstrate physical transport.
- **簡報文字**：同一種資訊寫七次不會變成七倍。真正互補的是不同來源：時間 × 空間。

---

## §4 Exploratory Feature Analysis（英文初稿）

**4 Exploratory Feature Analysis**

All exploration uses the training portion of fold 1 only (target days in 2021; n = 4,090; 52.9% positive). The validation years were not inspected, and the 2025 holdout was not used for exploratory analysis or feature selection.

**Target versus candidate features.** The next-day event rate rises steadily with today's 08:00–16:00 PM2.5 maximum, from under 10% below 15 μg/m³ to 79% above 40 μg/m³ (Figure 1a). The single 16:00 reading in the raw inputs already separates the classes (ROC-AUC 0.760, Spearman ρ = 0.45), but multi-hour summaries do better: the daytime mean reaches 0.796.

**The 16:00 reading is ambiguous on its own.** At the same 16:00 concentration, station-days that sit more than 5 μg/m³ *below* their own 72-hour mean are at higher risk than those above it (65.9% vs. 35.9% in the 16–25 μg/m³ band; Figure 1b). The 72-hour anomaly has no marginal association with the target (ρ = 0.00) but ρ = −0.27 once the 16:00 level is controlled for. The difference reflects the recent pollution level: within that band, station-days with a falling reading have a 24-hour mean of 28.7 μg/m³ against 17.1 for a rising one, and 16:00 is the hour with the lowest network-mean PM2.5 in the design data.

**Association and redundancy.** Ranked by mutual information (MI), the raw columns are led by PM2.5 (0.108), PM10, month, wind direction, O3 and relative humidity; these six form Set B in fold 1. PM2.5 and PM10 are redundant (ρ = 0.80), as are NO2 and CO (0.66); the largest VIF is 3.0. Among all 61 candidates, the ten highest-MI features are engineered (Figure 1c), yet eight pairs exceed |ρ| = 0.95, so ranking by MI alone would select near-duplicates.

**Confounding.** Event rates range from 22% to 74% across stations and from 27.5% (October) to 75% (March) across months. After removing station-by-month means, the daytime mean is still associated with the target (ρ = 0.29), whereas a 168-hour mean falls from 0.47 to 0.09, i.e. it mostly encodes place and season.

**Hypotheses.** H1: recent PM2.5 history adds information beyond the 16:00 reading. H2: trend and anomaly carry information at a fixed level (expected sign: negative). H3: the last 24 hours of weather modulate the risk. H4: a cyclical encoding of wind direction helps. H5: neighbouring stations and the station's location add information. H6: exceedance history matches the target better than averages. H7: other pollutants add information. §7.2 tests them and §8.1 revisits them.

> **Figure 1.** Exploratory evidence from the fold-1 training portion (2021 target days, n = 4,090). (a) Next-day event rate by today's 08:00–16:00 PM2.5 maximum. (b) Event rate at the same 16:00 concentration, split by the reading's difference from its own 72-hour mean. (c) Mutual information with the event for the top 12 candidates; the dashed line is the raw 16:00 PM2.5.
> 檔案：`results/EDA/figures/figR1_eda_main.pdf`

可視篇幅刪減的句子：Confounding 段的第二句；Association 段的 VIF。

### §4 中文重點（對照用）

1. 只用 Fold 1 訓練部分（2021 年，4,090 筆，正類 52.9%）。
2. 隔日事件率隨今天白天最大值上升：15 以下不到 10%，40 以上 79%。
3. 同樣的 16:00 濃度下，低於自己 72 小時平均的站日風險較高（65.9% 對 35.9%）；anomaly 的邊際相關為 0，控制濃度後為 −0.27。
   差異和近期的污染水準有關（24 小時平均 28.7 對 17.1）；16:00 是全網逐時平均最低的小時。
4. 原始欄位 MI 前六：PM2.5、PM10、月份、風向、O3、相對濕度。PM2.5 與 PM10 的 ρ = 0.80。
5. 61 個候選中 MI 前十名都是衍生特徵，但有 8 組 |ρ| ≥ 0.95 的近重複配對。
6. 站別（22%–74%）與月份（27.5%–75%）是最大的干擾因素；扣除後白天平均仍有 ρ = 0.29。

---

## §5.1 Pipeline & Feature Engineering（英文初稿）

**5.1 Pipeline and Feature Engineering**

Figure 2 shows the pipeline. Every engineered feature of a sample is computed from hourly observations with a timestamp no later than 16:00 on the prediction day D, two hours before the warning is issued. The hourly table is pivoted to a gap-free time-by-station grid, so each station is processed in its own column with backward shifts and right-aligned windows only. A window statistic needs at least 75% valid hours, otherwise it stays missing; no value is back-filled and no sample is dropped. Imputation, scaling and top-k selection are fitted inside each training fold. Unit tests replace every observation after the cutoff with noise and confirm that no feature changes.

We designed seven feature groups, one per hypothesis, and kept those with measurable incremental value (§7.2):

| Group | Type | Features | Rationale |
|---|---|---|---|
| G1 (H1) | Aggregates | PM2.5 lags of 1, 6, 24 and 48 h; means over 6, 24 and 72 h; 24-h maximum | PM2.5 keeps a short-term memory of two to three days (§4); averages are steadier than one reading |
| G3 (H3) | Aggregates | 24-h mean wind speed, rainfall sum, mean relative humidity, temperature change, share of hours below 1 m/s | The last day's dispersion conditions; rain in the last 24 h halves the event rate |
| G5s (H5) | Domain-derived | Station latitude and longitude (static geographic context) | No raw column identifies the station, while event rates differ threefold between stations |
| G5w (H5) | Domain-derived | PM2.5 of the other stations weighted by max(0, cos(bearing − wind direction)) / distance, and its difference from the local value (wind-conditioned neighbour information) | What stations on the upwind side are measuring now; a predictive proxy, not evidence of transport |

Set C is Set A plus these four groups (30 features). Trend and anomaly (G2), exceedance history (G6) and cross-pollutant features (G7) each improved on Set A but added nothing once G1 was present; replacing wind direction by its sine and cosine (G4) had no effect. The 30.5 μg/m³ threshold and the 1 m/s calm-wind threshold are operational definitions of this study, not official standards.

> **Figure 2.** Pipeline. Each stage lists its output, which is the next stage's input. Feature engineering (highlighted) reads only hourly observations up to 16:00 on the prediction day D; every data-driven step is fitted inside each training fold.
> 檔案：`results/EDA/figures/figR2_pipeline.pdf`（Model 那一格請 P3 換成實際採用的模型）

---

## 供 §7.2 與 §8.1 引用的數字（Proxy Model，非正式結果）

`P2_03` 用兩個超參數固定的 Proxy Model 篩選特徵。**正式的 A／B／C 消融請以 P3 的主要模型為準**；以下數字可作為 P2 選擇 Set C 的依據，或與 P3 的結果互相對照。

| 特徵組 | 欄數 | Tree proxy AP（三折平均 ± 標準差） | Linear proxy AP |
|---|---:|---|---|
| Set A | 13 | 0.667 ± 0.011 | 0.660 ± 0.023 |
| Set B（Top-6 MI） | 6 | 0.657 ± 0.009 | 0.656 ± 0.023 |
| Set B+（Top-6 MI，候選池含衍生特徵） | 6 | 0.669 ± 0.023 | 0.683 ± 0.032 |
| Set C v1 | 30 | **0.712 ± 0.012** | **0.714 ± 0.027** |
| Set C 去掉 G3（精簡，25 欄） | 25 | 0.711 ± 0.012 | 0.712 ± 0.027 |
| Set C 去掉測站座標（28 欄） | 28 | 0.702 ± 0.015 | 0.709 ± 0.031 |

- Set C − Set A：+0.046（三折 +0.046／+0.047／+0.044；weekly block bootstrap 95% 區間 [0.030, 0.063]；3 天與 14 天區塊的下界分別為 0.031、0.030）。
- Set C − Set B：+0.056（[0.038, 0.075]）。Set C − Set B+：+0.043（[0.026, 0.061]）。
- 從 Set C 移除一組的 AP 損失：G1 0.013、G5s 0.011、G5w 0.007、G3 0.002。
- 固定門檻 0.5：Precision 0.614 → 0.666，Recall 0.662 → 0.664，F1 0.637 → 0.665。**Recall 沒有提高。**
  在相同的 Recall 下 Set C 的 Precision 較高（Recall ≥ 0.8：0.567 → 0.606）。
- Retrospective Temporal Selection Stability Check：只用前兩折重做選擇得到同一組 Set C，它在 2024 年的 AP 為 0.699（Set A 0.655、Set B 0.649）。
  候選清單是看過三折結果後才定的，所以這**不是**獨立驗證。
- 測站座標改用 2020-12 的官方公告值重算：Set C 的 AP 為 0.713（原 0.712）。

---

## 簡報用精簡文字

**投影片「Data & key insight」**（F2）

- 只看下午 4 點的 PM2.5，會把兩種完全不同的日子混在一起
- 同樣是 16–25 μg/m³：正在下降 → 64% 隔天超標；正在上升 → 38%
- 差別在最近 24 小時的平均：28.7 對 17.1

**投影片「Method：features」**（F1）

- 7 個假說 → 7 組特徵，全部只用前一天 16:00 以前的觀測
- 保留有增量貢獻的 4 組：歷史濃度、24 小時氣象、測站位置、以風向為條件的鄰站濃度
- 25 項測試：把 16:00 之後的資料換成亂數，特徵不變

**投影片「Ablation」**（F3）

- Set A 0.667 → Set C 0.712（Average Precision，三折都進步）
- 只照相關性挑前 6 欄（Set B）反而比不挑還差：0.657
- 歷史濃度的各種寫法互相替代；互補的是時間與空間

**講稿備忘**

- 30.5 是本研究的單小時門檻，不是 AQI。
- 0.712 是特徵篩選用的 Proxy Model 成績，正式數字以 P3／P4 為準。
- 改善的是排序品質與誤報率；固定門檻下 Recall 沒有提高。
- 「下午 4 點是低點」是資料上看到的；「因為午後擴散好」只是合理的推測。
- sin/cos 風向編碼是沒有效果的假說（H4），可以當作「誠實報告負面結果」的例子。
