# Hypothesis-to-Feature Mapping

每個假說對應的特徵群組、目前的證據等級與結論。給 P5 在 §8.1 逐項回頭驗證用。

**證據等級**：EDA 觀察（Fold 1 訓練部分，2021 年）→ 模型實驗（Proxy Model，三折交叉驗證）。
2025 Holdout 上的最終驗證尚未進行，由 P3／P4／P5 在所有設定鎖定後完成。

數字來源：`P2_01`（EDA）、`P2_03`（實驗）、`results/EDA/tables/feature_group_screening.csv`。
ΔAP 為 tree proxy 相對 Set A 的三折平均變化，方括號為 weekly block bootstrap 的 95% 區間。

| 假說 | 群組與特徵 | 預期方向 | EDA 觀察 | 模型實驗 | 結論 | 在 Set C v1 |
|---|---|---|---|---|---|---|
| **H1** Temporal Persistence：歷史污染濃度提供 16:00 單一讀數以外的資訊 | **G1**：`pm25_lag_1h`、`pm25_lag_6h`、`pm25_lag_24h`、`pm25_lag_48h`、`pm25_mean_6h`、`pm25_mean_24h`、`pm25_mean_72h`、`pm25_max_24h` | 正 | 事件率隨 24 h 平均由 7.3% 升到 87.8%；單特徵 AUC 0.760 → 0.790；扣除季節水準後 ACF 24 h 0.37、72 h 0.19 | 單獨 ΔAP +0.030 [0.018, 0.042]，3/3 折；自 Set C 移除損失 0.013 | **支持** | 是 |
| **H2** Trend & Anomaly：變化量與 anomaly 提供單點濃度沒有的資訊 | **G2**：`pm25_diff_6h`、`pm25_diff_24h`、`pm25_std_24h`、`pm25_anomaly_72h` | **負**（EDA 後修正：同濃度下，低於近期背景者風險較高） | 16–25 μg/m³：下降中 64.1%、上升中 38.1%；anomaly 邊際 ρ = 0.00、控制濃度後 −0.27。兩組的 24 h 平均是 28.7 對 17.1；再控制 24 h 平均後 `pm25_diff_6h` 的 partial ρ 由 −0.24 降到 −0.09 | 單獨 ΔAP +0.023，3/3 折；在 G1 之上無增量 | 有條件的預測資訊，但沒有 G1 以外的明確增量（anomaly 是 G1 特徵的線性組合）。不作因果解釋 | 否 |
| **H3** Meteorological History：過去 24 小時的擴散條件影響隔日風險 | **G3**：`wind_speed_mean_24h`、`rainfall_sum_24h`、`rh_mean_24h`、`temperature_diff_24h`、`calm_wind_ratio_24h` | 雨、濕度、風速為負 | 24 h 內有雨 29.7%、無雨 56.4%；靜風比例 ρ = 0.05 | 單獨 ΔAP +0.004 [−0.002, 0.011]，3/3 折；自 Set C 移除損失 0.002，1/3 折 | **證據偏弱** | 是（依規則保留；可精簡） |
| **H4** Cyclical Encoding：sin/cos 改善模型利用風向的能力 | **G4**：`wind_direction_sin`、`wind_direction_cos`（取代 `wind_direction`） | — | NE 18.8%、NW 66.0%；\|ρ\| 0.207 → 0.268 | tree ±0.000、linear −0.003 | **不支持** | 否（保留原始 `wind_direction`） |
| **H5** Spatial Transport：鄰近與位於上風側的測站提供本站歷史以外的資訊（原始想法是它代表移入的區域性污染；這個物理解釋無法在本研究中驗證） | **G5**：`nearest3_pm25_mean`、`nearest3_pm25_max`、`nearest3_pm25_mean_24h`、`spatial_idw_pm25`、`neighbor_local_pm25_diff` · **G5w**：`wind_aware_upwind_pm25`、`upwind_local_pm25_diff` · **G5s**：`station_latitude`、`station_longitude` | 正 | 16–25 μg/m³：鄰站較低 46.2%、較高 66.7%；緯度 ρ = −0.28 | G5 單獨 +0.017，在 E09 之上 +0.001；G5s +0.0045、G5w +0.0074（在 G1 + G3 之上，皆 3/3 折） | **預測上支持**，形式為 Static Geographic Context（G5s）+ Wind-conditioned Neighbour Information（G5w）。不能據此證明物理傳輸 | G5s、G5w 是；G5 否 |
| **H6** Exceedance Patterns：以 Target 的定義整理的歷史尖峰與超標頻率更貼近 Target | **G6**：`pm25_daytime_max`、`pm25_daytime_mean`、`pm25_exceed_hours_24h`、`pm25_exceed_ratio_72h`、`pm25_peak_to_mean`、`pm25_daytime_exceeded`（`pm25_peak_margin` 不入模型） | 正 | 今天超標 → 72.7%、未超標 → 30.7%；`pm25_daytime_mean` 單特徵 AUC 0.796（最高） | 單獨 ΔAP +0.023，3/3 折；在 E09 之上 −0.003 | 單獨有效，與 G1 重複 | 否（`pm25_daytime_exceeded` 提供給 P4 當 Persistence Baseline） |
| **H7** Cross-pollutant：其他污染物與交互項提供額外辨識能力 | **G7**：`pm25_pm10_ratio`、`pm10_mean_24h`、`co_mean_24h`、`no2_mean_24h`、`o3_mean_24h`、`pm25_x_rh` | 不確定 | 同濃度下低 PM2.5/PM10 比例 59.1%、高比例 46.7%；邊際 ρ = 0.07 | 單獨 ΔAP +0.016，3/3 折；在 E09 之上 +0.005，但精簡時被移除 | 單獨有效，增量不穩定 | 否 |

## 候選擴充的結果

| 群組 | 特徵 | 在 G1 + G3 之上的 ΔAP | 結果 |
|---|---|---|---|
| G1x | `pm25_lag_12h`、`pm25_mean_168h`、`pm25_ewm_24h` | −0.006，0/3 折 | 不採用 |
| G2x | `pm25_slope_6h`、`pm25_slope_12h` | −0.006，0/3 折 | 不採用 |
| G4x | `wind_from_east`、`wind_from_north` | −0.003，1/3 折 | 不採用 |
| G5s | `station_latitude`、`station_longitude` | +0.0045，3/3 折 | 採用 |
| G5w | `wind_aware_upwind_pm25`、`upwind_local_pm25_diff` | 單獨 +0.001；在 G5s 之上 +0.0074，3/3 折 | 採用 |

## 給 P5 的提醒

1. **H2、H6、H7 不在 Set C 裡**，所以最終模型的特徵重要性看不到它們。回顧這些假說時請引用上表的「單獨」與「增量」結果：它們單獨有效，但資訊已經被 G1 涵蓋。
2. **G3 是 Set C 中最弱的一組**。若最終模型的特徵重要性也顯示 G3 接近 0，結論應寫成「H3 在本資料上證據不足」，而不是「氣象不重要」——過去的氣象只是隔日天氣的代理。
3. **方向檢查**：若最終模型用到 `pm25` 與 `pm25_mean_72h`，在固定 `pm25_mean_72h` 時，`pm25` 偏低不代表風險低（H2 的 EDA 發現）。解讀單一特徵的係數或 SHAP 時要注意這種共線造成的方向反轉。
4. **分群**：初步檢查中，Set C 在五個空品區中的四個改善，北部空品區（只有桃園一站，三折合計 622 筆）退步 0.022。請在正式分群分析中確認（`results/EDA/tables/feature_set_slices_preliminary.csv`）。
5. **所有特徵都是預測用的代理變數**。G5w 是「以風向為條件加權的鄰站濃度」，名稱裡的 upwind 只描述計算方式，不能據此宣稱污染傳輸的因果；G7 不能用來推論污染來源。
   H2 中「16:00 接近日低點」是資料上的觀察（全網逐時平均以 16:00 最低），但「午後擴散較好」只是 plausible explanation，沒有經過驗證。
6. **成本**：G1、G3 只需本站既有的逐時資料；G5w 需要同一監測網其他測站的即時資料；G5s 是一次性的靜態查表。只算 Set C 的四個群組約 1 秒以內，全部 12 個群組約數秒（不含讀取逐時 CSV；`results/EDA/tables/feature_generation_timing.csv`、`feature_group_cost.csv`）。
7. **AP 不是 Recall**：Set C 的改善是排序品質與固定門檻下的 Precision；門檻 0.5 下 Recall 是 0.662 → 0.664。
8. **測站座標**：2021–2022 年有 9 站的公告座標與目前不同（最大約 1.8 km）。用舊座標重算，Set C 的 AP 幾乎不變（0.713 對 0.712）；不含座標的 28 欄版本 AP 為 0.702。
