# 實驗結果與圖表

這裡放可以直接引用的結果、表格和圖片。產生結果的程式放在各自的工作資料夾。I1 依據這裡的原始數字核對書面報告與簡報。

## 結果索引

有成果後可把「待補」改成檔案連結。請標明資料版本、方法、特徵組別及使用的是交叉驗證還是正式測試。

| 來源 | 內容 | 檔案 |
| --- | --- | --- |
| [P1](../data/) | 資料摘要與切分統計 | 待補 |
| [P2](../EDA/) | 探索圖表、特徵關聯、各折特徵清單（EDA 只用 Fold 1 訓練部分；消融為三折交叉驗證的 Proxy Model 結果） | [圖表](EDA/figures/) · [結果表](EDA/tables/) · [各折 Set B 排名](EDA/tables/set_b_topk_ranking.csv) · [特徵群組消融](EDA/tables/feature_group_screening.csv) |
| [P3](../model/main/) | 方法流程圖、主要模型調參與 A／B／C 消融結果（CV 2022–2024；正式測試 2025） | [圖表](main/figures/) · [結果表](main/tables/) · [選定設定](main/selected_params.json) · [門檻](main/thresholds.json) |
| [P3](../model/main/) | 主要模型逐筆預測 | [CV out-of-fold](main/predictions/cv_oof_predictions.csv) · [2025 測試](main/predictions/test_predictions_2025.csv) |
| [P4](../model/baselines/) | 資料版本為 P1 2021–2025 站日資料與共用切分（`b536f0a`）。比較持續性規則（今日白天超標狀態）、Logistic Regression（16:00 PM2.5 單欄）、Random Forest（Set A，13 欄）與 HistGradientBoosting（Set C v1，30 欄）。2022–2024 為三折交叉驗證，2025 為封存正式測試。 | [CV 逐筆預測](baselines/predictions/cv_oof_predictions.csv) · [2025 逐筆預測](baselines/predictions/test_predictions_2025.csv) · [完整比較表](baselines/tables/main_comparison.csv) · [比較圖](baselines/figures/P4_01_model_comparison.pdf) · [結果表 PDF](baselines/figures/P4_02_results_table.pdf) · [AP 差值與 95% 信賴區間](baselines/tables/test_ap_delta_bootstrap.csv) · [實驗設定](baselines/settings.json) |
| [P5](../analysis/) | 特徵效果、分群分析、成本效益與高誤差案例 | 待補 |

## 主結果表範例

以下欄位可以依題目調整。將指標名稱改成實際名稱，標明數字越高或越低越好。交叉驗證欄填各折平均值 ± 標準差，正式測試欄在設定確定後再填。

| 方法 | 驗證指標 1 | 驗證指標 2 | 測試指標 1 | 測試指標 2 | 是否達標 |
| --- | --- | --- | --- | --- | --- |
| Trivial | — | — | — | — | — |
| Simple | — | — | — | — | — |
| Strong | — | — | — | — | — |
| 主要模型 | — | — | — | — | — |

## 消融結果表範例

| 特徵集合 | 驗證指標 1 | 驗證指標 2 | 與其他組的差異及觀察 |
| --- | --- | --- | --- |
| A 原始欄位 | — | — | — |
| B 關聯前 k 項 | — | — | — |
| C 自訂特徵 | — | — | — |

逐筆預測保留能對回原始資料的樣本編號、實際值與預測結果，方便後續做分群及錯誤分析。

[回專案首頁](../)
