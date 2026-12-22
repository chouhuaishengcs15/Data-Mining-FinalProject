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
| [P4](../model/baselines/) | 基準方法逐筆預測、主結果比較表與統計檢定 | [CV 逐筆預測](baselines/predictions/cv_oof_predictions.csv) · [2025 逐筆預測](baselines/predictions/test_predictions_2025.csv) · [完整比較表](baselines/tables/main_comparison.csv) · [比較圖](baselines/figures/P4_01_model_comparison.pdf) · [結果表 PDF](baselines/figures/P4_02_results_table.pdf) |
| [P5](../analysis/) | 特徵效果、分群分析、成本效益與高誤差案例（CV 2022–2024；2025 測試） | [圖表](analysis/figures/) · [特徵重要性](analysis/tables/feature_importance.csv) · [分群](analysis/tables/slice_metrics.csv) · [誤報比較](analysis/tables/false_alarms_at_matched_recall.csv) · [高誤差案例](analysis/tables/error_cases.csv) |

## 主結果表

CV 為 2022–2024 年三折時間驗證，數字為各折平均 ± 樣本標準差。2025 年為封存正式測試。Recall 的達標門檻為 80%。

| 方法 | CV AP ↑ | CV Precision ↑ | CV Recall ↑ | CV 發警率 | 2025 AP ↑ | 2025 Precision ↑ | 2025 Recall ↑ | 2025 發警率 | 2025 Recall ≥ 80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Trivial（持續性規則） | 0.555 ± 0.031 | 40.2% ± 3.6 | **100.0% ± 0.0** | 100.0% ± 0.0 | 0.431 | 31.8% | **100.0%** | 100.0% | 是 |
| Simple（單特徵 Logistic Regression） | 0.623 ± 0.017 | 53.5% ± 1.9 | 81.3% ± 3.4 | 60.9% ± 2.3 | 0.525 | 46.6% | 69.1% | 47.1% | 否 |
| Strong（Random Forest，Set A） | 0.680 ± 0.019 | 57.6% ± 2.1 | 79.9% ± 2.7 | 55.7% ± 4.5 | 0.603 | 50.9% | 73.6% | 46.0% | 否 |
| 主要模型（HGB，Set C） | **0.722 ± 0.017** | **61.5% ± 1.7** | 79.9% ± 3.6 | 52.2% ± 4.8 | **0.626** | **53.8%** | 71.7% | 42.4% | 否 |

持續性規則在 2025 年對所有站日發警，因此 Recall 為 100%，Precision 為 31.8%。主模型的 Recall 為 71.7%，低於 80% 的目標。

## 消融結果表範例

| 特徵集合 | 驗證指標 1 | 驗證指標 2 | 與其他組的差異及觀察 |
| --- | --- | --- | --- |
| A 原始欄位 | — | — | — |
| B 關聯前 k 項 | — | — | — |
| C 自訂特徵 | — | — | — |

逐筆預測保留能對回原始資料的樣本編號、實際值與預測結果，方便後續做分群及錯誤分析。

[回專案首頁](../)
