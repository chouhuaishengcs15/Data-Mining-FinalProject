# P5｜模型解釋與結果分析

分析對象是 P3 的最終模型（Set C v1，30 個特徵）。這裡不選模型、不選特徵、不訂門檻；2025 年的結果只用來解釋，沒有回頭影響任何設定。
書面內容在組內書面報告的 §7.2（分群與成本）、§8.1、§8.2，簡報為第 10、11 頁。

## 結果摘要

- **最重要的資訊是近期 PM2.5**：G1 整組打亂後，2025 年 AP 少 0.097（95% CI [0.064, 0.128]）。單一特徵中最重要的是 `wind_aware_upwind_pm25`（0.047 [0.036, 0.058]）。
- **假說**：H1、H5 支持。H3 證據偏弱：主要作用來自 `temperature_diff_24h`，雨量只有大雨時才降低風險（0 → 34 mm：−2.8 個百分點）。
- **分群**：交叉驗證中，中部、雲嘉南、高屏的信賴區間不含 0；2025 年只剩高屏（+0.057 [0.018, 0.094]），中部、雲嘉南幾乎沒有進步。
- **成本效益**：同樣抓到 80% 事件，Set C 的誤報比 Set A 少 15.7%（CV）、12.4%（2025，[3.8, 22.2]）。
- **錯誤**：模型擅長「維持現狀」，不擅長「轉折」。今天乾淨、明天超標的事件漏掉 53%；今天超標、明天轉好的日子 75% 仍發警報。這兩種情況占全部錯誤的 65%。隨機森林也有同樣的問題，這也是 2025 年 Recall（71.7%）沒有達到 80% 的主要原因。

> 錯誤率使用 P4 的**正式門檻** 0.3916（CV 上 Recall ≥ 80%），與 P3 的 `recall_0.80_oof` 相同；`error_cases.py` 執行時會檢查兩者一致。

## 執行方式

在專案根目錄，建議 Python 3.11–3.13（`pandas 2.2.3` 不支援 3.14）：

```sh
python -m pip install -r data/requirements.txt -r EDA/requirements.txt
python -m analysis.run_all        # 約 90 秒
```

| 程式 | 內容 | 輸出（[results/analysis](../results/analysis/)） |
|---|---|---|
| [feature_effects.py](feature_effects.py) | Permutation importance（單一特徵、整組）、風險變化方向、VIF | `tables/feature_importance.csv`、`group_importance.csv`、`figures/P5_01_feature_importance` |
| [slices.py](slices.py) | Set A／B／C 的分群 AP 與差異 | `tables/slice_metrics.csv`、`slice_metrics_by_station.csv`、`figures/P5_02_slices` |
| [error_cases.py](error_cases.py) | 高誤差案例與共同模式 | `tables/error_cases.csv`、`largest_errors_top50.csv`、`error_patterns.csv`、`error_facts.csv`、`figures/P5_03_error_patterns` |
| [cost_benefit.py](cost_benefit.py) | 相同 Recall 下的誤報數、各組特徵的成本 | `tables/false_alarms_at_matched_recall.csv`、`feature_group_cost_benefit.csv` |
| [common.py](common.py) | 共用讀取與 weekly block bootstrap（與 P3 相同的抽樣） | — |

輸入：`results/main/predictions/`（P3 的逐筆機率）、`fit_final("C")`（重建最終模型）、P2 的特徵表與成本表。

## 方法說明

- **信賴區間**：以 7 天為區塊重抽 1,000 次，同一週所有測站一起抽。沒有校正多重比較。
- **Permutation importance**：每個特徵打亂 20 次取平均。數值代表「現有模型多依賴它」，不等於「拿掉重訓會損失多少」；後者看 P3 的 leave-one-group-out。
- **風險變化方向**：特徵由訓練資料的第 10 百分位調到第 90 百分位（雨量用第 99 百分位），看平均預測風險改變幾個百分點。調整 `pm25` 或上風濃度時，會同步重算兩者的差值。
- **VIF**：只用完整資料計算。`upwind_local_pm25_diff` 等於上風濃度減本站濃度，VIF 為無限大，因此不納入計算。
- **逐年模型的小差異**：CV 的重要性使用重新訓練的各折模型，AP 與 P3 保存值相差不到 0.001（特徵表由 CSV 讀入時的捨入）。2025 年的最終模型則完全一致。

**書面**　§8.1 特徵效果與顯著性、§8.2 錯誤分析、§7.2 的分群與成本分析  
**簡報素材**　特徵重要性、分群比較、錯誤案例與改善方向

[回專案首頁](../)
