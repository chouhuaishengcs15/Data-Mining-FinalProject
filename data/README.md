# PM2.5 預警資料與共用切分

做 EDA 或訓練模型，從 [train.csv](splits/train.csv) 的 **16,499 筆開發資料**開始。每列對應一個測站的一個目標日。全組用同一份 [split.csv](splits/split.csv) 做三折驗證，新增特徵時用 `row_id` 對齊。

| 要做的事 | 用哪份資料 | 注意事項 |
|---|---|---|
| 看欄位分布、跑基準模型 | [train.csv](splits/train.csv) | `SET_A` 列出 13 個輸入欄位，`target` 是答案 |
| 做 lag、移動平均 | [hourly_clean.csv](processed/hourly_clean.csv) | 用下方讀取函式限制年份，再依本站的 `feature_cutoff` 回溯 |
| 比較模型與消融結果 | [split.csv](splits/split.csv)、[stats.csv](splits/stats.csv) | 每折用相同的站日，補值、標準化、選特徵只在當折訓練列擬合 |
| 做最後一次評估 | [daily_base.csv](processed/daily_base.csv) | 含 2025 年 [test.csv](splits/test.csv)，方法與決策門檻確定後才使用 |

## 快速開始

CSV 已備妥。在專案根目錄用 Python 3.11 執行 `python -m pip install -r data/requirements.txt`。以下範例取出第一折，其他折沿用同一組函式。

```python
from data.load_data import SET_A, load_daily_data
from data.make_split import get_cv_splits

daily = load_daily_data()
train_idx, val_idx = get_cv_splits(daily)[0]
train = daily.iloc[train_idx]
val = daily.iloc[val_idx]

X_train, y_train = train[SET_A], train["target"]
X_val, y_val = val[SET_A], val["target"]
print(X_train.shape, X_val.shape)  # (4090, 13) (4101, 13)
```

## 一列資料怎麼看

例如要在 10 月 1 日 18:00 預測 10 月 2 日白天的情況，輸入用 10 月 1 日 16 時的本站觀測，答案則看 10 月 2 日 08–16 時的 PM2.5。時間皆為臺灣時間，包含週末。

| 欄位 | 定義 |
|---|---|
| `row_id` | 目標日期與站名組成的唯一鍵。特徵表每個鍵保留一列，合併後再取得切分索引 |
| `site_id` | 測站名稱，見 [20 站名單](processed/stations.csv) |
| `prediction_date`、`feature_cutoff` | 發出預測的日期、可用觀測的最後時刻。預留兩小時發布時間，歷史檔無逐筆發布紀錄 |
| `target_date` | 要預測的日期，每年 1–4 月及 10–12 月 |
| `target` | 08–16 時九筆中至少八筆有效才收錄。任一有效小時值 ≥ 30.5 μg/m³ 記 1，否則記 0 |

30.5 是本研究的單小時尖峰門檻。官方即時 AQI 另有移動平均和多污染物計算規則。[環境部 AQI 說明](https://airtw.moenv.gov.tw/CHT/Information/Standard/AirQualityIndicatorNew.aspx)

**Set A** 包含下列欄位。CSV 空白表示缺值，讀入後為 NaN。各欄缺值率與分布見 [summary_statistics.csv](processed/summary_statistics.csv)。

- 污染物：`pm25`、`pm10`、`o3`、`no2`、`so2`、`co`
- 氣象：`wind_speed`、`wind_direction`、`temperature`、`rh`、`rainfall`
- 目標日日曆：`month`、`weekday`（週一為 0，週日為 6）

## 加入歷史特徵

逐時表保留全年 876,480 筆觀測位置，方便 10 月初回溯 9 月資料。直接開啟 CSV 會看到五年資料，讀取函式預設只載入 2021–2024 年。以下接續第一個範例，示範核對單筆樣本。

```python
from data.load_data import load_hourly_data, get_history

hourly = load_hourly_data()
row = daily.iloc[0]
history = get_history(hourly, row, hours=24)
print(history[["site_id", "timestamp", "pm25"]].tail())
```

批次計算時先依 `site_id` 分組、按 `timestamp` 排序，再以 `site_id` 和 `feature_cutoff` 對回每日表。24 小時窗包含截止時刻，從前 23 小時開始。保留原始列，即使部分歷史觀測缺值也能維持各方法的比較樣本一致。

## 每折用哪些資料

| split.csv 欄位 | 訓練年度 | 驗證或測試年度 | 訓練筆數 | 評估筆數 |
|---|---|---|---:|---:|
| fold_1 | 2021 | 2022 | 4,090 | 4,101 |
| fold_2 | 2021–2022 | 2023 | 8,191 | 4,130 |
| fold_3 | 2021–2023 | 2024 | 12,321 | 4,158 |
| final | 2021–2024 | 2025 | 16,480 | 4,108 |

每年更新一次模型，每天更新輸入。依目標日分折，同一天全部測站一起切。`train`、`val`、`test` 表示該折用途，`unused` 表示該折略過。

**為什麼最後訓練只有 16,480 筆？** 預測 2025 年元旦時，模型要在 2024 年 12 月 31 日傍晚前準備好，因此排除當天才形成標籤的 19 筆。每折都採相同規則。最終重訓請用下方的 `final_idx`。

```python
from data.load_data import load_daily_data
from data.make_split import get_train_test_split

full = load_daily_data(include_test=True)
final_idx, test_idx = get_train_test_split(full)
final_train, test = full.iloc[final_idx], full.iloc[test_idx]
```

## 資料來源與重建

[raw/](raw/) 保存環境部 2021–2025 年全臺原始壓縮檔。[歷年監測資料下載頁](https://airtw.moenv.gov.tw/CHT/Query/His_Data.aspx)

清理時移除完全重複列，同一測站、日期及測項若有衝突則停止。降雨 `NR` 記為 0。其他非數字、負濃度、負風速、負雨量、超出 0–100% 的濕度或超出 0–360° 的風向都留空。缺少的時間點保留索引，計算標籤時只用有效觀測。

核對現有檔案可執行 `python -m data.check_data`。若要從原始檔重新產生 CSV，保留 `processed/stations.csv` 作為選站清單，從專案根目錄依序執行以下指令。前兩步會覆寫處理後資料和切分檔。

```sh
python -m data.prepare_data
python -m data.make_split
python -m data.check_data
```
