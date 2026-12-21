# P4｜Baseline 與實驗評估

以下實驗沿用 P1 的站日切分、P2 的持續性特徵，以及 P3 在 `b536f0a` 提交的 Set C v1 逐筆分數。共用計分使用 P3 的 AP、Recall、Precision 和七日區塊重抽樣函式。

| 類型 | 方法 | 輸入與處理 |
| --- | --- | --- |
| Trivial | 持續性 | P2 的 `pm25_daytime_exceeded` 作為 0/1 分數。當天有效逐時觀測少於八筆時，用該折訓練事件率。 |
| Simple | Logistic Regression | 預報日 16:00 的本站 PM2.5。中位數補值與標準化均在該折訓練資料內擬合。 |
| Strong | Random Forest | Set A 的 13 欄，逐折中位數補值。200 棵樹、每次分裂用平方根數量的候選特徵。最大深度與葉節點最少樣本數按三折平均 AP 選出。 |

## 重現

在已包含 P1–P3 檔案的專案根目錄執行。依賴是 Python、NumPy、pandas、scikit-learn 和 Matplotlib。此交付使用現有環境驗證，版本為 NumPy 1.26.4、pandas 2.2.1、scikit-learn 1.4.1.post1 和 Matplotlib 3.8.3。

```sh
python -m model.baselines.run cv
python -m model.baselines.run final
```

`cv` 由 2022–2024 逐折驗證分數選出最強基準，再為所有方法各自找到使合併 OOF Recall 至少 80% 的最高預警門檻，寫入 `settings.json`。`final` 使用該檔案的設定，在 P1 的 16,480 筆正式訓練列重訓基準並評估 4,108 筆 2025 站日。主模型沿用 P3 儲存的 `prob_set_C`。執行前需要 P1 的 `data/processed` 與 P3 的 `results/main/predictions`。

每個站日的方法分數、門檻和預警判定保存在預測檔。合併前以站日鍵、測站、目標日期、折次和標籤檢查 P3 與 P1 一致。發警判定採用 `score >= threshold`。CV 的門檻型指標是門檻在這些 OOF 列上選定後的描述，正式達標判定看 2025 年。
