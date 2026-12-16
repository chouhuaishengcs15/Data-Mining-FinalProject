# 書面報告

這裡放論文原始檔、BibTeX 引用、報告用圖表及最終 PDF。共編與排版連結放在[專案首頁](../)。

## 章節分工

| 章節 | 負責角色 | 內容重點 |
| --- | --- | --- |
| Abstract | W1 | 任務、做法與主要量化結果，最多 150 words |
| §1 Introduction | W1 | 研究動機、使用者、決策情境、研究問題與可驗證的貢獻 |
| §2 Related Work | W1 | 比較至少 3 個真實可查證的相關來源，說明本組的差異 |
| §3 Task Definition & Data | P1 | 資料單位、目標、可用資訊、來源、統計與清理 |
| §4 Exploratory Feature Analysis | P2 | 訓練資料的圖表、關聯與冗餘、研究假說 |
| §5.1 Pipeline & Feature Engineering | P2 | 特徵設計與理由，搭配 P3 的完整方法流程圖 |
| §5.2 Model Choice & Hyperparameter Tuning | P3 | 模型選擇、調參範圍與最終設定 |
| §6.1 Validation Protocol | P1 | 資料切分、交叉驗證及避免資料洩漏的方式 |
| §6.2 Metrics & Baselines | P4 | 至少兩項指標、決策門檻及三種基準方法 |
| §7.1 Main Results | P4 | 各方法結果、是否達標、與最強基準的差距及統計證據 |
| §7.2 Feature Ablation | P3、P5 | P3 寫 A／B／C 特徵比較，P5 寫分群差異與成本效益 |
| §8.1 Feature Effects & Significance | P5 | 每個最終特徵的影響、不確定性及假說驗證 |
| §8.2 Error Analysis | P5 | 至少 3 個高誤差測試案例、共通原因與改善方向 |
| §9 Conclusion & Limitations | W1 | 用數字回答研究問題，提出實際建議、限制與下一步 |
| Contributions of Each Member / AI Usage Statement | I1 彙整 | 每位成員的實際工作與 AI 工具使用情形 |
| References | W1 | 以 BibTeX 整理可查證來源，依 ACL 格式引用 |

## 每個人要留的紀錄

- 姓名、實際完成的程式、實驗、章節或圖表。
- 使用哪些 AI 工具、用在哪些步驟，以及自己如何做決定和驗證結果。

## I1 最終檢查

- [ ] 使用 [ACL 官方範本](https://www.overleaf.com/latex/templates/association-for-computational-linguistics-acl-conference/jvxskxpnznfj) 的 preprint 模式，維持原字體大小與頁面邊界。
- [ ] 首頁放題目、組別、全員姓名與學號。**題目下方放 GitHub 專案連結，首頁缺連結則書面報告為 0 分。**
- [ ] 正文最多 6 頁，包含成員貢獻與 AI 使用聲明。參考文獻另計。
- [ ] 圖表有編號、圖說及正文引用，座標軸標明單位，數字與實驗結果一致。
- [ ] GitHub 有程式碼、資料集與簡短 README，附上實際執行方式。
- [ ] 確認課程登記的 TeamID 與檔名。檔名不符扣書面 5 分。
- [ ] 由一人於 **2026/12/28（一）23:59 前**將報告與簡報打包上傳 E3，逾期不計分。

若 TeamID 為 G03，繳交檔案如下。簡報可改用同名 PDF，兩種格式擇一。

```text
FinalProject_G03.zip
├── FinalProject_G03_report.pdf
└── FinalProject_G03_presentation.pptx
```

[回專案首頁](../) · [簡報與口頭報告](../slides/)
