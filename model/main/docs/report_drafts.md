# §5.2 與 §7.2 書面初稿（P3）

給 W1／I1 整合用。英文段落照 ACL 短文篇幅寫，可直接貼進範本再刪減。所有數字都來自 `results/main/`，括號內註明檔案。
沿用 P2 的用語規則：預測上的關聯不寫成因果；AP 的改善不等於 Recall 的提高；2025 Holdout 只在所有設定鎖定後使用一次。

---

## §5.2 Model Choice & Hyperparameter Tuning

### 論文段落

**Model.** §4 showed threshold-like effects (the next-day event rate rises from 7% to 88% across the 24-h mean), interactions between pollution level and wind direction, and missing values that carry information: `wind_aware_upwind_pm25` is undefined for about 8% of station-days because no station lies upwind. We therefore use gradient-boosted trees with native missing-value handling (scikit-learn `HistGradientBoostingClassifier`). The model captures thresholds and interactions without hand-built terms, and it routes missing values to whichever branch reduces the loss, so no imputation has to be fitted inside each fold. The data are small and tabular (16,499 station-days, 30 features), and a fit takes under one second, so we can tune it with the full time-ordered protocol. As a supporting check on Set C (Table X, `model_family_summary.csv`), a logistic regression reaches a CV AP of 0.714 ± 0.027 and a random forest 0.720 ± 0.019. The tuned boosting model reaches 0.722 ± 0.017. The model families differ by less than the fold-to-fold variation, so we do not claim that the model family drives the result (§7.2). Replacing native NaN handling with median imputation leaves AP unchanged (0.7227 vs. 0.7223).

**Tuning.** We tune seven hyperparameters on the three expanding-window folds of §6.1 (train ≤ year *t*−1, validate on year *t*, *t* = 2022–2024), maximizing mean validation AP. The search evaluates 60 configurations drawn with a fixed seed from the grid in Table Y, plus the untuned setting used by the feature screening in §4. Built-in early stopping is disabled because it holds out a random 10% of training rows, which would mix neighbouring days of the same week. The number of trees is tuned by the time-ordered CV instead. The selected setting for Set C is learning rate 0.02, 200 trees, 31 leaves, maximum depth 8, at least 320 samples per leaf, L2 penalty 3 and 75% of features per split. CV AP rises from 0.712 (untuned) to 0.722. Figure Z varies one hyperparameter at a time around this setting. The curves are flat for depth ≥ 4, leaves ≥ 15, L2 penalty and minimum leaf size, so the exact choice matters little there. Performance falls with learning rates ≥ 0.08 and with more than 300 trees, which indicates overfitting.

### 表 Y：搜尋範圍與最終設定（`selected_params.json`）

| Hyperparameter | Search range | Set C | Sets A, B |
|---|---|---|---|
| learning_rate | 0.02, 0.03, 0.05, 0.08, 0.12 | 0.02 | 0.03 |
| max_iter (trees) | 100, 200, 300, 500, 800 | 200 | 300 |
| max_leaf_nodes | 7, 15, 31, 63 | 31 | 15 |
| max_depth | 3, 5, 8, none | 8 | 5 |
| min_samples_leaf | 20, 40, 80, 160, 320 | 320 | 320 |
| l2_regularization | 0, 0.1, 1, 3, 10 | 3 | 1 |
| max_features | 0.5, 0.75, 1.0 | 0.75 | 0.5 |
| CV AP (mean ± std) | 61 configs: 0.694–0.722 (Set C) | 0.722 ± 0.017 | A 0.676 ± 0.024 · B 0.668 ± 0.015 |

### 表 X：選模的補充檢查（Set C，三折；`model_family_summary.csv`）

| Model | CV AP | ROC-AUC | Brier |
|---|---|---|---|
| Logistic regression (median impute + scale) | 0.714 ± 0.027 | 0.806 | 0.175 |
| Random forest (500 trees) | 0.720 ± 0.019 | 0.808 | 0.175 |
| HGB, untuned (P2 proxy) | 0.712 ± 0.012 | 0.804 | 0.178 |
| HGB tuned, median imputation | 0.723 ± 0.015 | 0.809 | 0.174 |
| **HGB tuned (ours)** | **0.722 ± 0.017** | **0.809** | **0.174** |

這張表不是 §7.1 的 baseline 比較（那是 P4 的工作，Strong baseline 用的是 Set A），只用來說明選模理由。

圖：`results/main/figures/P3_01_method_pipeline`（流程圖，可取代 P2 figR2）、`P3_02_tuning_curves`（調參曲線）。

---

## §7.2 Feature Ablation（A／B／C 部分；分群與成本由 P5 撰寫）

### 論文段落

We hold the model, folds, tuning procedure, metrics and bootstrap replicates fixed and change only the feature set. Each set is tuned with the same 61 configurations, so every arm receives the same tuning budget. **Set A** contains the 13 raw inputs. **Set B** keeps the top 6 of these 13 by mutual information, re-ranked on the training years of each fold. We chose k = 6 to keep about half of the columns. **Set C** (v1, 30 features) adds PM2.5 persistence (G1), weather history (G3), station coordinates (G5s) and wind-conditioned neighbour information (G5w) to Set A.

Set C reaches a CV AP of 0.722 ± 0.017, against 0.676 ± 0.024 for Set A and 0.668 ± 0.015 for Set B (Figure W). The gain over Set A is +0.046 and appears in all three years (+0.040, +0.044, +0.054). That is about twice the fold-to-fold standard deviation, and its weekly block-bootstrap 95% interval is [0.030, 0.064]. The gain over Set B is +0.054, with interval [0.033, 0.075]. Set B does not beat Set A (−0.008, interval [−0.018, 0.002]), so ranking the raw columns by correlation alone does not help. The gain comes from information that is absent from the raw 16:00 snapshot. The gain is not an artefact of unequal tuning. Tuning raised every set by about the same amount (+0.010 for A and C, +0.011 for B), and the conclusion is unchanged when all sets use Set C's hyperparameters (C − A = +0.050). Removing one group from Set C costs 0.014 AP for G1 (interval [0.002, 0.026]), 0.009 for G5s and 0.008 for G5w. The cost for G3 is 0.001, and its interval includes zero. This agrees with the weak evidence for H3 in §4.

The improvement shows up mainly as better ranking and calibration. ROC-AUC rises from 0.772 to 0.809, and the Brier score falls from 0.192 to 0.174. At the fixed cut-off 0.5, recall barely changes (0.670 → 0.675) and precision improves (0.615 → 0.668). At a cut-off chosen for 80% recall on the out-of-fold predictions, Set C keeps a precision of 0.615 against 0.574 for Set A. At the same recall, the share of warnings that are false alarms falls from 42.6% to 38.5%.

**On the 2025 test year** the ordering holds but the margin shrinks. Set C reaches an AP of 0.626 [0.564, 0.694], against 0.603 for Set A and 0.597 for Set B. The gap to Set A (+0.023, interval [−0.008, 0.058], positive in 93% of resamples) is no longer separable from resampling noise on a single year. Two caveats apply. First, the event rate falls from about 40% in 2022–2024 to 31.8% in 2025, which lowers every AP. Second, the threshold chosen for 80% recall on the development years yields only 71.7% recall in 2025 (Set A: 74.1%). We therefore read the CV result as the main evidence for the engineered features and the test result as a consistent but weaker confirmation.

### 表 W：消融結果（`ablation_summary.csv`、`ablation_comparisons.csv`、`test_metrics_2025.csv`、`test_ablation_2025.csv`）

| Feature set | # | CV AP ↑ | CV ROC-AUC ↑ | CV Brier ↓ | Δ AP vs A [95% CI] | Test AP ↑ [95% CI] | Test ROC-AUC ↑ |
|---|---|---|---|---|---|---|---|
| A · raw | 13 | 0.676 ± 0.024 | 0.772 ± 0.015 | 0.192 | — | 0.603 [0.531, 0.671] | 0.763 |
| B · top-6 MI | 6 | 0.668 ± 0.015 | 0.765 ± 0.017 | 0.194 | −0.008 [−0.018, 0.002] | 0.597 [0.527, 0.662] | 0.759 |
| **C · ours** | 30 | **0.722 ± 0.017** | **0.809 ± 0.020** | **0.174** | **+0.046 [0.030, 0.064]** | **0.626 [0.564, 0.694]** | **0.786** |

CV = mean ± std over three validation years (2022–2024). CI = weekly block bootstrap, 1,000 resamples, same replicates for every set.
Test = refit on 2021–2024, evaluated once on 2025 (4,108 station-days, 31.8% events).

> 表 W 的 A − B 在 `ablation_comparisons.csv` 中寫成 `A - B = +0.008 [−0.002, 0.018]`；表中把它換成 B 相對 A 的方向，所以正負號相反。

### 表 V（可選，放附錄）：從 Set C 移除一組（`ablation_comparisons.csv`，arm = logo）

| Removed | Hypothesis | AP lost | 95% CI | Folds where group helps |
|---|---|---|---|---|
| G1 persistence | H1 | 0.014 | [0.002, 0.026] | 3/3 |
| G5s coordinates | H5 | 0.009 | [0.003, 0.014] | 3/3 |
| G5w wind-conditioned neighbours | H5 | 0.008 | [0.004, 0.013] | 3/3 |
| G3 weather history | H3 | 0.001 | [−0.002, 0.005] | 2/3 |

圖：`results/main/figures/P3_03_ablation_abc`。

---

## 給其他組員的交接

- **P4**：主要模型在三折與 2025 的逐筆機率在 `results/main/predictions/`。Set C 欄位 `prob_set_C` 就是主要模型。門檻請以你訂的為準，可直接用機率重算指標。
  注意 2025 事件率 31.8%（開發期約 40%），以 OOF 訂的 Recall ≥ 0.8 門檻在 2025 只達到 0.717。
- **P5**：`fit_final("C")` 可重建最終模型。`test_predictions_2025.csv` 有 `abs_error_C`，可直接排序找高誤差案例。`cv_oof_predictions.csv` 與 `test_predictions_2025.csv` 都有 A／B／C 三組機率，可用來做分群。
- **W1**：結論可用的一句話：*Engineered history and neighbour features raise cross-validated AP by 0.046 over the raw inputs in all three validation years; on the 2025 holdout the gain is smaller (+0.023) and not separable from resampling noise.*
- **I1**：流程圖請改用 `P3_01_method_pipeline`（P2 的 figR2 中 Model 那格是空的）。
