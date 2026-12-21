# Literature-to-Feature Mapping: verified survey

> **引用規則（GPT Review #1，C-8）**：沒有確認過的內容不得引用。
>
> - **可以引用其特徵設計**（已讀全文或程式碼）：來源 2（Lee et al. 2020）、4（Band & Mohammadi 2026）、7（Kheder et al. 2026）、8、10、11、12、13。
> - **引用數字前需由人核對原文**：來源 6（Otálvaro & Meneses Velosa 2026），因為是透過摘要工具讀取。
> - **目前不能引用其特徵設計**：來源 1（Paraschiv et al. 2026，只讀到摘要，摘要沒有提到特徵）、3（Tran et al. 2023，期刊全文被擋）、
>   5（Jairi et al. 2026，期刊全文被擋、GitHub repo 不存在；博士論文可以作為論文引用）。
> - 靜風比例、72 小時 anomaly、IDW 鄰站濃度、以風向為條件的鄰站濃度、歷史超標次數與比例、PM2.5／PM10 比例、PM2.5 × RH
>   沒有任何已查核的來源支持，一律寫成本研究自己的假說。

Survey date: 2026-12-21. Every statement below comes from a page, PDF, API record or repository that was actually opened on that date. Nothing is filled in from memory. Where a source could not be opened, that is stated and the claim is left unverified.

## How to read this file

**Our task (used to judge applicability).** Binary classification, one row = station x target day, forecast issued 18:00 on day D-1, features may use observations up to 16:00 on D-1, target = any hour 08:00-16:00 on day D with PM2.5 >= 30.5 ug/m3. The lead time from the last usable observation to the target window is therefore 16 to 24 hours. Feature groups: G1 PM2.5 lags / rolling mean / max; G2 differences, rolling std, anomaly vs 72 h mean; G3 24 h meteorological history incl. calm-wind ratio; G4 sin/cos wind direction and u/v; G5 spatial neighbours; G6 historical exceedance counts and daytime peak; G7 cross-pollutant.

**Access status codes.** OPENED-FULLTEXT / OPENED-ABSTRACT-ONLY / BLOCKED / NOT-FOUND / MISMATCH.

**How each source was read (this matters for how far to trust the numbers).**

| Channel | Sources | Reliability note |
|---|---|---|
| Raw text read directly (HTML/PDF converted to text, or cloned code) | 2 (Nature HTML + table pages), 4 (arXiv PDF), 7 (arXiv PDF), thesis used for 5, repos 8, 10, 11, 12, 13 | Quotes and numbers were read by me from the text itself |
| Structured metadata APIs | 1, 3, 5 (Crossref, OpenAlex, Semantic Scholar, HAL) | Bibliographic fields only; abstract available for source 1 only |
| WebFetch (returns a model-written digest of the page, with a short-quote limit) | 6 (MDPI), 9 (Zindi pages), arXiv abstract pages for 4 and 7, NCU thesis page used for 3 | Content is as relayed by the fetch tool. Numbers for source 6 were consistent across four separate fetch passes, but I did not see the raw page text |
| Web search result digest only | part of source 3 (journal abstract) | Weakest evidence; flagged where used |

Repositories were shallow-cloned and read without executing any of their code.

---

## (a) Summary table

| Reference | Access status | Original Task | Feature Design | Evidence | Applicability (G1-G7) | Our Adaptation | Leakage Risk |
|---|---|---|---|---|---|---|---|
| 1. Paraschiv, Paraschiv, Buruiana (2026), Sustainable Cities and Society 151:108044 | OPENED-ABSTRACT-ONLY (publisher page HTTP 403; abstract from OpenAlex) | One urban background station, Iasi, Romania; hourly PM2.5, PM10, NO2, NO, NOx, O3, SO2; RF and XGBoost at 1, 6, 24 h plus next-day (D+1) regulatory indicators; event-based exceedance validation | Not visible. The abstract names no features | Persistence matched or beat both models at 1 h; D+1 R2 -0.27 to 0.22; PM2.5 POD 0.67-0.85; XGBoost caught 0 of 39 ozone exceedances vs 64% for persistence | Evaluation design only. No G1-G7 feature claim can be cited from what was readable | Add a persistence baseline and event-based scores (POD/FAR style) to our evaluation | Unknown for features. Abstract reports walk-forward validation, which is the safe pattern |
| 2. Lee et al. (2020), Scientific Reports 10:4153 | OPENED-FULLTEXT | Taiwan, 77 EPA air stations + 580 CWB weather stations, hourly, year 2017; regression of PM2.5 at t+24 h; gradient boosting | 81 features: previous two days' concentration, "concentration difference", holiday/weekend flags, hour/day-of-week/year; pressure, temperature, wind speed, eastern and northern wind speed from the 4 nearest weather stations for predicting day and two days before | No ablation or importance for the base features. Only ablation is adding power-plant CEMS features: Taichung R2 0.58 to 0.71, RMSE 8.56 to 7.06 | G1, G2, G3, G4 (u/v), G5 (nearest-k stations, for meteorology) | D-1 and D-2 PM2.5 summaries and their difference; u/v components; nearest-station meteorology, all cut at 16:00 D-1 | Random 5-fold CV on hourly rows; predicting-day meteorology (from CWB forecast) is an input; "year" feature on one year of data |
| 3. Tran, Huang, Yu, Wang (2023), Atmospheric Environment 315:120161 | BLOCKED for the article (HTTP 403). Bibliography via Crossref. Content only via a related NCU thesis abstract and a search digest | LSTM hourly PM2.5 forecasting, Douliu (Yunlin), Taiwan, 1-24 h lead (per thesis abstract) | AOD (AERONET), pressure (CWB), time indicators, PM2.5 from three nearby EPA stations (per thesis abstract) | Thesis abstract: adding the three nearby stations' PM2.5 improved RMSE by nearly 10%; r 0.92 at 1 h falling to 0.58 at 24 h | G5 | Nearest-3 station PM2.5 at the cutoff and over the last 24 h | Not assessable; article not readable |
| 4. Band and Mohammadi (2026), arXiv:2608.14456 | OPENED-FULLTEXT (PDF) | 77 Taiwan stations, hourly, 2018-2019; regression of PM2.5 one hour ahead (L=24, H=1); dual-encoder LSTM transfer from 10 US sites | 15 raw variables in a 24 h window. No engineered features | SHAP stated qualitatively: recent lagged PM2.5 dominates, wind-related features and RH matter. No per-feature numbers | G1 (weak), G3 (weak), G7 (weak) | None beyond confirming 24 h history as a sensible window | Low in the paper (chronological 70/15/15, scaler fit on train). H=1 results do not transfer to a 16-24 h lead |
| 5. Jairi et al. (2026), Environmental Modelling and Software 205:107140, plus GitHub repo | BLOCKED for the article (HTTP 403); repo NOT-FOUND (HTTP 404). Method read from the first author's public PhD thesis, section 5.4 | Beijing Aotizhongxin station, hourly PM2.5 then transfer to PM10, SO2, NO2, CO, O3 | Four models on 1 h, 6 h, 12 h, 24 h input windows, ensembled (mean and std); sin/cos wind direction; sin/cos month and hour | Thesis Table 5.9: ensemble RMSE 19.77 vs 20.82-22.54 for single-window models (5.0-12.3% lower RMSE) | G1 (multi-window), G4 (sin/cos direction) | Compute the same PM2.5 statistics over several windows (for example 3, 6, 12, 24 h) ending at the cutoff | Backward fill uses future values; scaler-fit scope and split not located in the text read |
| 6. David Otalvaro and Meneses Velosa (2026), Atmosphere 17(9):871 | OPENED-FULLTEXT (via WebFetch digest) | One industrial station, Bogota; hourly 2022-2025; direct 24-output BiLSTM; exceedance detection at 25 ug/m3 | 96 h window x 6 inputs: PM2.5, temperature, ozone, solar radiation, sin/cos hour. No engineered lag/rolling features. Alert score = max predicted value in the 24 h window | Permutation importance: PM2.5 history dRMSE +3.21, dAP +0.359; solar radiation dAP +0.056; ozone smallest. Lag-24 persistence MAE 5.56, RMSE 8.69 | G1, G6 (window-max alert, persistence baseline), G7 (weak) | Use "max over target window" framing; report average precision against a persistence baseline | Imputation uses future values (bidirectional RF, interpolation); threshold calibrated on the full record |
| 7. Kheder et al. (2026), arXiv:2610.25941 | OPENED-FULLTEXT (PDF, v2). Title changed between v1 and v2 | Global 1 km daily PM2.5 ensemble forecasts to 7 days (generative model "Foehn") | Back-trajectories from forecast wind, learned tracers, emissions along the path | Transport adds about 6% CRPS at 1 day, half that at 3 days; emissions lower RMSE 4.1-5.5% in East Asia | G5 (wind-aware upwind), concept only | Motivation for an upwind-neighbour PM2.5 feature built from observed wind before the cutoff | Their transport uses forecast winds for the target days; we have none, so only pre-cutoff observed wind is allowed |
| 8. matthieudelsart/predicting-air-pollutants | OPENED-FULLTEXT (code + Report.pdf). No license file | Kaggle class competition: hourly CO, NO2, O3, PM10, PM2.5 for Paris over a 3-week test window; MAE | Calendar and sin/cos (hour, weekday, day of year), holidays, external weather and traffic, lags 1-3 h on all non-target columns; alternative target lags [1, 2, 24, 168, 8760]; rolling mean/std on `shift(1)` | Report: XGBoost with 3 lags of external features, public MAE 3.27; TFT 3.8; AutoGluon 4.7. No ablation table | G3 (meteorology lags), calendar; cross-pollutant correlation noted in EDA only | Short lags of meteorology at the cutoff; `shift(1).rolling()` idiom | Observed weather and traffic for the forecast period are inputs; random `train_test_split` in most notebooks; imputation fitted on the whole series |
| 9. Zindi AirQo Ugandan Air Quality Forecast Challenge + discussion 1708 | OPENED-FULLTEXT (via WebFetch digest) | PM2.5 forecasting, five Kampala sites, RMSE, 14 Mar-31 May 2020 | None on the pages | Discussion 1708 is the "1st place solution" post linking to source 10 | Context only | None | None |
| 10. mnm-rnd/competitions (AirQo 1st place) | OPENED-FULLTEXT (code). MIT | One PM2.5 value per ID from 121 hourly weather readings (temp, precip, RH, wind dir, wind speed, pressure); LightGBM base + CatBoost meta | u/v wind components, Clausius-Clapeyron term from temperature, +/-3, 6, 9 h shifts and differences, positional index with sin/cos, per-window max/min/mean/std/var/median/ptp | Rank 1 stated in repo and Zindi post. No ablation. Notebook logs show CV RMSE about 22.9 (LightGBM fold) and 20.9 (CatBoost fold) | G3, G4 (u/v). Not G1: no PM2.5 history in the data | u/v formula; window aggregates of meteorology over the last 24 h; differences of meteorology | `shift(-k)` forward shifts are safe only inside their fixed input window; KFold is not time-aware |
| 11. toba-maxx/AirQo-Air-Quality-Forecast | OPENED-FULLTEXT (code). No license file | Same competition; CatBoost, 20-fold KFold | 121 raw hourly values x 6 variables, plus max/min/mean/std/var/median/ptp per variable, plus label-encoded location | CV RMSE 25.39 (notebook output); README states leaderboard 38.42. No ablation | G3 | Window aggregates of meteorology | Plain arithmetic mean/std of wind direction in degrees (circular variable); KFold not time-aware; train and test concatenated before feature code |
| 12. Lin-Wei-Han/GEMS-AQ-MultiOutput-Prediction | OPENED-FULLTEXT (code). MIT | Taiwan; hourly estimation of six pollutants at grid points from GEMS satellite + meteorology; multi-output CatBoost; daily rolling-origin validation Jul-Dec 2023 | 1 h, 2 h and 24 h lags of satellite and meteorological predictors (incl. u10, v10, pressure, RH); lon/lat/altitude; calendar. No lagged ground-pollutant features | Committed metric files: PM2.5 daily R2 mean 0.59, median 0.76; provenance (sample vs full data) not stated. No ablation | G3, G4 (u/v); rolling-origin evaluation idea | Lag-24 h meteorology; rolling-origin check as a robustness test | Predictors at t-1 for target at t (1 h lead, not next day); `merge_asof` backward with no tolerance can pull stale values |
| 13. AndresAlmozara/air-quality-forecasting-environmental-signals | OPENED-FULLTEXT (notebooks). No license file | Beijing 12 stations, hourly 2013-2017; regression of PM2.5 at t+24 h (and t+1 h); one row = station-hour | PM2.5 at t; meteorology at t; 24 h rolling mean/median/std/min/max of PM2.5 (min 18 obs); rolling mean/std of TEMP and WSPM; PM2.5 lags 1, 3, 6, 12, 24; TEMP/WSPM lags 1, 24; hour/weekday/month; station | Baselines only: persistence h24 MAE 54.0 (val), 65.4 (test), R2 negative. The ML training cell ended in KeyboardInterrupt, so there are no ML results | G1, G2 (rolling std), G3 as design; leakage protocol template | Reuse the availability rules, purge gap and minimum-observation rule | Low by design. `groupby.shift(n)` equals a time lag only on a complete hourly grid |

---

## (b) Detailed findings per source

### 1. Monitoring and forecasting of urban air pollution and exceedance events (Sustainable Cities and Society)

**Access status: OPENED-ABSTRACT-ONLY.**
- `https://www.sciencedirect.com/science/article/pii/S2210670726009194` returned HTTP 403. The `/pdf` variant also returned 403. No attempt was made to work around the block.
- Bibliographic record from Crossref (`https://api.crossref.org/works?filter=alternative-id:S2210670726009194`).
- Abstract from OpenAlex (`https://api.openalex.org/works/doi:10.1016/j.scs.2026.108044`). OpenAlex lists the article as hybrid open access, CC BY, so it should open in an ordinary browser.
- Europe PMC had no record. A web search found no other copy.

**Verified bibliographic facts.** Title as given. Authors: Lizica Simona Paraschiv, Spiru Paraschiv, Daniela Laura Buruiana. Sustainable Cities and Society, volume 151, article 108044, issue date November 2026 (OpenAlex publication date 2026-10-23). DOI 10.1016/j.scs.2026.108044.

**Original task (from the abstract).** 15,502 hourly observations, November 2024 to August 2026, of PM2.5, PM10, NO2, NO, NOx, O3 and SO2 at one urban background station in Iasi, Romania. Random Forest and XGBoost trained at 1, 6 and 24 h horizons "via season-balanced walk-forward validation", and separately to forecast next-day (D+1) regulatory indicators. Regression with event-based exceedance validation.

**Feature design actually described.** None in the abstract. The abstract does not mention lags, rolling statistics, anomalies, cross-pollutant history, wind decomposition or calm-wind fraction.

**Evidence (abstract).** At 1 h, persistence matched or exceeded both models for every pollutant (O3 R2 0.87 vs 0.81 for XGBoost). Direct D+1 forecasts had R2 from -0.27 to 0.22, with persistence matching or exceeding XGBoost for four of five indicators. Event detection: POD 0.67-0.85 for PM2.5 and 0.75-0.87 for NO2; XGBoost detected none of 39 ozone exceedances at the WHO threshold, against 64% for persistence. The authors describe the contribution as methodological: "season-balanced validation, horizon/averaging-period reconciliation, and event-based validation against naive baselines".

**Applicability.** The closest of the academic sources to our problem framing (next-day indicator, exceedance events, persistence benchmark), but only at the level of evaluation design. It supports reporting a persistence baseline and event-based detection scores. It cannot currently be cited for any of G1-G7.

**Suggested adaptation.** Add a persistence classifier (for example "exceeded today in the same window" or "PM2.5 at 16:00 >= threshold") as the mandatory baseline, and report detection-style metrics alongside AUC.

**Leakage risk.** Not assessable for features. The validation scheme named in the abstract is walk-forward.

**Claimed focus: NOT SUPPORTED by what was readable.** None of the six claimed items (multi-scale lag, rolling statistics, pollution anomaly, cross-pollutant history, wind vector decomposition, calm-wind fraction) appears in the abstract. They may be in the full text; that needs a manual check in a browser before the paper is cited for feature design.

---

### 2. Forecasting Air Quality in Taiwan by Using Machine Learning (Scientific Reports 2020)

**Access status: OPENED-FULLTEXT.** The given URL first redirected to a cookie-authorisation hop; a cookie-accepting request returned the open-access article (HTTP 200). Also fetched `.../tables/2` and `.../tables/3`.

**Verified bibliographic facts.** Authors: Mike Lee, Larry Lin, Chih-Yuan Chen, Yu Tsao, Ting-Hsuan Yao, Min-Han Fei, Shih-Hau Fang. Scientific Reports, volume 10, article number 4153, published 05 March 2020. DOI 10.1038/s41598-020-61151-7. Open access, copyright "2020 The Author(s)".

**Original task.** Data from the Taiwan EPA and Central Weather Bureau for 2017: 77 air monitoring stations and 580 weather stations, hourly, "more than 260,000 samples". Regression: input vector x_t, output y_{t+24} (PM2.5 24 h ahead) per station. Model: gradient boosting on decision trees. Evaluation: RMSE, NRMSE, R2. Comparison with London (11 stations, 2012-2018).

**Feature design actually described.** "81 independent parameters were selected from each air station and its four nearest weather stations". 21 come from the air station and 15 from each of four weather stations.

Table 2 (air monitoring station, 21 dimensions):
- Predicting day (11): holiday or not, weekend or not, Saturday or not, Sunday or not, concentration difference, extrapolation of concentration, average pressure, average temperature, hour of the day, day of the week, which year.
- Day before and two days before (5 x 2): holiday or not, weekend or not, Saturday or not, Sunday or not, concentration of air pollutant.

Table 3 (each weather station, 5 x 3 = 15 dimensions): pressure, temperature, wind speed, eastern wind speed, northern wind speed, for the predicting day, the day before and two days before.

Supporting sentences from the Methods section:
- "When we forecast air pollution on a given day, the previous two days are also considered due to the memory effect."
- "the difference between these two days' PM2.5 concentration is defined as 'concentration difference'".
- "Because wind can blow from any direction, the wind was split into the northern and eastern directions for simplicity."
- "we fixed the number as 4 in the experimental setup" (number of neighbouring weather stations).
- "the predicting day's meteorological features are collected form weather forecast of the CWB."

"Extrapolation of concentration" appears in Table 2 but is not defined in the text. Inverse distance weighting is used only to draw a map (Fig. 3), not as a model feature.

**Evidence.** No feature importance and no ablation of the 81 base features. Performance is reported per station: R2 roughly 0.4 to 0.9 and RMSE 3 to 13 across Taiwan; Taipei RMSE 5-8. The only ablation is for added industrial features (continuous emission monitoring at the Taichung and Thong-Siau power plants): R2 from 0.58 to 0.71 and RMSE from 8.56 to 7.06 on average for Taichung City stations.

**Applicability.** Same country, same station network, same 24 h lead as the far end of our window. Supports G1 (previous-days concentration), G2 (day-to-day difference), G3 (pressure, temperature, wind speed history), G4 (east/north wind components, i.e. u/v) and the nearest-k station idea of G5, here applied to meteorology rather than to neighbouring PM2.5.

**Suggested adaptation.** Daily-level PM2.5 summaries for D-1 (hours up to 16:00) and D-2, and their difference computed over matching hours so the incomplete D-1 is not compared with a full D-2. u/v components from our station wind. Day-of-week and holiday flags for the target day are legitimately known in advance.

**Leakage risk if copied naively.**
- Validation: "The entire data were randomly split into five folds". Random splitting of hourly rows from one year puts neighbouring hours in train and test, so the reported accuracy is optimistic. We must keep the year-blocked split.
- Predicting-day meteorology is an input, taken from a weather forecast. We have no archived forecasts, and substituting observed target-day weather would be direct leakage.
- "Which year" is a feature while the data cover one year; in our setting it would encode the fold.

**Claimed focus: CONFIRMED** (Taiwan data, 24-hour forecasting, historical pollution, nearby weather stations, concentration differences, gradient boosting all appear in the text).

---

### 3. Forecasting hourly PM2.5 concentration with an optimized LSTM model (Atmospheric Environment 2023)

**Access status: BLOCKED for the article itself.**
- `https://doi.org/10.1016/j.atmosenv.2023.120161` redirects to Elsevier; the ScienceDirect accepted-manuscript URL listed by OpenAlex returned HTTP 403.
- Crossref, OpenAlex and Semantic Scholar hold no abstract.
- The NCU research portal page (`scholars.ncu.edu.tw`) did not resolve from this environment; OUCI returned 403; AMiner returned a load error.
- What I could open: the NCU thesis repository page `https://ir.lib.ncu.edu.tw:444/thesis/view_etd.asp?URN=109621603` (via WebFetch digest).
- A web search digest summarised the journal abstract from the NCU portal; I did not open that page myself.

**Verified bibliographic facts (Crossref).** Title as given. Authors: Huynh Duy Tran, Hsiang-Yu Huang, Jhih-Yuan Yu, Sheng-Hsiang Wang. Atmospheric Environment, volume 315, article 120161, December 2023 (OpenAlex publication date 2023-10-18). DOI 10.1016/j.atmosenv.2023.120161.

**Related thesis (opened).** "Deep Learning-based LSTM Algorithm in Forecasting Surface PM2.5 concentration in Taiwan", author Tran Huynh Duy, advisor Sheng-Hsiang Wang, Department of Atmospheric Sciences, National Central University. Same first author and same senior author as the journal paper. The thesis page does not mention the journal paper, so the link between them is my inference from the names and topic.

**Original task (thesis abstract).** LSTM short-term forecasting at the Douliu EPA station, Yunlin, described as one of the most polluted sites in Taiwan. Forecasts 1 to 24 h ahead, evaluated on 24 cases in 2021. Regression.

**Feature design (thesis abstract).** EPA air quality data from Douliu, AOD from AERONET, pressure from CWB, time indicators, and PM2.5 from three nearby EPA stations. How the three stations were chosen is not stated on the page. Look-back window not stated.

**Evidence (thesis abstract).** RMSE 6.4 to 13.1 ug/m3 across lead times; correlation 0.92 at 1 h falling to 0.58 at 24 h. Adding the three nearby stations' PM2.5 improved RMSE "by nearly 10%". A two-layer LSTM improved results. The 24 h forecast underestimates high-pollution cases (reaching about 50-60 ug/m3). Winter has the largest error.

**From the search digest only (not opened by me).** The journal abstract reportedly states inputs of aerosol optical depth, pressure and PM2.5 from three nearby stations, a strong correlation (r above 0.7) within a 9 h forecast, and usable forecasts within a 15 km radius of the training station.

**Applicability.** Direct support for G5: neighbouring-station PM2.5 as an input, in Taiwan, with a stated gain. The decay of skill with lead time (r 0.58 at 24 h) is a useful expectation-setter for our 16-24 h lead.

**Suggested adaptation.** Nearest-3 station PM2.5 at the cutoff hour and as a 24 h mean and max, each computed only from hours up to 16:00 D-1.

**Leakage risk.** Not assessable; the methods were not readable.

**Claimed focus: PARTIALLY CONFIRMED.** "PM2.5 of three nearby stations" is supported by the thesis abstract and by the search digest of the journal abstract. "Nearest" as the selection rule and "spatial information" as a separate input were not verified. Cite the journal article for this only after reading it.

---

### 4. Shift-Aware Transfer Learning with Adaptive Dual-Encoder Fusion for PM2.5 Forecasting in Data-Limited Environments (arXiv)

**Access status: OPENED-FULLTEXT.** `https://arxiv.org/abs/2608.14456` opened; `https://arxiv.org/html/2608.14456` returned 404; the PDF from `https://export.arxiv.org/pdf/2608.14456` was downloaded and read as text.

**Verified bibliographic facts.** Authors: Shahab Band (Western Connecticut State University), Hamed Mohammadi (National Yunlin University of Science and Technology). arXiv:2608.14456 [cs.AI], submitted 14 August 2026 (v1). DOI 10.48550/arXiv.2608.14456. CC BY 4.0 per the listing. Preprint, not peer reviewed as far as the listing shows.

**Original task.** Target domain: 77 Taiwan regulatory stations, hourly, 1 January 2018 to 31 December 2019. Source domain: 10 US locations (mainly Florida), April 2020 to December 2023, used to pretrain an encoder. Regression of PM2.5 with "a causal input sequence of length L = 24 and a one-step-ahead target at H = 1". Models: LSTM baselines and a dual-encoder fusion model. Chronological 70/15/15 split; MinMax scaling "fitted exclusively on the training subset".

**Feature design actually described.** 15 raw variables per hour: Ambient_Temperature, CO, NO, NO2, NOx, O3, PM10, PM2.5, Rainfall, Relative_Humidity, Sulfur_Dioxide, Wind_Direction_Hourly, Wind_Direction, Wind_Speed, Wind_Speed_Hourly. No engineered lags, rolling statistics, wind encodings or spatial features. Stations are pooled; there is no neighbour input.

**Evidence.** Table 2: target-only LSTM MSE 22.0529, MAE 3.1688, R2 0.8716; frozen-source fusion MSE 21.8960, MAE 3.1597, R2 0.8725. Table 3: removing the Taiwan branch gives MSE 23.6055; removing the source branch gives 21.7038 (slightly better than the full frozen model); trainable source encoder gives 21.6575. SHAP is described in words only: "Recent lagged PM2.5 values dominate the global importance ranking", "Wind-related features also appear as important modulators", and relative humidity "shows nonlinear relationships". No per-feature SHAP values are tabulated. The paper states results are from a single seed.

**Applicability.** Weak. It confirms that the previous 24 hours of PM2.5 carry most of the signal and that wind and humidity matter, on Taiwan data, but at a 1 h lead. G1, G3 and G7 receive only qualitative support. The transfer-learning contribution is irrelevant to feature engineering, and the gains are small (about 0.7% MSE over target-only for the frozen model).

**Suggested adaptation.** None specific. It is usable as a citation for "24 h history window" and for train-only scaling under a chronological split.

**Leakage risk.** The paper's own protocol is sound. The risk is in over-reading it: R2 0.87 at a 1 h lead says nothing about a 16-24 h lead.

**Claimed focus: PARTIALLY CONFIRMED.** Taiwan stations, historical PM2.5 and meteorology are confirmed. "Pollutant transport information" is not an input: it is the authors' interpretation of SHAP attributions to wind variables.

---

### 5. LagEnsembleForecasting (Environmental Modelling and Software) and its GitHub repository

**Access status: BLOCKED (article) and NOT-FOUND (repository).**
- `https://www.sciencedirect.com/science/article/pii/S1364815226002872` returned HTTP 403.
- `https://github.com/jairiidriss/LagEnsembleForecasting` returned HTTP 404 on the web and through the GitHub API. The account `jairiidriss` exists and has 29 public repositories; none is named LagEnsembleForecasting, and a GitHub repository search for that name returned zero results. The repository is private, renamed or removed.
- Crossref and the HAL API confirmed the bibliographic record; HAL holds a notice only (no file, no abstract). Semantic Scholar and OpenAlex hold no abstract.
- Method read instead from the first author's PhD thesis, `https://pepite-depot.univ-lille.fr/LIBRE/EDMADIS/2025/2025ULILB015.pdf` (University of Lille, defended 26 September 2025), section 5.4, which has the same title and author list and lists the paper as under review at this journal.

**Verified bibliographic facts (Crossref, HAL).** "LagEnsembleForecasting: Multi-lag ensemble learning and cross-pollutant transfer learning for comprehensive air quality forecasting". Authors: Idriss Jairi, Sarah Ben-Othman, Ludivine Canivet, Hayfa Zgaya-Biau. Environmental Modelling and Software, volume 205, article 107140, October 2026. DOI 10.1016/j.envsoft.2026.107140. HAL id hal-05750729. Closed access.

**Everything below is from the thesis, which may differ from the published article.**

**Original task.** Beijing Multi-Site Air Quality dataset, Aotizhongxin station, hourly PM2.5, PM10, SO2, NO2, CO, O3. Hourly regression. Pretrain on PM2.5, then fine-tune for the other five pollutants. The forecast horizon and the train/test split procedure were not located in the section read.

**Feature design actually described.**
- Four base models "trained on distinct lagged input sequences (1h, 6h, 12h, and 24h)", outputs aggregated to a mean forecast and a standard deviation. Architectures: single LSTM (1 h), stacked LSTM (6 h), Conv1D + LSTM (12 h and 24 h).
- Wind direction: "we decomposed each direction into its sine and cosine components".
- Month and hour encoded as sin/cos pairs.
- Missing values: forward fill, then backward fill for remaining gaps.
- Min-Max normalisation of continuous variables.

**Evidence (thesis Tables 5.9 and 5.10).** PM2.5: ensemble RMSE 19.7710, MAE 11.4910, R2 0.9548. Single-window models: 1 h RMSE 22.5222, 6 h 22.5401, 12 h 20.8160, 24 h 20.8312. Ensemble RMSE improvement 12.20%, 12.27%, 5.02%, 5.08% respectively. The longer windows beat the shorter ones individually.

**Applicability.** Supports G1 in the specific sense of using several history windows at once, and G4 for sin/cos wind direction. The evidence is for an ensemble of neural networks on one Beijing station, so the size of the gain should not be assumed to carry over to tabular features.

**Suggested adaptation.** Compute the same PM2.5 summary (mean, max) over several windows ending at 16:00 D-1, for example 3, 6, 12 and 24 h, and let the tree model choose.

**Leakage risk.** Backward fill carries later observations into earlier timestamps. Whether the scaler was fitted on training data only is not stated in the section read.

**Claimed focus: CONFIRMED via the thesis only.** "Multi-scale temporal context" matches the four lag windows. The journal article and the repository were not readable, so no code-level detail could be verified.

---

### 6. BiLSTM with Asymmetric Huber Loss for 24 h PM2.5 Forecasting and Early Exceedance Detection (Atmosphere)

**Access status: OPENED-FULLTEXT**, through WebFetch digests of `https://www.mdpi.com/2073-4433/17/9/871` (four passes, including the page tail). A plain download of the HTML was refused (403), so I did not see raw text.

**Verified bibliographic facts.** Full title: "BiLSTM with Asymmetric Huber Loss for 24 h PM2.5 Forecasting and Early Exceedance Detection at an Industrial Monitoring Station in Bogota, Colombia". Authors: Maria Isabel David Otalvaro, Sonia Lucila Meneses Velosa (Universidad Libre, Bogota). Atmosphere 17(9), 871, published 6 September 2026. DOI 10.3390/atmos17090871. Open access, CC BY.

**Original task.** Puente Aranda station (RMCAB network), hourly, January 2022 to August 2025; 31,961 raw records, 30,693 modelling rows. Direct multi-output forecast of the next 24 hourly PM2.5 values, plus sequence-level exceedance detection at 25 ug/m3. Model: three stacked BiLSTM blocks with a dense head, asymmetric Huber loss penalising under-prediction, sample weights on sequences containing an exceedance. Chronological 75/15/10 split.

**Feature design actually described.** A 96 h look-back with six inputs per step: PM2.5, temperature, ozone, solar radiation, and "the two cyclic hour encodings (dia_sin, dia_cos)". No engineered lag, rolling or difference features. Wind and precipitation were dropped for missingness (about 30% and 55% gaps in 2022), which the authors call a data-completeness constraint, not a methodological choice. Detection: "The alert score is the maximum predicted value in the 24 h window", thresholded at a value chosen on the validation set.

**Evidence.**
- Persistence baseline, defined as the value "exactly 24 h prior": MAE 5.56, RMSE 8.69 on the test set (R2 0.091 on the development set). No detection metrics are reported for persistence.
- BiLSTM-A1.5: RMSE 6.65, MAE 4.72, R2 0.372, sequence-level AP 0.718, F1 0.674, recall 0.851, precision 0.557. Hour-level detection is much weaker (F1 0.361, AP 0.329).
- DLinear: RMSE 7.35, MAE 5.79, AP 0.652.
- Permutation importance (50 permutations): PM2.5 history dRMSE +3.21 and dAP +0.359; solar radiation dAP +0.056 (largest of the meteorological inputs); ozone the smallest of any group.
- The authors report a trade-off: no asymmetry setting minimised both overall MAE and peak MAE. Test exceedance prevalence at sequence level is 32.7%.

**Applicability.** The detection framing is the same shape as ours: a window counts as positive if its maximum crosses a threshold. Supports G1 (PM2.5 history dominates) and the G6 idea of window-maximum. It also shows that detecting "any exceedance in the window" is far easier than timing the hour, which supports our daily target definition. G7 support is weak: ozone was the least useful input.

**Suggested adaptation.** Report average precision and recall at a validation-chosen threshold, with a lag-24 persistence classifier as the reference. Consider the daytime maximum of D-1 as a feature mirroring their alert score.

**Leakage risk if copied naively.** Gaps of 13-24 h are filled with a bidirectional Random Forest that uses the 168 following observations, and short gaps by linear interpolation; both use future values. The 25 ug/m3 threshold was calibrated on the station's full record, including test years. The scaler is fitted on training data only.

**Claimed focus: CONFIRMED** (exceedance detection, peak events, persistence baseline). Note the baseline is lag-24 persistence and has regression metrics only.

---

### 7. Global probabilistic forecasting of air pollution (arXiv)

**Access status: OPENED-FULLTEXT**, with a title change to record. `https://arxiv.org/abs/2610.25941` now shows v2 titled "Global kilometer-scale air pollution forecasts warn people whom coarse grids hide". `https://arxiv.org/abs/2610.25941v1` shows the v1 title "Global probabilistic forecasting of air pollution". The v2 PDF was downloaded from `https://export.arxiv.org/pdf/2610.25941` and read as text.

**Verified bibliographic facts.** Authors (v2): Ammar Kheder, Michael Boy, Samuel Antao, Zhi-Song Liu (v1 lists three authors, without Antao). arXiv:2610.25941 [cs.AI]; v1 19 October 2026, v2 10 December 2026. Preprint.

**Original task.** A generative model, Foehn, producing daily PM2.5 ensemble forecasts at 1 km over inhabited land up to 7 days ahead, trained on gridded 1 km estimates (GHAP, 2017-2022). Not station-level, not classification.

**Feature design actually described.** Three parts: a particle transport model driven by forecast wind that "computes where the air arriving at each place comes from" (5-day back-trajectories), learned tracers encoding what that air carries, and a flow-matching generator. Inputs include start-day weather fields, forecast weather for the target day, wildfire emissions and monthly anthropogenic emissions.

**Evidence.** "The gain from the computed transport declines accordingly, from about 6% of the CRPS at 1 day to half as much at 3 days and under 1% beyond". Emissions "lower the RMSE of the ensemble mean at every lead time: by 4.1-5.5% in East Asia". Headline: next-day error at more than 6,000 stations 17% below the operational forecast.

**Applicability.** Concept only, as you expected. It is evidence that knowing where the air came from adds skill at a one-day lead, which motivates the wind-aware upwind variant of G5. None of the method is reproducible with station data.

**Suggested adaptation.** An upwind-weighted neighbour PM2.5 feature using observed wind direction over the hours before the cutoff.

**Leakage risk.** Their transport term uses forecast wind for the target days. We have no forecasts, so any upwind feature must use only observed wind up to 16:00 D-1.

**Claimed focus: CONFIRMED as concept.** Cite with the current v2 title, or name the version.

---

### 8. matthieudelsart/predicting-air-pollutants

**Access status: OPENED-FULLTEXT.** Cloned at commit `61fb179` (2024-11-20). **License: no license file** (GitHub API reports none). Do not copy code; re-implement ideas.

**Verified facts.** README: Kaggle competition "x-hec-ts-2024-predicting-air-quality-in-paris"; goal "predict the hourly concentration of 5 air pollutants in Paris" over a three-week period; metric is average MAE across the five pollutants. The team states it ranked 1st. `data/train.csv` has 40,991 hourly rows from 2020-01-01; `data/test.csv` has 504 timestamps from 2024-09-03 23:00. Single city-level series, no stations.

**Where the feature engineering lives.**

`utils/preprocessing.py`, `add_cyclic_datetime_features`:
```python
df['DayOfYear_sin'] = np.sin(2 * np.pi * df['DayOfYear'] / 365)
df['HourOfDay_sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
df['Weekday_sin'] = np.sin(2 * np.pi * df['Weekday'] / 7)
```
(with matching cosines), plus `add_datetime_columns` (Year, Month, Day, is_weekend), `integrate_holidays`, `integrate_weather`, `integrate_traffic`.

`utils/lagger.py`, `create_lags`:
```python
for col in columns:
    for lag in range(1, max_lag + 1):
        df_lagged[f"{col}_lag_{lag}"] = df[col].shift(lag)
```

`modelling/xgboost_lag_bc.ipynb`, cell 3 (the configuration the report calls best): lags 1-3 on every non-target column, target lags excluded.
```python
columns_to_lag = [col for col in train_data.columns if col not in target_columns and col != 'id']
train_data = create_lags(train_data, columns_to_lag, 3)
```

`modelling/xgboost_lag_md.ipynb`, cell 3 (alternative): `lag_dict = {col:[1, 2, 24, 24*7, 24*365] for col in target_columns}` plus a 3 h lag on solar radiation, temperature, humidity, pressure, precipitation.

`modelling/xgb_with_ts.ipynb`, cell 1 (exploratory): target lags 1-3 and rolling windows 7 and 30 steps, written leakage-safely as
```python
df[f'{col}_roll_mean_{roll}'] = df[col].shift(1).rolling(roll).mean()
df[f'{col}_roll_std_{roll}'] = df[col].shift(1).rolling(roll).std()
```

External weather columns: precipitation, wind_speed, temperature, humidity, pressure, visibility, global_solar_radiation. There is no wind direction.

**Evidence.** `Report.pdf`: the best model was "a classical XGBoost Regressor, completed with a lot of external data for which we had implemented 3 lags (1, 2, and 3 hours before the prediction)", including "all preprocessed and external features, as well as their lags, but not the target lags", with "a MAE of 3.27 in the public leaderboard". TFT scored 3.8 and AutoGluon 4.7. The report says lag features "overall proved very helpful" but gives no ablation table. EDA notes target inter-correlation "reaching up to 0.9" and autocorrelation suggesting 1 h, 2 h, 12 h, 24 h lags.

Two notebook outputs are worth seeing side by side, with the caveat that they are not a controlled comparison (different feature lists): `xgboost_lag_bc.ipynb` validated on a random 80/20 split gives average MAE 3.05 and PM2.5 R2 0.72; `xgboost_lag_md.ipynb` validated on the chronological last 10% gives average MAE 4.70 and PM2.5 R2 0.22.

**Applicability.** Supports short lags of meteorology (G3) and calendar encodings. Target lags could not be used by the authors because the horizon was 504 hours; in our task the cutoff-anchored lags are available, so their "no target lags" choice does not apply to us. Cross-pollutant structure was handled as multi-output targets, not as G7 features.

**Suggested adaptation.** The `shift(1).rolling(k)` idiom, re-anchored so the window ends at 16:00 D-1.

**Leakage risk if copied naively.**
- Observed weather and traffic for the forecast period are inputs: `external_data/weather_clean.csv` runs to 2024-10-29, past the end of the test window. For us this is target-day meteorology and is forbidden.
- Most notebooks validate with `train_test_split(X_train, y_train, test_size=0.2, random_state=123)`, a random split of hourly rows.
- Imputation (`utils/na_filler.py`, Qolmat EM/MICE) is fitted on whole series, so filled values depend on later observations.

**Claimed focus: CONFIRMED** (Kaggle Paris air pollutants project).

---

### 9. Zindi AirQo Ugandan Air Quality Forecast Challenge and discussion 1708

**Access status: OPENED-FULLTEXT** (WebFetch digests of both given URLs; also opened discussion 1116, which the winners credit).

**Verified facts.** Competition "AirQo Ugandan Air Quality Forecast Challenge", data from AirQo (Makerere University, Kampala), 14 March to 31 May 2020, metric RMSE, public leaderboard on about 40% of the test set, 909 joined. Discussion 1708 is titled "1st place solution", posted 27 June 2020 by user iam-kevin, and links to `https://github.com/mnm-rnd/competitions`, crediting discussion 1116. The post itself describes no features. Discussion 1116 (17 April 2020, user ENIOLA_) is titled as a notebook "with RMSE of 38.42" and gives no method detail either.

**An inconsistency to be aware of.** The overview page, as relayed by the fetch tool, says the task is to forecast PM2.5 "for each hour of the coming 25 hours" based on "the past 5 days of hourly air quality measurements at each site". The data as loaded in both solution repositories (sources 10 and 11) has columns `ID, location, temp, precip, rel_humidity, wind_dir, wind_spd, atmos_press, target`: 121 hourly weather readings per ID and a single target value, with no PM2.5 history. I trust the repositories for what the data contains.

**Applicability.** Context only. Because the inputs are weather-only, nothing from this competition can support G1, G2, G5, G6 or G7.

**Claimed focus: CONFIRMED** (the discussion is the first-place post and points to source 10).

---

### 10. mnm-rnd/competitions (AirQo winning solution)

**Access status: OPENED-FULLTEXT.** Cloned at commit `3e00e9c` (2020-06-27). **License: MIT** (`LICENSE`, "Copyright (c) 2020 mnm-rnd").

**Verified facts.** `zindi/README.md` lists the AirQo challenge with rank 1, consistent with the Zindi post. Stacked ensemble: LightGBM base model on rows expanded to one per hourly step, CatBoost meta-learner on one row per ID.

**Where the feature engineering lives:** `zindi/airqo-ugandan-air-quality-forecast-challenge/mlod/preprocessors.py`.

`MlodPreProcessor.calc_catersian_speed` (wind to u/v):
```python
u = - np.sin((wind_dir_vals / 360) * 2 * np.pi) * wind_speed_vals
v = - np.cos((wind_dir_vals / 360) * 2 * np.pi) * wind_speed_vals
```
After this the raw `wind_dir` and `wind_spd` columns are deleted.

`MlodPreProcessor.add_special_features` (temperature term the README calls the Clausius-Clapeyron relation):
```python
df['eqn'] = (l / rv) * ((1/273) - (1 / (df['temp'] + 273.15)))
```

`MlodPreProcessor.lag_shift`, called with periods `[3, 6, 9]` on `["temp", "rel_humidity", "u", "v", "atmos_press"]`:
```python
df[forward] = group.shift(lp * obs_per_hour)
df[backward] = group.shift(-lp * obs_per_hour)
df[forw_diff] = df[feat] - df[forward]
df[back_diff] = df[backward] - df[feat]
```

`MlodPreProcessor._add_periodic_indices` and `cyclic_encode`: position within the 121-step series (`idx`, `day_idx`, `24hr_idx`, `12hr_idx`, `6hr_idx` and others), each sin/cos encoded. These stand in for time of day because the data has no timestamps.

`AirQoPreProcessor.add_statistical_features` (meta-learner): `max_`, `min_`, `mean_`, `std_`, `var_`, `median_`, `ptp_` of each variable over the 121-hour window, alongside the flattened hourly values with u/v replacing direction and speed. Precipitation is excluded from flattening.

**Evidence.** Competition rank 1. No ablation and no feature importance in the repository. Logged scores in `FinalNotebook.ipynb`: LightGBM first fold validation RMSE about 22.9; CatBoost first fold about 20.9. The README justifies lags by visual inspection: "most of the variables illustrate a trend in the five days leading up to the point when the air quality reading is taken".

**Applicability.** The strongest verified code-level support for G4 (u/v decomposition) and for G3 as window statistics and short-interval differences of meteorology. No support for G1: the data contains no pollutant history.

**Suggested adaptation.** u/v from our hourly wind, then 24 h mean of u and v (the mean vector), and differences of temperature, humidity and pressure over 3, 6, 9 h ending at the cutoff. The mean wind vector also gives a principled calm indicator (vector mean speed against scalar mean speed).

**Leakage risk if copied naively.** The "backward" features use `shift(-k)`, i.e. later rows. That is legitimate in their data because every row of the 121-step window precedes the target; in a continuous station series it reads the future. Validation uses GroupKFold and KFold with no time ordering (none was available to them). Note the sign convention: the minus signs make u and v the direction the wind blows toward, given a meteorological "from" direction.

**Claimed focus: CONFIRMED** (first-place solution, per the repository and the Zindi post).

---

### 11. toba-maxx/AirQo-Air-Quality-Forecast

**Access status: OPENED-FULLTEXT.** Cloned at commit `3ac1f98` (2026-06-22, single commit). **License: no license file.**

**Verified facts.** Two notebooks. `get_train_and_test_.ipynb` builds features; `cleaned_qdpcomp.ipynb` trains a `CatBoostRegressor` (500 estimators, learning rate 0.2) in a 20-fold `KFold`, averaging test predictions.

**Where the feature engineering lives:** `get_train_and_test_.ipynb`, cell 9:
```python
def aggregate_features(x,col_name):
    x["max_"+col_name]=x[col_name].apply(np.max)
    x["min_"+col_name]=x[col_name].apply(np.min)
    x["mean_"+col_name]=x[col_name].apply(np.mean)
    x["std_"+col_name]=x[col_name].apply(np.std)
    x["var_"+col_name]=x[col_name].apply(np.var)
    x["median_"+col_name]=x[col_name].apply(np.median)
    x["ptp_"+col_name]=x[col_name].apply(np.ptp)
```
and cell 11, which expands each of the six variables into 121 columns (`newtemp0` ... `atmospherepressure120`). Final training frame: 15,539 rows x 771 columns. Location is label-encoded.

**Evidence.** Notebook output: mean 20-fold RMSE 25.39. README states a Zindi leaderboard score of 38.42. No ablation or importance.

**Provenance note.** The feature code and the 38.42 figure match Zindi discussion 1116 (April 2020), which source 10 credits as the origin of its `AirQoPreProcessor`. The notebook outputs show CatBoost 0.22 on Python 3.6, consistent with a 2020 run, while the repository's only commit is from June 2026. Whether this account is the original author is not established. It is not presented as a winning solution; 38.42 is far behind the cross-validation score.

**Applicability.** G3 as whole-window aggregates of meteorology. The repository description's phrase "extensive meteorological feature engineering" overstates what is there: seven aggregates per variable.

**Suggested adaptation.** Mean, std, min, max and range of temperature, humidity, wind speed over the 24 h before the cutoff.

**Leakage risk if copied naively.** Wind direction is aggregated as ordinary degrees (`mean_wind_dir`, `std_wind_dir`), which is wrong for a circular variable and is a concrete argument for G4. Train and test are concatenated before feature construction; harmless here because every statistic is row-wise, but unsafe as a habit. KFold has no time ordering.

**Claimed focus: CONFIRMED** that it is a CatBoost solution. It is not a winning solution and its originality is unverified.

---

### 12. Lin-Wei-Han/GEMS-AQ-MultiOutput-Prediction

**Access status: OPENED-FULLTEXT.** Cloned at commit `02df69b` (2026-01-19). **License: MIT** ("Copyright (c) 2026 John Lin").

**Verified facts.** README: source code for "Satellite-Grounded Fusion for Hourly Air Quality Prediction: Insights from GEMS-Based Modeling in Taiwan" by Lin and Chan, described as submitted and under review, journal not named. One script, `train_rolling.py` (178 lines), and a sample dataset (`data/example_data.csv`: 29,220 rows, 10 grid points, year 2023, hours 6 to 15 only).

**Original task.** Predict hourly ground concentrations of PM2.5, PM10, O3, NO2, CO and SO2 at lon/lat points from satellite (GEMS) retrievals and meteorology. This is closer to satellite-to-ground estimation with a one-hour predictor lag than to a next-day station forecast. Model: one multi-output `CatBoostRegressor` (`loss_function='MultiRMSE'`, `boosting_type='Ordered'`). Validation: for each day from 1 July to 31 December 2023, train on all earlier data and test on that day.

**Where the feature engineering lives:** `train_rolling.py`, lines 8-27 and 60-83.
```python
query_df['target_time'] = query_df['datetime'] - pd.Timedelta(hours=lag_hours)
merged = pd.merge_asof(query_df, lookup_table, left_on='target_time',
                       right_on='datetime', by=['lon', 'lat'], direction='backward')
```
```python
for var in prev_var:
    origin_data[f'prev_{var}'] = get_lag_values(origin_data, var, 1)
for var in prev_var2:
    origin_data[f'prev2_{var}'] = get_lag_values(origin_data, var, 2)
for var in prev_var24:
    origin_data[f'prev24_{var}'] = get_lag_values(origin_data, var, 24)
```
Lagged variables: six radiance bands, viewing and solar angles, `v10`, `u10`, `uvi`, pressure (`PS01`, `PS02`), humidity (`RH01`), vapour pressure (`VP01`), radiation (`GR01`), satellite column `O3`, `NO2`, `SO2`, `AOD`, `ALH`, `CF`, `R440`, `SSA`. Static and calendar inputs: lon, lat, altitude, year, month, day, hour, weekday (categorical). No lagged ground-pollutant values are used as features, so there is no cross-pollutant history feature.

**Evidence.** No ablation or importance. The committed `metric/*.csv` files cover 184 test days; averaging them gives PM2.5 daily R2 mean 0.59 (median 0.76), RMSE mean 4.61; NO2 R2 mean 0.85; O3 R2 mean 0.48. Whether these files come from the full dataset or the 10-point sample is not stated.

**Applicability.** Limited. Confirms use of u/v wind components (G4) and of 1 h, 2 h and 24 h meteorological lags (G3) on Taiwan data, and offers a rolling-origin evaluation pattern. It does not support G7: the six pollutants are joint outputs, not inputs to each other. It does not support G1 or G5.

**Suggested adaptation.** A rolling-origin robustness check inside the development years. The multi-output idea could be tried as an auxiliary experiment but is outside feature engineering.

**Leakage risk if copied naively.** Predictors at t-1 for a target at t give a one-hour lead, unusable at our cutoff. `merge_asof(direction='backward')` with no tolerance returns the most recent earlier record however old, so a "1 h lag" can silently be a much older value when data are missing (the sample holds daytime hours only). Numeric `year` and `day` features extrapolate under a rolling origin.

**Claimed focus: PARTIALLY CONFIRMED.** It is Taiwan and multi-pollutant, but it is a satellite fusion model without pollutant history, not a station forecasting pipeline.

---

### 13. AndresAlmozara/air-quality-forecasting-environmental-signals

**Access status: OPENED-FULLTEXT.** Cloned at commit `71d059b` (2026-04-28). **License: no license file.**

**Verified facts.** Six notebooks (00 to 05); `src/` holds only packaging metadata. Dataset: UCI Beijing Multi-Site Air Quality, 12 stations, hourly, 2013-03-01 to 2017-02-28, 420,768 rows. The README says final results "should only be written after real execution and review" and still reads "dataset placement pending".

**Original task.** Regression of PM2.5 at t+24 h (primary) and t+1 h (secondary). "one row = one station-hour prediction instance". Pooled models with station as a categorical input: Ridge, ElasticNet, HistGradientBoostingRegressor.

**Where the feature engineering lives:** `notebooks/05_ml_forecasting_first_models.ipynb`.

Cell 21, rolling summaries:
```python
MIN_OBS_ROLL24 = 18
feat_ts['pm25_roll24_mean'] = g[TARGET_COL].transform(
    lambda s: s.astype(float).rolling(window=24, min_periods=MIN_OBS_ROLL24).mean())
```
with the same pattern for median, std, min, max of PM2.5, and mean and std of TEMP and WSPM.

Cell 22, lags:
```python
feat_ts['pm25_lag_1'] = g[TARGET_COL].shift(1).astype(float)
feat_ts['pm25_lag_24'] = g[TARGET_COL].shift(24).astype(float)
```
plus PM2.5 lags 3, 6, 12 and TEMP/WSPM lags 1 and 24.

Cell 25, staged feature sets: F0 = PM2.5 at prediction time plus calendar and station; F1 = F0 + TEMP, PRES, DEWP, WSPM, RAIN at prediction time; F2 = F1 + rolling summaries; F3 = F2 + lags. Calendar: hour, day of week, month of the prediction time. Wind direction and the other pollutants are not used in this notebook.

Cell 17, availability rules: observed history "any observed variable timestamped <= t_pred" allowed; "any value in (t_pred, t_target]" forbidden; preprocessing fitted on train only.

`notebooks/03_forecasting_problem_design.ipynb`: global chronological split with `PURGE_GAP_HOURS = 24` between segments (train to 2015-12-18, validation to 2016-07-24, test to 2017-02-28); a labelled row is kept only if target time falls in the same split as prediction time; high-pollution flag defined as the train-only 95th percentile (239.0).

`notebooks/04_temporal_baselines.ipynb`, cell 16: persistence, previous day, previous week, 24 h rolling mean and median (minimum 18 observations), and a train-only station x month x hour climatology.

**Evidence.** Baselines only. Persistence at 24 h: MAE 54.0 on validation and 65.4 on test, R2 -0.21 and -0.12; on the high-pollution slice, test MAE 146.7 with bias -116.6 (strong under-prediction). Persistence was the best simple baseline at both horizons. **The model-training cell (cell 46) ends with `KeyboardInterrupt` and every later results cell is empty.** The repository therefore contains no evidence that the F1-F3 features improve on persistence. At the 24 h horizon, row retention falls from about 98% (F0) to about 92-94% (F3) because rows with any missing feature are dropped.

**Applicability.** The closest tabular design to ours: pooled stations, 24 h lead, lags plus rolling statistics, explicit leakage rules. It supports G1, the rolling-std part of G2 and the meteorological rolling part of G3 as design precedent, not as demonstrated gains.

**Suggested adaptation.** Adopt the availability table, the purge gap at fold boundaries, the minimum-observation rule for rolling windows (18 of 24), and the baseline ladder. For our folds a purge is needed only if a feature window reaches across a year boundary into another fold.

**Leakage risk if copied naively.** Low by construction. Two technical cautions: `groupby('station').shift(n)` shifts rows, so it equals an n-hour lag only on a complete hourly grid; and dropping rows with missing features changes the evaluation population between feature sets.

**Claimed focus: CONFIRMED** (Beijing notebook project). The project is unfinished and has no ML results.

---

## Cross-source view: which feature groups have verified support

| Group | Verified support | Strength |
|---|---|---|
| G1 lags, rolling mean/max of PM2.5 | 2 (previous two days), 13 (lags 1-24, 24 h rolling stats), 5 via thesis (1/6/12/24 h windows), 6 (permutation importance), 4 (SHAP, qualitative) | Design precedent is strong. Quantified benefit: 6 (dAP +0.359 for PM2.5 history) and 5-thesis (5-12% RMSE from combining windows) |
| G2 differences, rolling std, anomaly vs 72 h mean | 2 (day-to-day concentration difference), 13 (24 h rolling std), 10 (differences, of meteorology only) | Design precedent only. No source uses an anomaly against a 72 h mean |
| G3 24 h meteorological history, calm-wind ratio | 2, 8, 10, 11, 12, 13 for meteorological lags and window statistics | Good precedent. **No opened source describes a calm-wind ratio** |
| G4 sin/cos direction, u/v | 10 (u/v code), 2 (east/north wind speed), 12 (u10/v10), 5 via thesis (sin/cos direction) | Good precedent, no ablation anywhere |
| G5 spatial neighbours | 3 via thesis abstract (three nearby stations, RMSE about -10%), 2 (four nearest weather stations), 7 (transport concept) | One quantified claim, from an abstract. No opened source uses inverse-distance-weighted PM2.5 or an upwind-weighted neighbour feature |
| G6 exceedance counts/ratios, daytime peak | 6 (window maximum as alert score; exceedance-weighted training), 1 (event-based validation, abstract) | Framing support only. No opened source uses historical exceedance counts as features |
| G7 cross-pollutant | 4 (co-pollutants as raw inputs), 6 (ozone as input, least important), 8 (inter-pollutant correlation up to 0.9, EDA) | Weak. No opened source uses a PM2.5/PM10 ratio or a PM2.5 x RH interaction |

---

## (c) What could not be verified

1. **Source 1, feature design.** Full text blocked (HTTP 403). The claimed focus (multi-scale lag, rolling statistics, pollution anomaly, cross-pollutant history, wind vector decomposition, calm-wind fraction) is not in the abstract and remains unverified. The article is listed as CC BY open access, so a manual browser check is feasible.
2. **Source 3, journal article.** Not readable. Lead-time skill (r above 0.7 within 9 h), the 15 km radius and the journal abstract's wording come from a search digest only. The "nearly 10%" RMSE gain is from the related thesis abstract, not the article. The station selection rule ("nearest") is unverified.
3. **Source 5, journal article and repository.** Article blocked; `github.com/jairiidriss/LagEnsembleForecasting` does not exist publicly (404). All method detail is from the author's thesis and may differ from the published version. Forecast horizon and split were not located.
4. **Source 6.** Read only through fetch-tool digests. The numbers were consistent across passes, but exact table values should be checked against the article before quoting them in a report. Detection metrics for the persistence baseline are not reported.
5. **Source 9.** The competition overview text and the actual data layout disagree (PM2.5 history and 25 hourly targets on the page; weather-only inputs and one target per ID in the code). Unresolved.
6. **Source 11.** Originality and authorship are unestablished; it matches a public 2020 notebook. The 38.42 leaderboard score is a README statement.
7. **Source 12.** The associated paper is described as under review with no journal named; it was not found or read. Provenance of the committed metric files is unstated.
8. **Source 13.** No ML results exist in the repository (training was interrupted), so it gives no evidence that its features help.
9. **Feature ideas with no verified source at all:** calm-wind ratio, anomaly against a 72 h mean, inverse-distance-weighted neighbour PM2.5, wind-aware upwind neighbour PM2.5 (concept only, source 7), historical exceedance counts or ratios, PM2.5/PM10 ratio, PM2.5 x RH. These can still be tested, but should be presented as our own hypotheses, not as literature-backed.
10. **Feature-level ablations are almost absent.** Across all 13 sources, the only quantified feature-level evidence is: permutation importance in source 6, the multi-window ensemble gain in the thesis behind source 5, the nearby-station gain in the thesis abstract behind source 3, the power-plant feature ablation in source 2, and the transport/emission ablations in source 7. Everything else is design precedent.
