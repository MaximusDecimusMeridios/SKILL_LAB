# Earthquake Aftershock Forecasting: Complete Evaluation-First Guide

> **Scope & Design Choices:** Built for a **5-person team over 2-3 weeks (2-5 hrs/day)** starting from zero. Uses a **dense regional catalog (California, $M \ge 2.0$ download; modeling completeness $M_c \ge 2.5$)**, evaluates **all four tasks** (occurrence, counts, spatial, magnitude), benchmarks against **Poisson, Omori-Utsu, Gutenberg-Richter, Reasenberg-Jones, ETAS, Random Forest, and XGBoost**, and targets a **Hybrid Physics + ML** model that runs comfortably on a laptop CPU. The production pipeline and a ready-to-run **Google Colab notebook** live in [`pipeline/`](pipeline/); see [`pipeline/VALIDATION_REPORT.md`](pipeline/VALIDATION_REPORT.md) for the acceptance criteria and latest run.

---

## 1. Foundations from Scratch (Seismology + Statistics)

Before touching any model or metric, make sure everyone on the team shares the same mental model of what an earthquake catalog is and why standard machine-learning rules break on it.

### 1.1 Seismology Basics

- **Mainshock, Foreshock, Aftershock:** A large rupture along a fault redistributes stress in the surrounding crust, triggering a cluster of smaller earthquakes called **aftershocks**. Any smaller event preceding the mainshock in the same space-time neighborhood is labeled a **foreshock** (only identifiable in hindsight!).
- **Magnitude ($M$):** A logarithmic measure of earthquake size. Each $+1.0$ step in magnitude corresponds to **10x larger seismic wave amplitude** and roughly **31.6x more energy released**. An $M6.0$ earthquake releases roughly 1,000x more energy than an $M4.0$.
- **Why Regional Dense Networks (California) Instead of Global Data?** Earthquake catalogs are only complete down to a regional **magnitude of completeness ($M_c$)**. Globally, the USGS catalog is reliably complete only above **$M \approx 4.5$**, so testing $M \ge 2.5$ or $M \ge 3.0$ thresholds globally would mistake missing small earthquakes for "quiet" regions. A dense regional network like **California (ANSS/SCSN/NCSN)** is reliably complete down to $M \approx 2.5$ and contains dozens of independent $M \ge 5.0$ mainshock sequences.
- **Forecasting vs. Prediction:** **Deterministic prediction** claims *"an M5.2 earthquake will strike at 14:00 UTC tomorrow"*—which is currently impossible. **Probabilistic forecasting** estimates *"there is a 28% chance of at least one $M \ge 4.0$ aftershock in the next 7 days, with an expected count of 0.33."* Our project builds and evaluates probabilistic forecasts.

### 1.2 Statistics & Point-Process Basics

- **Poisson Process & Rate ($\lambda$):** The simplest model for rare events occurring randomly in time or space. If events occur independently at an expected rate $\lambda > 0$ (e.g., $\lambda = 3.2$ aftershocks in 7 days), the probability of observing exactly $k$ events is:

$$
P(N = k \mid \lambda) = \frac{\lambda^k e^{-\lambda}}{k!}
$$

And the probability of **at least one** event ($N \ge 1$) is:

$$
P(N \ge 1 \mid \lambda) = 1 - P(N = 0 \mid \lambda) = 1 - e^{-\lambda}
$$

- **Log-Likelihood ($LL$):** Measures how probable the *actually observed* data is under a model's forecast. For $N$ independent bins with observed counts $y_i$ and predicted rates $\lambda_i$:

$$
LL = \sum_{i=1}^{N} \left[ y_i \ln(\lambda_i) - \lambda_i - \ln(y_i!) \right]
$$

Higher (less negative) $LL$ is better. Unlike MAE or RMSE, $LL$ rewards models that get both the expected count *and* the probability distribution right.

- **Why Accuracy Fails (The Class Imbalance Trap):** Suppose 97% of space-time grid cells have **zero** aftershocks. A useless model that predicts `0` everywhere achieves **97% accuracy** while missing every single earthquake. Therefore, never use accuracy as a primary metric.

---

## 2. The Five Core Evaluation Questions

Every experiment in this project must answer five concrete questions:

1. **Occurrence:** Does the model predict *whether* at least one aftershock will occur in a space-time window?
2. **Frequency (Counts):** Does it estimate *how many* aftershocks will occur?
3. **Spatial:** Does it identify *where* (which $0.1^\circ \times 0.1^\circ$ grid cells) aftershocks are most likely?
4. **Magnitude:** Does it estimate the *size distribution* (e.g., $P(M \ge 4.0)$) reliably?
5. **Skill vs. Baselines:** Does the proposed Hybrid Physics + ML model demonstrably outperform classical statistical seismology baselines on unseen future sequences?

---

## 3. Models to Benchmark

All models must be evaluated on **identical unseen test sequences** using identical space-time-magnitude windows.

| Model | Type | Core Formula / Idea | Role in Project |
| :--- | :--- | :--- | :--- |
| **Poisson Baseline** | Classical (Static) | Constant historical rate $\lambda_0$ | Floor baseline; reference for $IG$ |
| **Gutenberg–Richter** | Classical (Magnitude) | $\log_{10} N(\ge M) = a - bM$ | Magnitude distribution baseline |
| **Omori–Utsu** | Classical (Temporal) | $\lambda(t) = \frac{K}{(t + c)^p}$ | Aftershock decay rate baseline |
| **Reasenberg–Jones (RJ)** | Operational USGS | $\lambda(t, M) = 10^{a + b(M_m - M)} (t + c)^{-p}$ | Operational standard (combines Omori + GR) |
| **ETAS** | Self-Exciting Point Process | $\lambda(t, x, y) = \mu + \sum_{t_i < t} g(t - t_i, x - x_i, y - y_i, M_i)$ | Strongest statistical seismology baseline |
| **Random Forest / XGBoost** | Tabular ML | Tree ensembles on engineered sequence features | Pure ML baselines (no physics prior) |
| **Hybrid Physics + ML (primary)** | **Proposed Model** | `lambda_hat_hybrid = XGBoost(x, lambda_hat_Omori, lambda_hat_ETAS, lambda_hat_RJ)`; Poisson loss | **Our target model** (CPU-friendly) |
| **Multiplicative hybrid (ablation)** | Physics + ML | `lambda_hat_hybrid = lambda_hat_physics * exp(ML(x))` | Ablation that isolates the value of the residual correction |

The table uses plain-text notation for reliable GitHub rendering. The corresponding mathematical definitions are:

**Primary stacked Poisson hybrid**
$$
\\hat{\\lambda}_{\\text{hybrid}}(x) =
f_{\\text{XGB}}\\left(
x, \\hat{\\lambda}_{\\text{Omori}}(x),
\\hat{\\lambda}_{\\text{ETAS}}(x),
\\hat{\\lambda}_{\\text{RJ-89}}(x),
\\hat{\\lambda}_{\\text{Poisson}}(x)
\\right)
$$

**Multiplicative hybrid ablation**
$$
\\hat{\\lambda}_{\\text{hybrid}}(x) =
\\hat{\\lambda}_{\\text{physics}}(x) \\cdot
\\exp\\left(f_{\\text{XGB}}(x)\\right)
$$


### 3.1 Reasenberg–Jones (RJ) & ETAS Explained

- **Reasenberg–Jones (1989, 1994)** ([USGS OAF Background](https://earthquake.usgs.gov/data/oaf/background.php)) is what the USGS uses for operational aftershock forecasts. It combines Gutenberg–Richter scaling with Omori–Utsu temporal decay:

$$
\lambda(t, \ge M) = \frac{10^{a + b(M_{\text{main}} - M)}}{(t + c)^p}
$$

Here $a$ controls overall productivity, $b \approx 1.0$ controls the ratio of small to large events, $c \approx 0.05\text{ days}$ prevents division by zero at $t=0$, and $p \approx 1.1$ controls how fast aftershocks decay.

- **ETAS (Epidemic-Type Aftershock Sequence, Ogata 1988)** ([USGS OAF Overview](https://earthquake.usgs.gov/data/oaf/overview.php)) goes one step further: **every earthquake—even an aftershock—can trigger its own secondary aftershocks**. Its conditional intensity is:

$$
\lambda(t, x, y \mid \mathcal{H}_t) = \mu(x, y) + \sum_{i:\, t_i < t} K_0 e^{\alpha(M_i - M_c)} \cdot \frac{1}{(t - t_i + c)^p} \cdot \frac{1}{\big((x - x_i)^2 + (y - y_i)^2 + d e^{\gamma(M_i - M_c)}\big)^q}
$$

ETAS naturally captures secondary clustering (like an $M5.5$ aftershock triggering its own burst of $M3$ events).

### 3.2 Our Proposed Hybrid Physics + ML Architecture

The primary hybrid is a **stacked Poisson model**. It does not ask one tree ensemble to re-learn Omori decay or ETAS triggering from scratch. Instead, it receives the fitted Omori/RJ and ETAS rate forecasts as features, alongside the causal sequence features, and learns where each physics model is biased:

$$
\hat{\lambda}_{\text{hybrid}}(x) = f_{\text{XGB}}\big(x,\ \hat{\lambda}_{\text{Omori}}(x),\ \hat{\lambda}_{\text{ETAS}}(x),\ \hat{\lambda}_{\text{RJ-89}}(x),\ \hat{\lambda}_{\text{Poisson}}(x)\big)
$$

- The XGBoost objective is **Poisson count loss**, so the output is a positive expected rate, not a log-residual.
- The physics forecasts used to train the hybrid are **out-of-fold** predictions from a grouped 5-fold split of the training sequences, so the ML model never sees an in-sample physics fit for its own training rows.
- The stacked hybrid is **not scalar-calibrated on validation**. A single validation scale inherits the same large-sequence sensitivity as the multiplicative ablation, and would have made the test overprediction worse.
- The validation split chooses boosting rounds and the NB dispersion; the test split is untouched.
- Because both physics priors are available, the model is less sensitive to the validation-era dominance of a few very large sequences. That failure mode is retained as an ablation.

**Ablation: multiplicative residual learning.** The original architecture multiplies one validation-selected physics prior by an ML correction:

$$
\hat{\lambda}_{\text{hybrid-mult}}(x) = \hat{\lambda}_{\text{physics}}(x) \cdot \exp\big(f_{\text{ML}}(x)\big), \qquad
f_{\text{ML}} \text{ is trained on } \ln\frac{y + 0.5}{\hat{\lambda}_{\text{physics}} + 0.5}
$$

- $\hat{\lambda}_{\text{physics}}(x)$ is the fitted **Omori/RJ or ETAS** rate selected on validation.
- $\exp(\cdot)$ guarantees a positive rate and reduces to the physics baseline when the correction is zero.
- The correction is clipped to $[-1.5, 1.5]$ and the rate is calibrated with a scalar Poisson MLE on validation.
- This ablation is reported separately; it is not the primary model.

```mermaid
flowchart LR
    A["Causal Inputs (Mainshock M, Depth + First 1 Day Activity)"] --> C["Feature Engineering (n_1d, max_M_1d, b_local, ...)"]
    A --> B1["Omori/RJ MLE rate λ_Omori"]
    A --> B2["ETAS MLE rate λ_ETAS"]
    B1 --> D["Stacked Poisson XGBoost (primary)"]
    B2 --> D
    C --> D
    D --> E["Counts, P(N≥1), spatial KDE, GR magnitude"]
    B1 --> F["Multiplicative residual hybrid (ablation)"]
    B2 --> F
    C --> F
    F --> E
```

---

## 4. Catalogue Completeness ($M_c$) & Data Preparation

Immediately after a large mainshock, seismic waveforms overlap on seismograms and stations saturate. Smaller aftershocks ($M2.5$–$M3.5$) are **missed by the network** for hours. This is called **early aftershock catalogue incompleteness** ($M_c(t)$).

![Catalogue Completeness and Omori Decay](figures/01_omori_decay_and_completeness.png)

- **How to measure $M_c$:** Plot the frequency-magnitude distribution and use the **Maximum Curvature (MAXC)** method—the magnitude bin with the highest event count—and add the Woessner–Wiemer **+0.2** safety correction. The pipeline also fits the Aki–Utsu $b$-value and runs a **Wiemer–Wyss MLE/GOF cross-check** (select the smallest $M_c$ with goodness-of-fit $R = 1-\mathrm{KS} \ge 0.90$).
- **Mc guard:** For this California catalog the pipeline uses $M_c = \max(M_{\mathrm{MAXC}} + 0.2,\ 2.5)$, then raises it to the MLE/GOF value if that is more than 0.2 units higher. The minimum of 2.5 prevents the model from claiming completeness below the regional network's reliable detection floor.
- **How to avoid being fooled by $M_c(t)$:** Either (a) start your forecast target window after the worst early saturation (the pipeline uses the **first day as causal features only** and starts scoring at $t > 1$ day), or (b) evaluate $M \ge 3.5$ / $M \ge 4.0$ separately where completeness holds earlier. A per-sequence $M_c(t)$ table is written to `pipeline/data/mc_t.csv` and plotted in `pipeline/outputs/plots/09_mc_diagnostics.png`.

---

## 5. Evaluation Methodology

### 5.1 Chronological Train / Validation / Test Split (Zero Leakage)

**Never randomly split individual earthquakes.** If an aftershock at $t = 2\text{ days}$ is in `train` and an aftershock from the same sequence at $t = 2.1\text{ days}$ is in `test`, your model memorizes that sequence's productivity—causing severe data leakage.

- **Split by independent sequence** (grouped via Gardner–Knopoff space-time windows) in **strict chronological order**:
  - **70% Training:** Fit RJ/ETAS parameters, $b$-value, physics priors, and ML models.
  - **15% Validation:** Tune hyperparameters and early stopping, select the multiplicative ablation's physics prior, and estimate NB dispersion / calibration.
  - **15% Testing:** Final untouched evaluation.
- **7-day embargo:** The cut points are chosen so that no validation sequence starts within 7 days of the last training mainshock (and likewise for test). This prevents a long sequence from straddling a split boundary.
- **Horizons:** Because the first day is causal-only, the evaluated target windows are **days 1–2, 1–3, and 1–7**. A 1-day horizon would be empty.
- **Out-of-fold physics:** The stacked hybrid is trained on grouped 5-fold out-of-fold Omori/RJ and ETAS forecasts, so its training features are not in-sample fits. Test sequences never enter any fit or early-stopping decision.
- **Bonus for strong reports:** Use **rolling-origin evaluation** (expand the training window forward in time across multiple test eras).

### 5.2 Metrics for All Four Tasks

#### Task 1: Aftershock Occurrence (Binary: $N \ge 1$ vs. $N = 0$)
Convert predicted rate $\lambda$ to occurrence probability via $p = 1 - e^{-\lambda}$.

| Metric | Formula / Meaning | Why We Use It |
| :--- | :--- | :--- |
| **Precision** | $\frac{TP}{TP + FP}$ | Fraction of predicted active windows that had aftershocks |
| **Recall** | $\frac{TP}{TP + FN}$ | Fraction of actual active windows we caught |
| **F1-Score** | $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Harmonic balance of precision and recall |
| **PR-AUC** | Area under Precision–Recall curve | Far more informative than ROC-AUC under class imbalance |
| **Brier Score** | $BS = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$ | Proper scoring rule for probability calibration (lower is better) |

#### Task 2: Aftershock Frequency (Counts)
Compare observed count $y_i$ against predicted expected count $\hat{y}_i = \lambda_i$:

$$
\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}
$$

Also compute **Poisson Log-Likelihood** and **Poisson Deviance**.

![Actual vs Predicted Counts](figures/02_actual_vs_predicted_counts.png)

> **Overdispersion Caveat ([Harte, 2015](https://academic.oup.com/gji/article/201/2/711/567209)):** Real aftershock counts have higher variance than a Poisson distribution ($\text{Var}(Y) > \mathbb{E}[Y]$). A Poisson likelihood is fine for comparing rate models fairly, but when estimating uncertainty intervals, check a **Negative Binomial** likelihood as well.

#### Task 3: Spatial Forecasting ($0.1^\circ \times 0.1^\circ$ Grid)
Divide the mainshock-centered region into $0.1^\circ \times 0.1^\circ$ cells. Evaluate with **Spatial Log-Likelihood**, **PR-AUC**, **Hit Rate in top-k% cells**, and the **Molchan Error Diagram** ([Zechar & Jordan, 2008](https://arxiv.org/html/0807.2533v1)):

- **Molchan Diagram:** Plots **Miss Rate** ($\nu = 1 - \text{Hit Rate}$) against **Alarm Fraction** ($\tau = \text{fraction of space-time under alarm}$). A random model sits on the diagonal $\tau + \nu = 1$. Curves bowed deeply toward $(0, 0)$ achieve high detection with minimal false-alarm area.
- **Grid Resolution Warning ([NHESS, 2023](https://nhess.copernicus.org/articles/23/2683/2023/)):** If fewer than 5%–8% of grid cells contain earthquakes, ROC-AUC becomes noisy; use **MCC-F1 curves**, **PR-AUC**, or adaptive **Quadtree** grids.

| Spatial Probability Forecast | Molchan Error Diagram |
| :---: | :---: |
| ![Spatial Probability Heatmap](figures/03_spatial_probability_heatmap.png) | ![Molchan Diagram](figures/05_molchan_diagram.png) |

#### Task 4: Magnitude Prediction
Predict a **magnitude distribution** (not a single point estimate) using Gutenberg–Richter $P(M \ge m \mid M \ge M_c) = 10^{-b(m - M_c)}$ or ML-adjusted $b$-values. Evaluate **Magnitude-bin Log-Likelihood**, **Brier Score for $P(M \ge 4.0)$**, and **Reliability / Calibration Curves**.

![Calibration and Precision-Recall Curves](figures/04_calibration_and_pr_curves.png)

> **Note on figures:** the images under `figures/` are conceptual guide illustrations. The pipeline generates its own real-data diagnostics under `pipeline/outputs/plots/` and interactive maps under `pipeline/outputs/maps/`.

### 5.3 Information Gain ($IG$ & $IGPE$)

The gold-standard summary metric in earthquake forecasting ([pyCSEP Theory](https://docs.cseptesting.org/getting_started/theory.html)):

$$
IG = LL_{\text{model}} - LL_{\text{baseline}}, \qquad IGPE = \frac{LL_{\text{model}} - LL_{\text{baseline}}}{N_{\text{events}}}
$$

- $IG > 0$: Your model outperforms the baseline.
- $IG = 0$: Equal skill.
- $IG < 0$: Baseline wins.

![Cumulative Information Gain Comparison](figures/06_information_gain_comparison.png)

---

## 6. CSEP-Style Consistency Tests & Significance Testing

In the **Collaboratory for the Study of Earthquake Predictability (CSEP)** ([Mizrahi et al., 2024](https://pubs.usgs.gov/publication/70270090); [pyCSEP](https://docs.cseptesting.org/getting_started/theory.html)), a model is tested for *consistency* against simulated catalogs drawn from its own forecast:

| CSEP Test | What It Checks | Pass Condition |
| :--- | :--- | :--- |
| **N-test** (Number) | Does total predicted count match observed $N_{\text{obs}}$? | $\delta_1 = P(N_{\text{sim}} \ge N_{\text{obs}})$ and $\delta_2 = P(N_{\text{sim}} \le N_{\text{obs}})$ both $> 0.025$ |
| **L-test** (Likelihood) | Is the joint log-likelihood consistent with simulations? | $\gamma = P(LL_{\text{sim}} \le LL_{\text{obs}}) > 0.05$ |
| **CL-test** (Conditional L) | Same as L-test, but conditioned on $N_{\text{obs}}$ | Isolates spatial/magnitude shape from total count error |
| **S-test** (Spatial) | Does spatial distribution match observed locations? | Spatial quantile $\zeta > 0.05$ |
| **M-test** (Magnitude) | Does magnitude distribution match observed magnitudes? | Magnitude quantile $\kappa > 0.05$ |
| **T-test / Paired Bootstrap** | Is $IGPE > 0$ statistically significant? | 95% CI of $\Delta IGPE$ excludes $0$ ($p < 0.05$) |

**Why Significance Testing Matters:** With only 15–25 test sequences, one outlier sequence can make $IGPE$ look positive by luck. Always run a **paired bootstrap** (resampling test sequences 2,000x) and report the **95% confidence interval** on $IGPE$.

---

## 7. Full Runnable Evaluation Pipeline

The `pipeline/` folder is a complete, modular implementation. It downloads a dense California catalog, estimates completeness, builds independent sequences, fits every baseline and the hybrid model, evaluates all four forecast tasks with CSEP-style tests, and produces figures and interactive maps.

```mermaid
flowchart TD
    A["01_download_usgs.py: USGS ComCat, California 2000-2024, M>=2.0, monthly chunks + retries"] --> B["02_identify_sequences.py: MAXC+0.2 / MLE-GOF Mc, Gardner-Knopoff, all M>=4.5 mainshocks, 7-day-embargo split"]
    B --> C["03_baselines_and_hybrid.py: Poisson, RJ-89, Omori/RJ MLE, temporal ETAS MLE, RF, XGBoost, stacked Hybrid physics+ML, multiplicative ablation"]
    C --> D["04_evaluate_csep.py: counts, occurrence, per-horizon CSEP N/L/CL/S/M, Molchan, cluster-bootstrap IGPE"]
    D --> E["05_plot_results.py: 10 diagnostic figures"]
    D --> F["06_folium_maps.py: California overview + per-sequence maps"]
    D --> G{"IGPE > 0, 95% CI excludes 0, CSEP not rejected?"}
    G -->|Yes| H["Document and present"]
    G -->|No| I["Per-sequence error analysis and feature refinement"]
    I --> C
```

### 7.1 Quick start (local)

Run from `pipeline/`:

```bash
pip install -r requirements.txt
python 01_download_usgs.py --start-year 2000 --end-year 2024 --min-mag 2.0
python 02_identify_sequences.py
python 03_baselines_and_hybrid.py
python 04_evaluate_csep.py
python 05_plot_results.py
python 06_folium_maps.py
python 07_validation_report.py
```

The downloader caches each monthly chunk in `data/raw/`, so an interrupted run resumes without re-downloading. `--force` refreshes the cache.

### 7.2 Google Colab (ephemeral `/content` only)

Open `pipeline/colab_pipeline.ipynb` in Colab and run the cells top to bottom. It installs the minimal dependencies, runs the pipeline scripts, displays every figure and the interactive maps, and optionally zips the outputs for download. No Google Drive mount and no persistent storage are required. Set `RUN_FULL = False` in the download cell for a quick 2018–2024 test.

### 7.3 Headline results from the full 2000–2024 run

The reference run uses 160 independent sequences and 35,928 events at or above Mc = 2.50 (112 train / 24 validation / 24 test sequences). On the untouched 2021–2024 test set:

| Model | 2-day MAE | 2-day Poisson LL | 3-day MAE | 3-day Poisson LL | 7-day MAE | 7-day Poisson LL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ETAS (MLE) | 1.50 | -37.5 | 2.13 | -49.1 | 4.83 | -100.2 |
| XGBoost / RF fallback | 1.52 | -38.0 | 2.07 | -42.3 | 3.78 | -64.1 |
| **Hybrid physics + ML (primary)** | **1.09** | **-31.3** | **1.35** | **-35.0** | **3.13** | -65.2 |
| Multiplicative hybrid (ablation) | 3.27 | -73.0 | 5.04 | -104.1 | 10.82 | -192.9 |

- The stacked hybrid is the best model on MAE at every horizon and the best on Poisson LL at 2 and 3 days. At 7 days it is essentially tied with plain XGBoost on LL (-65.2 vs -64.1) but has lower MAE and a better overdispersion-robust NB LL.
- IGPE relative to ETAS is positive at all horizons (+0.113, +0.164, +0.195), but the 95% cluster-bootstrap intervals include zero. With 24 test sequences the study is underpowered for a significance claim.
- The hybrid passes the N, L, and CL tests at 2 and 3 days. At 7 days N and CL pass but L is rejected (gamma ≈ 0.000), concentrated in a single underpredicted M5.25 sequence; dropping that sequence raises gamma to 0.021, still below 0.05. This is reported as a finding rather than tuned away.
- The multiplicative ablation fails badly on the lower-productivity test era, which is the main empirical argument for the stacked architecture.
- `VALIDATION_REPORT.md` records 13 of 16 acceptance checks passing; the three failures are the IGPE confidence interval including zero, the 7-day L-test, and the 7-day Poisson-LL comparison against plain XGBoost.

### 7.4 What each script does

| Script | Main output | Notes |
| :--- | :--- | :--- |
| `01_download_usgs.py` | `data/california_catalog.csv`, `data/download_metadata.json`, `data/raw/` | M >= 2.0, 2000–2024, monthly chunks, offset pagination, retries, NaN-safe quality filters, cache/resume |
| `02_identify_sequences.py` | `data/sequences.csv`, `data/sequence_summary.csv`, `data/catalog_metadata.json`, `data/mc_candidates.csv`, `data/mc_t.csv` | MAXC+0.2 with bootstrap CI, MLE/GOF cross-check, Mc guard, all independent M >= 4.5 mainshocks (including zero/low aftershocks), 70/15/15 chronological split with 7-day embargo |
| `03_baselines_and_hybrid.py` | `data/model_predictions.csv`, `data/spatial_predictions.csv`, `data/magnitude_predictions.csv`, `data/model_params.json` | Poisson, RJ-89 generic, Omori/RJ Poisson-MLE, temporal ETAS MLE, Random Forest, XGBoost, stacked Hybrid physics+ML (primary), multiplicative residual ablation; grouped OOF physics features; NB dispersion learned on validation |
| `04_evaluate_csep.py` | `data/evaluation_summary.csv`, `evaluation_csep.csv`, `evaluation_igpe.csv`, `evaluation_spatial*.csv`, `evaluation_magnitude.csv`, `test_predictions.csv` | Per-horizon metrics, N/L/CL/S/M tests, Molchan area, top-k hit rate, 2,000-sample cluster bootstrap |
| `05_plot_results.py` | `outputs/plots/01_*.png` … `10_*.png` | Model comparison, observed vs predicted, calibration/PR, CSEP heatmaps, chronological cumulative IG, spatial skill, GR fit, feature importance, Mc(t), stacked decay |
| `06_folium_maps.py` | `outputs/maps/overview.html`, `outputs/maps/sequences/seq_<id>.html`, `index.html` | Interactive overview and per-test-sequence maps with early/target aftershocks and KDE forecast |
| `07_validation_report.py` | `VALIDATION_REPORT.md` | Regenerates the audit/report from the output CSVs: split gaps, leakage checks, CSEP pass rates, and the acceptance checklist |

### 7.5 Important output columns

- `evaluation_summary.csv`: `model`, `horizon_days`, `MAE`, `RMSE`, `Poisson_LL`, `NB_LL`, `PR_AUC`, `Brier`, `Brier_Skill`, `IGPE_vs_Poisson`, `IGPE_vs_ETAS` and their 95% cluster-bootstrap CIs.
- `evaluation_csep.csv`: `N_delta1`, `N_delta2`, `L_gamma`, `CL_gamma` and pass flags.
- `evaluation_spatial.csv`: per-sequence spatial LL, PR-AUC, top-5%/top-10% hit rate, Molchan area; `evaluation_spatial_pooled.csv` adds the pooled S-test.
- `evaluation_magnitude.csv`: magnitude-bin LL, Brier scores for P(M >= 4), observed vs expected M >= 4 and M >= 5 counts, and the M-test quantile.
- `model_params.json`: Mc, global b and CI, fitted RJ and ETAS parameters, stacked hybrid feature list and OOF fold count, multiplicative ablation prior and calibration scale, and feature importances.

### 7.6 Runtime and dependency notes

- Full 2000–2024 run: roughly 20–35 minutes on a free Colab CPU. The grouped out-of-fold ETAS fits and the two ML models dominate.
- `xgboost` is listed in `requirements.txt` but the code automatically falls back to `RandomForestRegressor` if it is unavailable (`--no-oof` uses in-sample physics features for a faster smoke test).
- The pipeline uses only NumPy, pandas, SciPy, scikit-learn, XGBoost, Matplotlib, requests, Folium, and branca. No pyCSEP dependency.
- See `pipeline/VALIDATION_REPORT.md` for the validation checklist, the exact acceptance thresholds, and the latest full-run metrics.

---

## 8. Common Pitfalls to Avoid

1. **Random Event-Level Splitting:** Leaks aftershocks from the same sequence across train/test and inflates metrics artificially.
2. **Ignoring Early Incompleteness $M_c(t)$:** Training on the first hours after a mainshock without accounting for missed small events biases Omori $c$ and $p$ parameters. This pipeline uses day 0–1 only as causal features and scores from day 1 onward.
3. **Reporting Accuracy on Rare Grids:** Always pair PR-AUC, Brier score, and Molchan diagrams with class prevalence.
4. **Tuning on the Test Set:** Keep the final 15% chronological sequences untouched until all hyperparameters are frozen.
5. **Unbounded ML Rate Predictions:** Tree models predicting raw counts can output negatives or fail to extrapolate on $M7+$ mainshocks. The stacked hybrid uses a Poisson objective, which keeps rates non-negative; the multiplicative ablation uses $\hat{\lambda}_{\text{physics}} \cdot \exp(f_{\text{ML}})$ to guarantee positivity.
6. **Claiming Deterministic Prediction:** Always frame outputs as **probabilistic forecasts** with uncertainty bounds.

---

## 9. 2–3 Week Project Roadmap (5 Members, 2–5 hrs/day)

| Member Role | Week 1: Data & Classical Baselines | Week 2: Hybrid Model & CSEP Eval | Week 3 (Buffer): Significance & Report |
| :--- | :--- | :--- | :--- |
| **1. Data & Completeness Lead** | Run `01_download_usgs.py`, compute $M_c$ via MAXC, build Gardner–Knopoff sequences & 70/15/15 split | Build $0.1^\circ \times 0.1^\circ$ spatial grids & first-day causal features | Sensitivity check ($M \ge 2.5$ vs $M \ge 3.5$) & data documentation |
| **2. Classical Baselines Lead** | Implement & fit Poisson, Gutenberg–Richter ($b$-value), Omori–Utsu, and Reasenberg–Jones | Implement ETAS baseline & verify parameter stability on validation set | Benchmark table & baseline error analysis |
| **3. Hybrid Physics + ML Lead** | Train standalone Random Forest & XGBoost baselines on causal features | Build the stacked Hybrid $f_{\text{XGB}}(x,\lambda_{\text{Omori}},\lambda_{\text{ETAS}})$ model and the multiplicative ablation; tune regularization | Feature importance (gain/SHAP) & ablation study (Physics vs ML vs Hybrid) |
| **4. Evaluation & CSEP Lead** | Set up `04_evaluate_csep.py` (MAE, RMSE, PR-AUC, Brier, Poisson LL) | Run CSEP N-test, L-test, Molchan diagram & Information Gain ($IGPE$) | Run 2,000-sample paired bootstrap CI & rolling-origin check |
| **5. Visualization & Report Lead** | Draft project outline & verify figure templates | Generate real plots via `05_plot_results.py` for all 4 tasks | Assemble final report/slides, glossary, and GitHub README |

---

## 10. Verified Research References

1. Mizrahi, L., et al. (2024). *Developing, testing, and communicating earthquake forecasts: Current practices and future directions*. Reviews of Geophysics / USGS Publications Warehouse. [USGS Publication 70270090](https://pubs.usgs.gov/publication/70270090)
2. CSEP Collaboration. *Theory of CSEP Tests — pyCSEP Documentation*. [pyCSEP Theory Guide](https://docs.cseptesting.org/getting_started/theory.html)
3. Asayesh, B. M., et al. (2023). *Towards improving the spatial testability of aftershock forecast models*. Natural Hazards and Earth System Sciences (NHESS), 23, 2683–2697. [NHESS Article](https://nhess.copernicus.org/articles/23/2683/2023/)
4. Harte, D. S. (2015). *Log-likelihood of earthquake models: evaluation of models and forecasts*. Geophysical Journal International, 201(2), 711–723. [Oxford Academic GJI](https://academic.oup.com/gji/article/201/2/711/567209)
5. U.S. Geological Survey (USGS). *Operational Aftershock Forecast Overview & Scientific Background (Reasenberg–Jones & ETAS)*. [USGS OAF Overview](https://earthquake.usgs.gov/data/oaf/overview.php) | [USGS OAF Background](https://earthquake.usgs.gov/data/oaf/background.php)
6. Zechar, J. D., & Jordan, T. H. (2008). *Testing alarm-based earthquake predictions (Molchan Error Diagrams)*. [arXiv:0807.2533](https://arxiv.org/html/0807.2533v1)

---

## 11. Glossary

- **$b$-value:** Slope of the Gutenberg–Richter magnitude-frequency distribution (typically $\approx 1.0$); lower $b$-values mean a higher proportion of large earthquakes.
- **Brier Score:** Mean squared error of predicted probabilities against binary outcomes ($0$ is perfect).
- **CSEP:** Collaboratory for the Study of Earthquake Predictability—the international standard framework for prospective earthquake forecast testing.
- **ETAS:** Epidemic-Type Aftershock Sequence model; a self-exciting Hawkes point process where every earthquake can trigger further aftershocks.
- **Information Gain ($IG$ / $IGPE$):** Difference in log-likelihood between a candidate model and a baseline (total or divided by number of observed events $N$).
- **Magnitude of Completeness ($M_c$):** Lowest magnitude above which a seismic network reliably detects 100% of earthquakes.
- **Molchan Diagram:** Diagnostic plot of miss rate ($\nu$) vs. space-time alarm fraction ($\tau$) for evaluating spatial alarm skill.
- **Omori–Utsu Law:** Empirical power-law describing how aftershock rates decay with time $t$ after a mainshock: $\lambda(t) = K / (t + c)^p$.
- **Overdispersion:** When observed event counts have variance greater than their mean ($\text{Var}(Y) > \mathbb{E}[Y]$), violating strict Poisson assumptions.
- **Reasenberg–Jones (RJ) Model:** Operational USGS model combining Gutenberg–Richter magnitude scaling with Omori–Utsu temporal decay.
