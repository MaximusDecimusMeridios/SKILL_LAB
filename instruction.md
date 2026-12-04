# Team Instructions & Repository Guide (`instruction.md`)

This document explains how the repository is organized, how to clone and run the project **strictly locally without pushing to GitHub**, and how team members should pick the right files from `pipeline/` (`@pipeline`) and `pipeline/data/` (`@data`) when splitting tasks.

---

## 1. GitHub Setup & Local-Only Workflow (Do NOT Push)

The repository is hosted at:

- **GitHub Remote (`origin`):** `https://github.com/MaximusDecimusMeridios/SKILL_LAB.git`
- **Default Branch:** `main`

### 1.1 Clone the Repository Locally

```bash
git clone https://github.com/MaximusDecimusMeridios/SKILL_LAB.git
cd SKILL_LAB
```

### 1.2 Install Dependencies

```bash
cd pipeline
pip install -r requirements.txt
```

Core dependencies in `pipeline/requirements.txt`: `numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`, `scikit-learn>=1.3`, `xgboost>=2.0`, `matplotlib>=3.7`, `requests>=2.31`, `folium>=0.15`, and `branca>=0.7`. (If `xgboost` is unavailable, `03_baselines_and_hybrid.py` automatically falls back to `RandomForestRegressor`.)

### 1.3 Strict Local-Change Rule — Never Push to GitHub

All edits, data experiments, model runs, plots, and validation checks **must stay local on your machine**. **Do NOT run `git push`.**

Recommended local workflow:

```bash
# Create your own local working branch so main stays clean
git checkout -b local/<your-name>-<task>

# Inspect what you changed locally
git status
git diff

# Optional: save snapshots locally (NEVER push them to origin)
git add <files>
git commit -m "Local experiment: <short description>"
```

> **Important:** `pipeline/data/` (including `pipeline/data/raw/`), `pipeline/outputs/`, and `pipeline/VALIDATION_REPORT.md` are tracked in Git. Re-running pipeline scripts will overwrite those local files—keep all modifications local and **never push** to `origin`.

---

## 2. GitHub Repository Structure

```text
SKILL_LAB/                              # Repository root
├── README.md                           # Project guide, math/seismology foundations, 5-member roadmap & headline results
├── earthquake_aftershock_guide.md      # Conceptual reference guide
├── instruction.md                      # This file: team file-routing & local Git workflow
├── figures/                            # 6 conceptual guide figures (referenced by README.md)
│   ├── 01_omori_decay_and_completeness.png
│   ├── 02_actual_vs_predicted_counts.png
│   ├── 03_spatial_probability_heatmap.png
│   ├── 04_calibration_and_pr_curves.png
│   ├── 05_molchan_diagram.png
│   └── 06_information_gain_comparison.png
└── pipeline/                           # @pipeline: executable code, utils, data, outputs & validation report
    ├── requirements.txt                # Python dependencies
    ├── colab_pipeline.ipynb            # End-to-end Colab notebook (ordered Sections 0–9 matching steps 01–07)
    ├── VALIDATION_REPORT.md            # Auto-generated validation audit & acceptance checklist (step 07)
    ├── utils.py                        # Merged shared library (seismology/physics, model builders, CSEP/eval metrics)
    ├── 01_download_usgs.py             # Step 1: Download & quality-filter USGS California catalog (2000–2024)
    ├── 02_identify_sequences.py        # Step 2: Estimate Mc, decluster sequences (Gardner-Knopoff), 70/15/15 split
    ├── 03_baselines_and_hybrid.py      # Step 3: Train baselines, RF, XGBoost, stacked Hybrid & ablation; spatial/GR
    ├── 04_evaluate_csep.py             # Step 4: Evaluate held-out test set + CSEP consistency tests + bootstrap IGPE
    ├── 05_plot_results.py              # Step 5: Generate 10 diagnostic PNG plots under outputs/plots/
    ├── 06_folium_maps.py               # Step 6: Generate interactive Folium HTML maps under outputs/maps/
    ├── 07_validation_report.py         # Step 7: Regenerate pipeline/VALIDATION_REPORT.md from data/ outputs
    ├── data/                           # @data: raw/cleaned catalogs, predictions, eval CSVs, plotting inputs & logs
    │   ├── raw/                        # 300 cached monthly USGS CSVs (catalog_2000_01.csv ... catalog_2024_12.csv)
    │   ├── california_catalog.csv      # Merged & quality-filtered catalog (103,545 events)
    │   ├── download_metadata.json      # Download query bounds, quality filters & counts
    │   ├── download_log.txt            # Console log from 01_download_usgs.py
    │   ├── sequences.csv               # Declustered modeling events (14,966 events across 160 sequences)
    │   ├── sequence_summary.csv        # One row per sequence (160 sequences) with split & target counts
    │   ├── catalog_metadata.json       # Mc, b_global, split counts, embargo & window settings
    │   ├── mc_candidates.csv           # MLE/GOF candidate Mc table (mc, n, b, ks, R)
    │   ├── mc_t.csv                    # Time-varying Mc(t) diagnostics after M>=4.5 mainshocks
    │   ├── model_predictions.csv       # Train/val/test window features, targets & all 8 count model forecasts (480 rows)
    │   ├── spatial_predictions.csv     # 0.1° x 0.1° cell forecasts (kde, powerlaw, uniform; 80,460 rows)
    │   ├── magnitude_predictions.csv   # GR bin probabilities & expected counts (gr_global, gr_local; 48,960 rows)
    │   ├── model_params.json           # Fitted b, RJ, ETAS, hybrid configs, feature importances & split sizes
    │   ├── evaluation_summary.csv      # Count & occurrence metrics + IGPE CIs per model/horizon (24 rows)
    │   ├── evaluation_csep.csv         # CSEP N, L, CL test statistics & pass flags (24 rows)
    │   ├── evaluation_igpe.csv         # Cluster-bootstrap IG & IGPE vs Poisson and ETAS (48 rows)
    │   ├── evaluation_occurrence_calibration.csv  # Occurrence reliability curve bins (120 rows)
    │   ├── evaluation_spatial.csv      # Per-sequence spatial LL, PR-AUC, top-k hit rate, Molchan area (9 rows)
    │   ├── evaluation_spatial_pooled.csv          # Pooled 0.1° grid S-test results & Molchan area (9 rows)
    │   ├── evaluation_magnitude.csv    # Magnitude-bin LL, Brier P(M>=4), M4/M5 counts, CSEP M-test (6 rows)
    │   ├── test_predictions.csv        # Held-out test split subset of model_predictions.csv (72 rows)
    │   └── log*.txt                    # Reference run logs (log02.txt ... log07_stack.txt, log_oof_stack.txt)
    └── outputs/                        # Generated plots & interactive HTML maps
        ├── plots/                      # 01_model_comparison.png ... 10_aftershock_decay.png (from step 05)
        └── maps/                       # overview.html, index.html & sequences/seq_<id>.html (24 maps, step 06)
```

> **Path Convention:** Notice that `@pipeline` refers to `pipeline/`, and `@data` refers to `pipeline/data/`. Because all Python scripts default to relative paths like `data/...` and `outputs/...`, **always run commands from inside `pipeline/`** (`cd pipeline`).

---

## 3. Role of `@pipeline` vs. `@data`

- **`@pipeline` (`pipeline/`)** holds everything needed for **data handling, model training, evaluation, plotting, mapping, and validation**:
  - Numbered pipeline scripts (`01_` through `07_`) and the ordered notebook (`colab_pipeline.ipynb`)
  - Single merged shared utility module (`utils.py`)
  - Dependency specification (`requirements.txt`)
  - Generated audit report (`VALIDATION_REPORT.md`)

- **`@data` (`pipeline/data/`)** holds **all data artifacts produced and consumed between pipeline stages**:
  1. **Raw & cleaned catalogs / preprocessing outputs** (from steps `01` and `02`): monthly caches, filtered catalog, completeness tables, declustered sequences, and split metadata.
  2. **Model training outputs & fitted parameters** (from step `03`): count, spatial, and magnitude forecasts plus `model_params.json`.
  3. **Model evaluation & validation files** (from step `04`, consumed by `07_validation_report.py`): summary metrics, CSEP N/L/CL/S/M tests, cluster-bootstrap IGPE, calibration tables, and held-out test predictions.
  4. **Plotting & mapping inputs** (consumed by `05_plot_results.py` and `06_folium_maps.py`): evaluation CSVs, `test_predictions.csv`, `model_predictions.csv`, `spatial_predictions.csv`, `magnitude_predictions.csv`, `sequences.csv`, `sequence_summary.csv`, `mc_t.csv`, `mc_candidates.csv`, and `model_params.json`.
  5. **Run logs** (`download_log.txt`, `log02.txt` … `log07_stack.txt`, `log_oof_stack.txt`): saved stdout records from reference executions.

---

## 4. Detailed File Reference

### 4.1 Scripts & Modules in `@pipeline` (`pipeline/`)

| File | Purpose | Reads from `@data` | Writes to |
| :--- | :--- | :--- | :--- |
| `01_download_usgs.py` | Fetches California $M \ge 2.0$ earthquakes (2000–2024) from USGS ComCat in monthly chunks with offset pagination, retries, caching, and quality filters | `raw/catalog_YYYY_MM.csv` (cache if present) | `data/raw/`, `data/california_catalog.csv`, `data/download_metadata.json` |
| `02_identify_sequences.py` | Estimates $M_c$ (`MAXC+0.2` + MLE/GOF cross-check with `2.5` guard), computes $M_c(t)$, declusters $M \ge 4.5$ mainshock sequences via Gardner–Knopoff, applies 70/15/15 chronological split with 7-day embargo | `california_catalog.csv` | `data/sequences.csv`, `data/sequence_summary.csv`, `data/catalog_metadata.json`, `data/mc_t.csv`, `data/mc_candidates.csv` |
| `03_baselines_and_hybrid.py` | Builds causal day `0–1` features & day `1–2`/`1–3`/`1–7` targets; trains Poisson, RJ-89, Omori/RJ MLE, temporal ETAS MLE, RF, XGBoost, 5-fold grouped OOF stacked Hybrid (primary), and multiplicative residual Hybrid (ablation); generates spatial & GR magnitude grids | `sequences.csv`, `california_catalog.csv`, `catalog_metadata.json` | `data/model_predictions.csv`, `data/spatial_predictions.csv`, `data/magnitude_predictions.csv`, `data/model_params.json` |
| `04_evaluate_csep.py` | Evaluates held-out test split: count/occurrence metrics, NB dispersion (fit on val), 2,000-sample cluster-bootstrap IGPE, CSEP N/L/CL/S/M tests, Molchan area, top-$k$ hit rates, calibration bins | `model_predictions.csv`, `spatial_predictions.csv`, `magnitude_predictions.csv`, `model_params.json` | `data/evaluation_summary.csv`, `data/evaluation_csep.csv`, `data/evaluation_igpe.csv`, `data/evaluation_occurrence_calibration.csv`, `data/evaluation_spatial.csv`, `data/evaluation_spatial_pooled.csv`, `data/evaluation_magnitude.csv`, `data/test_predictions.csv` |
| `05_plot_results.py` | Generates 10 diagnostic PNG figures | `evaluation_summary.csv`, `evaluation_csep.csv`, `evaluation_spatial.csv`, `magnitude_predictions.csv`, `test_predictions.csv`, `sequences.csv`, `mc_t.csv`, `mc_candidates.csv`, `model_params.json` | `outputs/plots/01_*.png` … `10_*.png` |
| `06_folium_maps.py` | Builds interactive California overview map, sequence index, and per-sequence forecast maps (default: `test` split at 7-day horizon) | `sequences.csv`, `sequence_summary.csv`, `spatial_predictions.csv`, `model_predictions.csv`, `model_params.json` | `outputs/maps/overview.html`, `outputs/maps/index.html`, `outputs/maps/sequences/seq_<id>.html` |
| `07_validation_report.py` | Audits splits/embargo, leakage, metrics, CSEP pass rates & 16 acceptance checks directly from output files | `download_metadata.json`, `catalog_metadata.json`, `model_params.json`, `evaluation_*.csv`, `sequence_summary.csv`, `test_predictions.csv`, `model_predictions.csv` | `pipeline/VALIDATION_REPORT.md` |
| `utils.py` | Single merged utility module with 3 sections:<br>**Part 1 (Seismology & Grids):** `haversine_km`, `gk_distance_km`, `gk_time_days`, `estimate_mc_maxc*`, `estimate_mc_mle_gof`, `estimate_b_value*`, `omori_integral`, `rj_expected_count`, `etas_*`, `local_grid`, `kde_grid`, `powerlaw_grid`, `uniform_grid`<br>**Part 2 (Modeling & Builders):** `build_sequence_windows`, `fit_rj_params`, `fit_etas_sequences`, `etas_predict_windows`, `fit_gr`, `gr_probabilities`, `gr_p_ge`, `build_spatial_forecasts`, `build_magnitude_forecasts`<br>**Part 3 (Evaluation & CSEP):** `estimate_nb_dispersion`, `evaluate_counts`, `evaluate_occurrence`, `molchan_curve`, `hit_rate_topk`, `evaluate_spatial`, `evaluate_magnitude`, `csep_n_test`, `csep_l_test`, `csep_cl_test`, `csep_s_test`, `csep_m_test`, `cluster_bootstrap_igpe`, `calibration_table`, `csep_pass_flags` | Imported by `02`, `03`, `04`, `05`, `07` | — |

### 4.2 Data Files in `@data` (`pipeline/data/`)

#### A. Data Cleaning, Catalogs & Sequence Processing
- `raw/catalog_2000_01.csv` … `raw/catalog_2024_12.csv` — 300 raw monthly USGS ComCat query caches.
- `california_catalog.csv` — Combined, deduplicated, quality-filtered catalog (`103,545` events; `id, time, latitude, longitude, depth, mag, magType, place, nst, gap, dmin, rms, horizontalError, depthError, magError, magNst, status, type`).
- `download_metadata.json` & `download_log.txt` — Bounding box (`32°–42°N`, `-125° to -114°W`), quality filters, event counts, and download log.
- `sequences.csv` — Modeling events ($M \ge 2.50$) assigned to independent Gardner–Knopoff sequences (`14,966` events across `160` sequences, with `seq_id`, `is_mainshock`, `rel_days`, `dist_km`, `split`, `mainshock_time`).
- `sequence_summary.csv` — One row per sequence (`160` rows) with mainshock metadata, `n_early_1d`, `n_target_2d`, `n_target_3d`, `n_target_7d`, `n_m4_target_7d`, `n_m5_target_7d`, `max_target_mag_7d`, and `split` (`112 train / 24 val / 24 test`).
- `catalog_metadata.json` — Completeness $M_c = 2.50$ (`mc_maxc = 2.2`, `mc_mle = 2.0`), global $b$-value, embargo (`7.0` days), horizons (`[2.0, 3.0, 7.0]`), and split indices.
- `mc_candidates.csv` — Candidate $M_c$ scan table (`mc, n, b, ks, R`) for Wiemer–Wyss MLE/GOF cross-check.
- `mc_t.csv` — Early time-dependent completeness $M_c(t)$ estimates after $M \ge 4.5$ mainshocks.

#### B. Model Training Outputs & Parameters
- `model_predictions.csv` — `480` rows (`160` sequences × `3` horizons) containing causal features, observed targets (`y_count`, `y_occur`, `y_m4_count`, `y_m5_count`, `max_target_mag`), local/global GR $P(M \ge 4/5)$, and all 8 count model columns (`pred_poisson`, `pred_rj_generic`, `pred_omori`, `pred_etas`, `pred_rf`, `pred_xgb`, `pred_hybrid`, `pred_hybrid_mult`).
- `spatial_predictions.csv` — `80,460` $0.1^\circ \times 0.1^\circ$ grid cell predictions across `kde`, `powerlaw`, and `uniform` (`pred_rate`, `pred_prob_at_least_one`, `obs_count`).
- `magnitude_predictions.csv` — `48,960` magnitude-bin rows across `gr_global` and `gr_local` (`m_bin`, `pred_prob`, `pred_count`, `obs_count`, `p_m4`, `p_m5`).
- `model_params.json` — Training $b$-value (`0.837` + 95% CI), `rj_generic`, `rj_fitted`, `etas` parameters, `hybrid` & `hybrid_multiplicative` specs, feature lists, feature importances, and split window counts.

#### C. Model Evaluation, Validation & Plotting Files
- `evaluation_summary.csv` — Count & occurrence metrics (`MAE`, `RMSE`, `Poisson_LL`, `NB_LL`, `Poisson_Deviance`, `Precision`, `Recall`, `F1`, `PR_AUC`, `Brier`, `Brier_Skill`, `IG`/`IGPE` vs Poisson & ETAS with 95% CIs and p-values).
- `evaluation_csep.csv` — CSEP `N_delta1`, `N_delta2`, `L_gamma`, `CL_gamma`, and `N_pass`, `L_pass`, `CL_pass` flags.
- `evaluation_igpe.csv` — Cluster-bootstrap IGPE comparisons (`2,000` sequence resamples) vs Poisson and ETAS.
- `evaluation_occurrence_calibration.csv` — Binned reliability curve coordinates (`mean_pred`, `observed`, `n`, `model`, `horizon_days`).
- `evaluation_spatial.csv` — Per-sequence spatial skill (`mean_Spatial_LL`, `mean_Spatial_PR_AUC`, `mean_HitRate_top5`, `mean_HitRate_top10`, `mean_Molchan_Area`).
- `evaluation_spatial_pooled.csv` — Pooled $0.1^\circ$ grid CSEP S-test (`S_zeta`, `S_obs`, `S_pass`, `Molchan_Area`).
- `evaluation_magnitude.csv` — `Magnitude_Bin_LL`, `mean_Brier_P_M4_Event`, `mean_Brier_P_M4_Sequence`, observed vs expected $M \ge 4$ and $M \ge 5$ counts, and CSEP M-test (`M_kappa`, `M_pass`).
- `test_predictions.csv` — Held-out `test` split (`72` rows = `24` sequences × `3` horizons), used heavily by `05_plot_results.py` and `07_validation_report.py`.
- `log02.txt` … `log07_stack.txt`, `log_oof_stack.txt` — Captured terminal summaries from previous runs (`*_stack.txt` corresponds to the current stacked-hybrid pipeline).

---

## 5. Task-Splitting Guide: Which Files Each Team Member Should Pick

When dividing work across the team (matching the 5 roles in `README.md`), assign both the **code files in `@pipeline`** and the **exact input/output files in `@data`**:

| Team Role | Tasks Owned | Pick from `@pipeline` (`pipeline/`) | Pick from `@data` (`pipeline/data/`) |
| :--- | :--- | :--- | :--- |
| **1. Data & Completeness Lead** | USGS download, quality filters, $M_c$ (`MAXC+0.2` & MLE/GOF), $M_c(t)$, Gardner–Knopoff declustering, chronological split & 7-day embargo | `01_download_usgs.py`<br>`02_identify_sequences.py`<br>`utils.py` (Part 1: geometry, GK, $M_c$, $b$-value) | **Inputs:** `raw/catalog_*.csv`, `california_catalog.csv`<br>**Outputs:** `download_metadata.json`, `sequences.csv`, `sequence_summary.csv`, `catalog_metadata.json`, `mc_candidates.csv`, `mc_t.csv`, `log02.txt` |
| **2. Classical Baselines Lead** | Poisson baseline, Gutenberg–Richter ($b$-value), RJ-89, Omori/RJ MLE, temporal ETAS MLE, spatial KDE/power-law grids | `03_baselines_and_hybrid.py` (baseline & spatial/mag parts)<br>`utils.py` (Part 1 Omori/RJ/ETAS/grids & Part 2 fitters/builders) | **Inputs:** `sequences.csv`, `california_catalog.csv`, `catalog_metadata.json`<br>**Outputs:** `model_predictions.csv` (`pred_poisson`, `pred_rj_generic`, `pred_omori`, `pred_etas`), `spatial_predictions.csv`, `magnitude_predictions.csv`, `model_params.json` |
| **3. Hybrid Physics + ML Lead** | Causal feature engineering, Random Forest, XGBoost, 5-fold grouped OOF physics priors, stacked Poisson Hybrid (primary) & multiplicative ablation | `03_baselines_and_hybrid.py` (ML & hybrid sections)<br>`utils.py` (Part 2: `build_sequence_windows`) | **Inputs:** `sequences.csv`, `california_catalog.csv`, `catalog_metadata.json`<br>**Outputs:** `model_predictions.csv` (`pred_rf`, `pred_xgb`, `pred_hybrid`, `pred_hybrid_mult`), `model_params.json` (`hybrid*`, `feature_importance`), `log_oof_stack.txt`, `log03_stack.txt` |
| **4. Evaluation & Validation Lead** | Count/occurrence/spatial/magnitude metrics, NB dispersion, CSEP N/L/CL/S/M tests, Molchan, cluster-bootstrap IGPE, `VALIDATION_REPORT.md` audit | `04_evaluate_csep.py`<br>`07_validation_report.py`<br>`utils.py` (Part 3: metrics, CSEP tests, bootstrap)<br>`VALIDATION_REPORT.md` | **Inputs:** `model_predictions.csv`, `spatial_predictions.csv`, `magnitude_predictions.csv`, `model_params.json`, `catalog_metadata.json`, `sequence_summary.csv`<br>**Outputs:** `evaluation_summary.csv`, `evaluation_csep.csv`, `evaluation_igpe.csv`, `evaluation_occurrence_calibration.csv`, `evaluation_spatial.csv`, `evaluation_spatial_pooled.csv`, `evaluation_magnitude.csv`, `test_predictions.csv`, `log04_stack.txt`, `log07_stack.txt` |
| **5. Plotting, Maps & Docs Lead** | 10 diagnostic PNGs, Folium overview & sequence HTML maps, Colab notebook, project docs & presentation | `05_plot_results.py`<br>`06_folium_maps.py`<br>`colab_pipeline.ipynb`<br>`../README.md` | **For plotting (`05`):** `evaluation_summary.csv`, `evaluation_csep.csv`, `evaluation_spatial.csv`, `magnitude_predictions.csv`, `test_predictions.csv`, `sequences.csv`, `mc_t.csv`, `mc_candidates.csv`, `model_params.json`<br>**For maps (`06`):** `sequences.csv`, `sequence_summary.csv`, `spatial_predictions.csv`, `model_predictions.csv`, `model_params.json` |

---

## 6. Running the Pipeline Locally (Exact Order)

### 6.1 Script Execution Order (`01` → `07`)

Always run from inside `pipeline/` in strict numerical order when running end to end (after installing `pip install -r requirements.txt`):

```bash
cd pipeline
python 01_download_usgs.py --start-year 2000 --end-year 2024 --min-mag 2.0
python 02_identify_sequences.py
python 03_baselines_and_hybrid.py
python 04_evaluate_csep.py
python 05_plot_results.py
python 06_folium_maps.py
python 07_validation_report.py
```

> **Do NOT run `utils.py` directly:** `utils.py` is a shared library module with no `main()` entry point. Just keep it inside `pipeline/` alongside `01`–`07`, and scripts `02`, `03`, `04`, `05`, and `07` import it automatically.

### 6.2 Running in Google Colab (`colab_pipeline.ipynb`)

1. **Package your local `pipeline/` folder first** (needed because local edits such as `utils.py` are not pushed to GitHub):
   ```powershell
   # Run from repository root (Windows PowerShell)
   Compress-Archive -Path pipeline -DestinationPath pipeline.zip -Force
   ```
2. **Open the notebook properly (do NOT paste raw `.ipynb` text into a cell):**
   - In Google Colab, choose **File → Upload notebook** and select `pipeline/colab_pipeline.ipynb`. Pasting `.ipynb` JSON into a Python cell causes `NameError: name 'null' is not defined`.
   - Upload `pipeline.zip` into `/content/` via Colab's left **Files** panel.
3. **Unpack into `/content/pipeline/` in a top setup cell:**
   ```python
   !rm -f /content/utils.py
   !unzip -q -o /content/pipeline.zip -d /content
   ```
   > Removing any stray `/content/utils.py` prevents shadowing `pipeline/utils.py` (which would cause a circular `ImportError`). If you hit a failed import earlier in the session, run **Runtime → Restart session** after unpacking.
4. **Execute `colab_pipeline.ipynb` cells top-to-bottom (`01` → `07`):**
   - **Section 0 (`Locate the project`):** Automatically detects `/content/pipeline/01_download_usgs.py`, switches into `pipeline/`, runs `%pip install -q -r requirements.txt`, and defines `run()`.
   - **Section 1 (`Download the catalog`):** Runs `01_download_usgs.py` (`RUN_FULL = True` for `2000–2024`, or `False` for `2018–2024`) and previews `data/california_catalog.csv`.
   - **Section 2 (`Mc, declustering, and the chronological split`):** Runs `02_identify_sequences.py` and inspects `data/catalog_metadata.json` and `data/sequence_summary.csv`.
   - **Section 3 (`Fit baselines, ETAS, and the Hybrid model`):** Runs `03_baselines_and_hybrid.py` and prints `data/model_params.json`.
   - **Section 4 (`Evaluate on the held-out test sequences`):** Runs `04_evaluate_csep.py` and displays `evaluation_summary.csv`, `evaluation_csep.csv`, `evaluation_spatial.csv`, and `evaluation_magnitude.csv`.
   - **Section 5 (`Diagnostic figures`):** Runs `05_plot_results.py` and displays `outputs/plots/*.png`.
   - **Section 6 (`Interactive Folium maps`):** Runs `06_folium_maps.py` and displays `overview.html` and the largest test sequence map.
   - **Section 7 (`Validation report`):** Runs `07_validation_report.py` and displays `VALIDATION_REPORT.md`.
   - **Sections 8–9 (`Download outputs` & `What to check`):** Optionally zips compact outputs (Colab only) and reviews checklist findings.

### 6.3 Practical Local Shortcuts & Guardrails

- **Skip upstream steps when unnecessary:** Existing outputs are already committed in `pipeline/data/`.
  - If you only edit plotting (`05_plot_results.py`) or maps (`06_folium_maps.py`), just run `python 05_plot_results.py` or `python 06_folium_maps.py` directly against `data/`.
  - If you only edit evaluation metrics (`04_evaluate_csep.py` / `utils.py` Part 3), run `04_evaluate_csep.py`, then `05_plot_results.py` and `07_validation_report.py`.
  - If you are iterating quickly on features or ML hyperparameters in `03_baselines_and_hybrid.py`, pass `--no-oof` for a fast smoke test (uses in-sample physics features), then run without `--no-oof` for honest out-of-fold results.
  - Because `data/raw/` already caches all 300 monthly CSVs (`2000_01`–`2024_12`), `01_download_usgs.py` will reuse the local cache unless you pass `--force`.
- **Zero-leakage rules:**
  - Never split randomly at the event level—splits are chronological by independent sequence (`train=112`, `val=24`, `test=24`) with a $\ge 7$-day embargo.
  - Keep `test` sequences (`split == "test"`) untouched during feature selection, hyperparameter tuning, early stopping, and NB dispersion estimation.
  - Day `0–1` after each mainshock is causal-only; target scoring runs over days `1–2`, `1–3`, and `1–7`.
- **Final reminder:** Make all your changes locally and **do not `git push`** to GitHub.
