# Validation Report: California Aftershock Forecasting Pipeline

**Generated:** 2026-12-04 13:01 UTC  
**Catalog:** USGS ComCat, California bounding box, M >= 2.0, 2000-2024  
**Target windows:** days 1-2, 1-3, 1-7 after each mainshock (day 0-1 is causal only)  
**Modeling completeness:** Mc = 2.50  
**Catalog-wide Aki-Utsu b-value:** b = 0.927  
**Training b-value used for forecasts:** b = 0.837  
**Independent sequences:** 160  
**Downloaded events:** 103,545 (post-filter)  
**Catalog events used after NaN cleaning:** 102,595  
**Events at or above Mc:** 35,928

---

## 1. Data and split audit

| Split | Sequences | Events | First mainshock | Last mainshock |
| :--- | :--- | :--- | :--- | :--- |
| train | 112 | 8,710 | 2000-01-11 14:19:52.090000+00:00 | 2016-12-14 16:41:05.530000+00:00 |
| val | 24 | 4,834 | 2016-12-28 08:18:00.613000+00:00 | 2020-10-01 00:31:27.280000+00:00 |
| test | 24 | 1,422 | 2021-03-31 08:56:25.940000+00:00 | 2024-10-25 08:05:08.290000+00:00 |


**Leakage and embargo checks**

| Check | Result |
| :--- | :--- |
| One split per sequence | PASS |
| Train to validation mainshock gap | 13.7 days |
| Validation to test mainshock gap | 181.4 days |
| Required embargo | >= 7 days |

The split is chronological by mainshock time, and the gap search picks cut points with at least a 7-day separation. Early features use only events in `(0, 1]` days; targets use `(1, horizon]`. Test sequences are never used to fit Mc, b, RJ, ETAS, the stacked or multiplicative hybrid, the validation calibration scale, or the NB dispersion. The physics features used to train the stacked hybrid are out-of-fold predictions from a grouped 5-fold split of the training sequences.

---

## 2. Count and occurrence skill on the held-out test set

| Model | Horizon (d) | MAE | RMSE | Poisson LL | NB LL | PR-AUC | Brier skill | IGPE vs ETAS | CI low | CI high |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Poisson baseline | 2 | 4.493 | 5.321 | -107.766 | -49.319 | 0.500 | -0.979 | -1.278 | -3.663 | -0.642 |
| RJ generic (1989) | 2 | 4.832 | 11.095 | -106.805 | -70.031 | 0.772 | -0.385 | -1.260 | -4.071 | -0.106 |
| Omori/RJ MLE | 2 | 4.224 | 8.711 | -91.582 | -61.830 | 0.772 | -0.410 | -0.983 | -3.205 | -0.099 |
| ETAS (MLE) | 2 | 1.498 | 2.711 | -37.496 | -38.066 | 0.862 | 0.237 | 0.000 | 0.000 | 0.000 |
| Random Forest | 2 | 4.800 | 8.692 | -84.800 | -42.630 | 0.866 | 0.221 | -0.860 | -2.199 | -0.231 |
| XGBoost / RF fallback | 2 | 1.515 | 2.691 | -37.981 | -36.717 | 0.832 | 0.227 | -0.009 | -0.284 | 0.114 |
| Hybrid physics + ML | 2 | 1.092 | 1.577 | -31.285 | -31.275 | 0.888 | 0.348 | 0.113 | -0.122 | 0.246 |
| Multiplicative hybrid (ablation) | 2 | 3.269 | 7.400 | -72.951 | -56.753 | 0.821 | -0.166 | -0.645 | -2.293 | 0.054 |
| Poisson baseline | 3 | 7.823 | 8.901 | -172.981 | -58.747 | 0.583 | -0.714 | -1.440 | -4.431 | -0.687 |
| RJ generic (1989) | 3 | 7.299 | 17.163 | -149.756 | -88.379 | 0.737 | -0.418 | -1.170 | -3.754 | -0.075 |
| Omori/RJ MLE | 3 | 6.750 | 14.476 | -136.083 | -85.531 | 0.737 | -0.476 | -1.011 | -3.280 | -0.095 |
| ETAS (MLE) | 3 | 2.132 | 4.397 | -49.103 | -48.065 | 0.940 | 0.090 | 0.000 | 0.000 | 0.000 |
| Random Forest | 3 | 4.855 | 8.897 | -78.440 | -46.785 | 0.902 | 0.286 | -0.341 | -1.103 | 0.097 |
| XGBoost / RF fallback | 3 | 2.074 | 3.764 | -42.270 | -40.340 | 0.882 | 0.269 | 0.079 | -0.164 | 0.213 |
| Hybrid physics + ML | 3 | 1.346 | 2.163 | -34.970 | -34.916 | 0.909 | 0.374 | 0.164 | -0.032 | 0.297 |
| Multiplicative hybrid (ablation) | 3 | 5.040 | 12.266 | -104.065 | -75.012 | 0.845 | -0.319 | -0.639 | -2.296 | 0.078 |
| Poisson baseline | 7 | 15.339 | 16.574 | -303.605 | -77.140 | 0.708 | -0.412 | -1.136 | -3.600 | -0.466 |
| RJ generic (1989) | 7 | 12.718 | 29.529 | -241.990 | -122.087 | 0.822 | -0.335 | -0.792 | -2.672 | 0.054 |
| Omori/RJ MLE | 7 | 13.846 | 29.375 | -255.459 | -124.968 | 0.830 | -0.382 | -0.868 | -2.787 | -0.020 |
| ETAS (MLE) | 7 | 4.834 | 9.193 | -100.174 | -73.157 | 0.937 | -0.280 | 0.000 | 0.000 | 0.000 |
| Random Forest | 7 | 4.973 | 10.082 | -90.517 | -57.572 | 0.935 | -0.009 | 0.054 | -0.558 | 0.349 |
| XGBoost / RF fallback | 7 | 3.780 | 6.342 | -64.081 | -55.741 | 0.925 | 0.062 | 0.202 | -0.039 | 0.347 |
| Hybrid physics + ML | 7 | 3.134 | 5.838 | -65.209 | -53.376 | 0.931 | 0.116 | 0.195 | -0.041 | 0.332 |
| Multiplicative hybrid (ablation) | 7 | 10.816 | 25.059 | -192.892 | -109.487 | 0.841 | -0.340 | -0.518 | -2.061 | 0.162 |


`IGPE vs ETAS` is the per-event information gain relative to the fitted ETAS model; positive is better. The 95% interval is a cluster bootstrap that resamples whole sequences, not individual windows. NB dispersion is estimated on the validation split and applied to the test split; `NB LL` is the resulting overdispersion-robust log-likelihood.

**Model selection and regime shift.** The primary stacked hybrid reaches a 7-day Poisson LL of -65.2 versus -100.2 for ETAS and -64.1 for plain XGBoost. Its IGPE relative to ETAS is +0.195 (95% CI -0.041 to +0.332). The multiplicative ablation reaches -192.9. It selects `pred_omori` on validation, where the largest sequences dominate the total likelihood. In validation, the two largest sequences account for 87% of all target events; in test they account for 51%. That choice transfers poorly to the lower-productivity 2021-2024 test era. The stacked hybrid avoids committing to one prior by giving the ML model both Omori/RJ and ETAS forecasts as features; it is not scalar-calibrated on validation, because that scale would inherit the same regime sensitivity. Plain XGBoost is marginally better on 7-day Poisson LL, but the hybrid has lower MAE (3.13 vs 3.78) and a better NB LL (-53.4 vs -55.7); the difference is small relative to the spread across sequences.

---

## 3. CSEP-style consistency tests

| Model | Horizon (d) | N delta1 | N delta2 | L gamma | CL gamma | N pass | L pass | CL pass |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ETAS (MLE) | 2 | 0.146 | 0.884 | 0.192 | 1.000 | yes | yes | yes |
| Hybrid physics + ML | 2 | 0.944 | 0.072 | 0.502 | 0.726 | yes | yes | yes |
| Multiplicative hybrid (ablation) | 2 | 1.000 | 0.000 | 0.000 | 0.043 | no | no | no |
| Omori/RJ MLE | 2 | 1.000 | 0.000 | 0.000 | 0.032 | no | no | no |
| Poisson baseline | 2 | 1.000 | 0.000 | 0.000 | 1.000 | no | no | yes |
| RJ generic (1989) | 2 | 1.000 | 0.000 | 0.000 | 0.002 | no | no | no |
| Random Forest | 2 | 1.000 | 0.000 | 0.000 | 0.309 | no | no | yes |
| XGBoost / RF fallback | 2 | 0.796 | 0.243 | 0.226 | 0.987 | yes | yes | yes |
| ETAS (MLE) | 3 | 0.060 | 0.952 | 0.018 | 1.000 | yes | no | yes |
| Hybrid physics + ML | 3 | 0.936 | 0.078 | 0.666 | 0.873 | yes | yes | yes |
| Multiplicative hybrid (ablation) | 3 | 1.000 | 0.000 | 0.000 | 0.082 | no | no | yes |
| Omori/RJ MLE | 3 | 1.000 | 0.000 | 0.000 | 0.040 | no | no | no |
| Poisson baseline | 3 | 1.000 | 0.000 | 0.000 | 0.645 | no | no | yes |
| RJ generic (1989) | 3 | 1.000 | 0.000 | 0.000 | 0.006 | no | no | no |
| Random Forest | 3 | 1.000 | 0.000 | 0.000 | 0.544 | no | no | yes |
| XGBoost / RF fallback | 3 | 0.977 | 0.030 | 0.234 | 0.982 | yes | yes | yes |
| ETAS (MLE) | 7 | 0.000 | 1.000 | 0.000 | 1.000 | no | no | yes |
| Hybrid physics + ML | 7 | 0.961 | 0.045 | 0.000 | 0.865 | yes | no | yes |
| Multiplicative hybrid (ablation) | 7 | 1.000 | 0.000 | 0.000 | 0.000 | no | no | no |
| Omori/RJ MLE | 7 | 1.000 | 0.000 | 0.000 | 0.000 | no | no | no |
| Poisson baseline | 7 | 1.000 | 0.000 | 0.000 | 0.999 | no | no | yes |
| RJ generic (1989) | 7 | 1.000 | 0.000 | 0.000 | 0.000 | no | no | no |
| Random Forest | 7 | 1.000 | 0.000 | 0.000 | 0.642 | no | no | yes |
| XGBoost / RF fallback | 7 | 0.954 | 0.054 | 0.001 | 0.990 | yes | no | yes |


Pass rules: N-test requires both delta quantiles > 0.025; L, CL, S, and M tests require the quantile > 0.05. A rejection means the forecast is inconsistent with its own simulations, not necessarily that it is useless; inspect the direction of the mismatch.

The 7-day L-test is rejected for the hybrid (gamma = 0.000). Excluding sequence `34` raises it to 0.021; the rejection is therefore concentrated in the largest underpredicted sequence but is not eliminated by dropping it.

**Spatial S-test (pooled 0.1-degree grid)**

| Spatial model | Horizon (d) | Cells | S zeta | S pass | Molchan area |
| :--- | :--- | :--- | :--- | :--- | :--- |
| KDE early aftershocks | 2 | 8,238 | 0.808 | yes | 0.025 |
| Power-law kernel | 2 | 8,238 | 0.987 | yes | 0.019 |
| Uniform grid | 2 | 8,238 | 0.676 | yes | 0.160 |
| KDE early aftershocks | 3 | 8,238 | 0.915 | yes | 0.019 |
| Power-law kernel | 3 | 8,238 | 1.000 | yes | 0.015 |
| Uniform grid | 3 | 8,238 | 0.869 | yes | 0.162 |
| KDE early aftershocks | 7 | 8,238 | 0.928 | yes | 0.022 |
| Power-law kernel | 7 | 8,238 | 1.000 | yes | 0.018 |
| Uniform grid | 7 | 8,238 | 0.779 | yes | 0.195 |


---

## 4. Spatial forecast skill

| Spatial model | Horizon (d) | Sequences | Spatial LL | PR-AUC | Top-5% hit | Molchan area |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| KDE early aftershocks | 2 | 24 | -4.759 | 0.552 | 0.875 | 0.260 |
| Power-law kernel | 2 | 24 | -5.583 | 0.575 | 0.778 | 0.264 |
| Uniform grid | 2 | 24 | -13.443 | 0.005 | 0.000 | 0.500 |
| KDE early aftershocks | 3 | 24 | -6.290 | 0.634 | 0.895 | 0.218 |
| Power-law kernel | 3 | 24 | -7.029 | 0.654 | 0.872 | 0.220 |
| Uniform grid | 3 | 24 | -19.948 | 0.006 | 0.000 | 0.487 |
| KDE early aftershocks | 7 | 24 | -12.861 | 0.635 | 0.852 | 0.162 |
| Power-law kernel | 7 | 24 | -15.005 | 0.599 | 0.817 | 0.165 |
| Uniform grid | 7 | 24 | -40.796 | 0.009 | 0.000 | 0.489 |


The KDE forecast uses magnitude-weighted early aftershocks with a Gaussian kernel; the power-law kernel is an isotropic `1/(r^2 + d^2)^q` baseline; the uniform grid is the no-skill reference. Molchan area closer to 0 is better (0.5 is random).

---

## 5. Gutenberg-Richter magnitude evaluation

| Model | Horizon (d) | b | Magnitude LL | Brier P(M4) | Obs M4 | Exp M4 | Obs M5 | Exp M5 | M kappa | M pass |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GR global b | 2 | 0.837 | -129.295 | 0.078 | 1 | 3.729 | 0 | 0.542 | 0.994 | yes |
| GR shrinkage-local b | 2 | 0.837 | -128.492 | 0.067 | 1 | 3.220 | 0 | 0.434 | 0.981 | yes |
| GR global b | 3 | 0.837 | -207.556 | 0.106 | 2 | 5.574 | 0 | 0.811 | 0.992 | yes |
| GR shrinkage-local b | 3 | 0.837 | -206.601 | 0.102 | 2 | 4.811 | 0 | 0.646 | 0.966 | yes |
| GR global b | 7 | 0.837 | -446.772 | 0.180 | 6 | 11.275 | 0 | 1.640 | 0.982 | yes |
| GR shrinkage-local b | 7 | 0.837 | -445.810 | 0.183 | 6 | 10.056 | 0 | 1.382 | 0.939 | yes |


`Obs M4` / `Exp M4` and `Obs M5` / `Exp M5` are the observed and expected numbers of events at or above those magnitudes in the test windows. `Brier P(M4)` is the sequence-level Brier score for the probability of at least one M >= 4 event.

---

## 6. Acceptance checklist

| Criterion | Result | Detail |
| :--- | :--- | :--- |
| Mc guard >= 2.5 | PASS | Mc = 2.50 |
| Training b in [0.5, 1.5] | PASS | train b = 0.837; catalog b = 0.927 |
| At least 50 independent sequences | PASS | 160 sequences |
| At least 10 test sequences | PASS | 24 test sequences |
| Chronological embargo >= 7 days | PASS | train->val 13.7 d; val->test 181.4 d |
| One split per sequence | PASS | no sequence spans splits |
| Hybrid IGPE vs ETAS > 0 at 7 d | PASS | +0.1953 |
| Hybrid IGPE 95% CI excludes 0 at 7 d | FAIL | [-0.0410, +0.3325] |
| Hybrid CSEP N/L/CL pass at 7 d | FAIL | N=True, L=False, CL=True |
| Hybrid beats ETAS (MLE) on Poisson LL at 7 d | PASS | -65.21 vs -100.17 |
| Hybrid beats XGBoost / RF fallback on Poisson LL at 7 d | FAIL | -65.21 vs -64.08 |
| S-test pass: KDE early aftershocks at 7 d | PASS | zeta=0.928 |
| S-test pass: Power-law kernel at 7 d | PASS | zeta=1.000 |
| S-test pass: Uniform grid at 7 d | PASS | zeta=0.779 |
| M-test pass: GR global b at 7 d | PASS | kappa=0.982 |
| M-test pass: GR shrinkage-local b at 7 d | PASS | kappa=0.939 |

A failed check is retained as a finding. The most common legitimate reasons are a small test set, a dominant off-fault sequence, or a magnitude-dependent productivity change that the pooled ETAS model cannot capture.

---

## 7. Artifacts

- Count evaluation: `data/evaluation_summary.csv`
- CSEP tests: `data/evaluation_csep.csv`
- IGPE bootstrap: `data/evaluation_igpe.csv`
- Spatial skill: `data/evaluation_spatial.csv`, `data/evaluation_spatial_pooled.csv`
- Magnitude skill: `data/evaluation_magnitude.csv`
- Model parameters: `data/model_params.json`
- Figures: `outputs/plots/01_model_comparison.png` through `10_aftershock_decay.png`
- Maps: `outputs/maps/overview.html`, `outputs/maps/index.html`, and `outputs/maps/sequences/seq_<id>.html`

---

## 8. Known limitations

1. **Single catalog and single region.** The conclusions apply to California and to the USGS ComCat detection history; network density changes over 2000-2024.
2. **Gardner-Knopoff is a declustering heuristic.** It can merge physically distinct events or split a complex sequence. The 7-day embargo reduces, but does not eliminate, boundary effects.
3. **Temporal ETAS is pooled.** A single set of `(mu, K, alpha, c, p)` is fitted across training sequences; sequence-specific ETAS parameters may improve skill at the cost of stability.
4. **Spatial forecasts are local grids.** The pooled S-test maps local cells onto a common 0.1-degree grid; overlapping sequence footprints can double-count rates.
5. **GR magnitude forecasts assume a single b-value per sequence.** The shrinkage-local b-value helps short sequences, but it cannot capture a magnitude-dependent branching ratio.
6. **The multiplicative hybrid is a single-prior residual model.** It is regularized and clipped, so it cannot repair a fundamentally wrong productivity curve; it only adjusts the local level and a few sequence features. It is retained as an ablation, not as the primary model.
7. **Validation selection is sensitive to large sequences.** The validation split contains a small number of very productive sequences. A total-likelihood selection rule gives them disproportionate weight; the stacked hybrid mitigates this by learning from both physics priors, but the underlying shift between validation and test productivity remains a real source of uncertainty.
8. **The test set is small.** Twenty-four test sequences and seventy-two windows limit the power of the cluster bootstrap and the CSEP tests. A non-significant information gain or a rejected consistency test should be read with that in mind.

---

## 9. Reproduction

```bash
cd pipeline
pip install -r requirements.txt
python 01_download_usgs.py --start-year 2000 --end-year 2024 --min-mag 2.0
python 02_identify_sequences.py
python 03_baselines_and_hybrid.py
python 04_evaluate_csep.py
python 05_plot_results.py
python 06_folium_maps.py
python 07_validation_report.py
```

Or open `pipeline/colab_pipeline.ipynb` and run all cells. All data and outputs stay under `/content` and are ephemeral.
