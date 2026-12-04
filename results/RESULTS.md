# Results: Proper-Score Observation-Driven Filters: Local Precision and Stationary Tracking Risk

Paper: Livieri & Palmari, *Proper-Score Observation-Driven Filters: Local Precision and Stationary Tracking Risk*, arXiv:2608.02828 (v5).

Every number below is taken from a file in this directory written by the final run. Verdicts: *reproduced* (within the paper's range or within 10% of its value with the same sign, qualitative result holds), *partially reproduced*, *not reproduced* (difference above 50%, opposite sign, or a qualitative result fails).
All experiments ran at the paper's configuration; no scale was reduced.

## Population tracking efficiency, minimal-risk multipliers and rule-specific target shifts (Table 3)

Files: `exp1_eff.csv`, `exp1_multiplier.csv`, `exp1_delta.csv`, `exp1_kappa.csv`, `exp1_fisher.csv`, `exp1_checks.csv` (paper values in `exp1_eff_paper.csv`, `exp1_delta_paper.csv`).

All 36 entries of each panel (efficiency, multiplier, target shift) and the Fisher-information row equal the paper's three-decimal values (maximum absolute difference after rounding: 0.000). Verdict: **reproduced**.
Closed-form checks (`exp1_checks.csv`): κ_log = kurt − 1 and eff_log(t_ν) = (ν−4)(ν+3)/(ν(ν−1)) hold to 1e-15; efficiency of the correctly specified cells equals 1 (differences ≤ 4e-16); δ for the Gaussian log rule is 0; δ_{Student-t6 log}(N(0,1)) = 0.139128 (paper 0.139128390); at ν = 6, E g = 0.100831 and b = 0.747923 (paper 0.100830790, 0.747923025). Under t4 and t3 the Gaussian-log efficiency is reported as 0.000 and the multiplier as ∞ (the paper's conventions). Under t3, Student-t6 CRPS efficiency 0.998 with target shift −0.457 (e^{−0.457} ≈ 0.633).

## Recovery time from a large upward error (Section 6.1)

File: `exp2_recovery.csv` (512 paths, common innovations across φ, cap 4,096 steps, seed 0).

| H | φ=0.90 | φ=0.99 | φ=0.999 | φ=1 |
|---|---|---|---|---|
| 2 (paper 5/11/13/13) | 5 | 11 | 13 | 13 |
| 8 (paper 6/26/38/41) | 6 | 26 | 38 | 41 |
| 32 (paper 7/48/130/161) | 7 | 48 | 130 | 161 |

All 12 medians equal the paper's; every path crossed within the cap (share crossed = 1). Verdict: **reproduced**.

## Finite-horizon gain comparison for the bounded Gaussian-CRPS recursion (Table 4)

Files: `exp3_constants.csv`, `exp3_gain_comparison.csv` (4,096 paths per mesh, terminal-step evaluation, seed fixed in `src/config.py`).

Population constants: δ_S = −0.249230, b_S = 0.129757, Ξ_S = 0.0556134, ρ* = 2.120217, V* = 0.9087 — identical to the paper (**reproduced**).

ρ* row, mean e²/√h (MC SE) at h = 2⁻⁶, 2⁻¹⁰, 2⁻¹⁴: ours 0.949 (0.021), 0.922 (0.020), 0.909 (0.020); paper 0.949 (0.021), 0.928 (0.020), 0.897 (0.020). All within one MC SE of the paper and of the OU value 0.909 (**reproduced**).

Table 4 at h = 2⁻¹⁴ (ours / paper):

| ρ/ρ* | mean e²/√h | OU variance | paired MSE gap (SE) | paired risk gap (SE) |
|---|---|---|---|---|
| 0.50 | 1.155 / 1.115 | 1.136 / 1.136 | 0.2456 (0.0150) / 0.2180 (0.0146) | 0.00705 (0.00043) / 0.00623 (0.00042) |
| 0.75 | 0.954 / 0.929 | 0.947 / 0.947 | 0.0453 (0.0058) / 0.0329 (0.0057) | 0.00130 (0.00017) / 0.00094 (0.00016) |
| 1.00 | 0.909 / 0.897 | 0.909 / 0.909 | 0 / 0 | 0 / 0 |
| 1.25 | 0.926 / 0.924 | 0.931 / 0.931 | 0.0175 (0.0045) / 0.0277 (0.0044) | 0.00050 (0.00013) / 0.00080 (0.00013) |
| 1.50 | 0.975 / 0.982 | 0.984 / 0.984 | 0.0665 (0.0083) / 0.0853 (0.0082) | 0.00190 (0.00024) / 0.00246 (0.00024) |
| 2.00 | 1.121 / 1.141 | 1.136 / 1.136 | 0.2122 (0.0149) / 0.2446 (0.0149) | 0.00606 (0.00043) / 0.00704 (0.00043) |

Verdicts: mean e²/√h and OU variance **reproduced** (all within 4% of the paper); paired MSE and risk gaps **partially reproduced** (same ordering and the minimum at ρ* for both criteria, but individual gaps differ by 13–38%, about 2 paired SEs, from a different random stream; the paper's seeds are not available). The twice/half-gain frozen-variance ratio 1.136/0.909 ≈ 1.25 holds.

## Twelve-market fixed-fit density × criterion factorial (Appendix B)

Files: `exp4_cell_means.csv`, `exp4_comparator_means.csv`, `exp4_comparators.csv`, `exp4_holm_summary.csv`, `exp4_holm_tests.csv`, `exp4_sensitivity.csv`, `exp4_diagnostics.csv`, `exp4_fits.csv`, `exp4_pit_histograms.png`, `exp4_figure_b1.png`.
Twelve indices, 96 market-cell fits, 8 deterministic starts, 70/30 split, L-BFGS-B with automatic-differentiation gradients (JAX).

Equal-market QLIKE^fd against squared returns (ours; paper in Table B.10) — Gaussian log/DP/CRPS/MMD 1.0068/1.0200/1.0462/1.0879 (1.007/1.020/1.046/1.088); Student 1.0164/1.0390/1.0308/1.0635 (1.016/1.039/1.031/1.063); GARCH(1,1)-N 0.9998 (1.000), Student GARCH 1.0057 (1.0057), EWMA 1.0314 (1.031). Parkinson and Garman-Klass columns also agree with the paper to the third decimal for all 8 cells and the comparators (e.g. Parkinson Gaussian 0.637/0.596/0.586/0.605, GARCH-N 0.619, EWMA 0.592). Verdict: **reproduced**.

Mean out-of-sample scores (log/CRPS/density-power/MMD) agree with Table B.3 to four decimals in all 8 rows (e.g. Gaussian-log 1.4223/0.5978/−5.4447/0.3790; Student-CRPS 1.3978/0.5968/−5.4596/0.3769). Verdict: **reproduced**.

Exceedance frequencies: Gaussian cells 1.91–2.63% at 1% and 5.04–6.22% at 5%; Student cells 1.46–1.56% and 5.39–5.44%; all above nominal (paper identical). **Reproduced**.

Holm-corrected exact binomial tests (`exp4_holm_summary.csv`): 192 hypotheses, 49 rejections, all with excess hits (45 at 1%: 40 Gaussian, 5 Student; 4 at 5%); boundary Holm p-values 0.03844 and 0.06354. Excluding NDX: 176 hypotheses, 45 rejections (41 at 1%: 36 Gaussian, 5 Student; 4 at 5%, all Gaussian), boundary 0.03524 and 0.05821. All equal the paper's. **Reproduced**.

Sensitivity (`exp4_sensitivity.csv`): Student-log 1% frequency falls from 1.82% (ν=10) to 1.03% (ν=4) and Student-CRPS from 1.98% to 1.02%; GARCH-N 2.00%, Student GARCH 1.37%; MMD bandwidth 0.5×/1×/2× QLIKE Gaussian 1.1684/1.0879/1.0605 (paper 1.1684/1.0879/1.0604), Student 1.1138/1.0635/1.0547. **Reproduced**.

Diagnostics (`exp4_diagnostics.csv`): all optimiser endpoints have best-to-second-best objective gap ≤ 5.3e-14, worst gradient norm 2.0e-6, smallest Hessian eigenvalue 4.9e-5 (positive) and largest condition number 4.7e6; the contraction check α̂M⁺/(2φ̂) is at most 0.102 (Gaussian CRPS), 0.114 (Student log) and 0.093 (Student CRPS), so the modulus equals φ̂ at every fit. The fitted coefficient tables (`exp4_fits.csv`) are saved; they were not compared with the paper's coefficient tables B.8/B.9, so no verdict is given for them.

## Controlled single-observation shock propagation on the S&P 500 (Figure B.2)

Files: `exp5_summary.csv`, `exp5_peaks.csv`, `exp5_fits.csv`, `exp5_figure_b2.png`. Fit 2012–2016, 3 July 2017 shock, σ̂_ref = 0.4686.

| Cell | peak at B=100 (ours) | paper |
|---|---|---|
| Gaussian log | 544.65 | 541.64 |
| Student-t6 log | 1.2913 | 1.29 |
| Student-t6 density-power | 0.2458 | 0.25 |
| Student-t6 MMD | 0.4206 | 0.42 |

Gaussian-log log–log slope over B ∈ {35, 60, 100}: 1.986 (paper 1.99). All **reproduced** (Gaussian-log peak within 0.6%). The density-power and MMD curves have interior maxima (B = 5 and B = 3) and then decline (density-power) or plateau at 0.4206 (MMD), as the paper describes.

## Pre-event fixed-fit volatility paths (Figure B.4)

Files: `exp6_peaks.csv`, `exp6_figure_b4.png`. Training windows: 1992-07-02 to 1997-07-01 (baht) and 2003-09-29 to 2008-09-26 (S&P 500).

Event returns +20.769% and −9.219% (paper +20.77%, −9.22%). Baht peaks (log10 annualised volatility): Gaussian log 7.174 (paper 7.17); density-power 1.700, Student log 1.630, Student density-power 1.692 (paper range 1.63–1.70). S&P 500 peaks: 1.815, 1.848, 1.879, 1.877 (paper range 1.81–1.88). All **reproduced**.

## Controlled permanent variance break (Figure B.3)

File: `exp7_break.csv` (20,000 paired replications, seed 20260430).

| Metric | Gaussian log (ours / paper) | density-power (ours / paper) | difference (ours / paper) | verdict |
|---|---|---|---|---|
| delay (dates) | 29.05 / 29.425 | 42.76 / 42.817 | 13.71 (SE 0.119) / 13.392 (0.117) | reproduced |
| cumulative loss | 26.28 / 26.234 | 41.74 / 41.600 | 15.46 (SE 0.113) / 15.366 (0.100) | reproduced |
| Gaussian log-risk excess | 13.14 / 13.117 | 20.87 / 20.800 | | reproduced |

The bounded density-power filter adapts more slowly (qualitative result holds). See "Deviations from the paper" for the timing and summation conventions; the alternatives are in `exp7_break_timing_sensitivity.csv`.

## Paired jump-contamination experiment

Files: `exp8_main_seed.csv` (seed 20260430), `exp8_seed_summary.csv` (10 seeds: 20260430 and nine consecutive seeds).

| Cell | arm | RMSE change, main seed | 10-seed mean (SD) | paper | verdict (main seed) |
|---|---|---|---|---|---|
| Gaussian density-power | frozen / refit | 0.0061 / 0.0069 | 0.0179 (0.0064) / 0.0190 (0.0063) | 0.016 / 0.016 | not reproduced |
| Student log | frozen / refit | 0.0286 / 0.0296 | 0.0401 (0.0079) / 0.0406 (0.0079) | 0.047 / 0.049 | partially reproduced |
| Student density-power | frozen / refit | 0.0125 / 0.0134 | 0.0208 (0.0043) / 0.0216 (0.0043) | 0.023 / 0.025 | partially reproduced |

Gaussian log: RMSE change 0.9235 (frozen) and 0.1613 (refit) on the main seed. Crossings of the ±12 bound by the completed Gaussian-log path: main seed 1 entry (8 dates above the bound) with the frozen clean fit and none after refitting (paper: six and one) — **not reproduced** in count; over 10 seeds the mean is 2.2 entries (frozen) and 0 (refit). The qualitative result (the Gaussian-log path is destroyed by jumps under frozen fits and much less after refitting, bounded drivers change by a few hundredths) holds. The main-seed gap to the paper's RMSE changes is of the order of the seed-to-seed standard deviation across the 10 seeds, so the cause of the remaining gap is not identified; the paper does not specify the latent process (see deviations).

## Criterion-only Gaussian location filtering on the Nile series (Figure B.6)

Files: `exp9_summary.csv`, `exp9_figure_b6.png`. Estimation 1871–1944 (74 observations); +6σ̂_log outlier added to 1945.

| Fit | Cell | peak (σ̂_log) ours / paper | first half-decay year ours / paper |
|---|---|---|---|
| φ estimated | Gaussian log | 2.264 / 1.615 | 1947 / 1949 |
| φ estimated | CRPS | 0.503 / 0.465 | 1948 / 1948 |
| φ estimated | density-power | 0.185 / 0.066 | 1948 / 1949 |
| φ pinned at 0.999 | Gaussian log | 1.579 / 1.615 | 1949 / 1949 |
| φ pinned at 0.999 | CRPS | 0.472 / 0.465 | 1948 / 1948 |
| φ pinned at 0.999 | density-power | 0.074 / 0.066 | 1949 / 1949 |

With φ estimated freely, the Gaussian-log fit gives φ̂ = 0.860 and the density-power peak is almost three times the paper's: **not reproduced** for log and density-power peaks (CRPS **reproduced**). The training objective is nearly flat in φ (6.4228 at φ̂ = 0.86 versus 6.4266 at φ = 0.999), and refitting with φ pinned at 0.999 reproduces the paper's peaks (log 1.579 and CRPS 0.472 within 3% of the paper, density-power 0.074 within 12%) and all three half-decay years — **reproduced** for log and CRPS and **partially reproduced** for the density-power peak under that fit. The paper does not state the persistence it obtained, so the pinned fit is a sensitivity analysis isolating the cause (the flat-φ objective), not the paper's stated procedure.

## Reference-state scoring-rule catalogue (Tables S1, S2, S4; Figure S1)

Files: `exp10_s1.csv`, `exp10_s2.csv`, `exp10_s4.csv`, `exp10_J.csv`, `exp10_figure_s1.png`.

Table S1 (J_S, K_S, √K_S/|J_S|): log 0.500/0.500/1.414; density-power 0.357/0.268/1.451; CRPS 0.071/0.012/1.573; MMD 0.034/0.002/1.456 — equal to the paper. Table S2 (g°(B), initial response, cumulative bound): Gaussian log 63.000/3.200/∞; density-power 0.898/0.106/21.842; CRPS 4.000/0.283/13.333; MMD 4.103/0.268/21.155; Student-t6 log 7.472/0.440/26.741 — equal to the paper. Table S4: Gaussian CRPS 0.2935 (√(2/π)/e), Student-t6 log 1.7500, Student-t6 CRPS 0.2310 at z² = 1.6. Figure S1 shows the qualitative shapes (log quadratic, CRPS monotone to a plateau, density-power and MMD bounded with interior peaks, none redescending). All **reproduced**.

## Deviations from the paper

- **Index and FX data source.** The paper uses Yahoo Finance for the twelve indices and the S&P 500, and FRED series DEXTHUS for the baht. The same sources are used (index quotes from Yahoo Finance via `yfinance`, not adjusted; baht from FRED). The QuantX Dataloader does not serve index symbols and the Massive index symbol (`I:SPX`) is not entitled (HTTP 502 `NOT_AUTHORIZED`), so Yahoo Finance is the only source for these series; no `ticker_details` are returned for them. Yahoo data may have been revised since the paper; realised returns per market agree with Table B.2's counts as listed in `exp4_fits.csv` (`n_returns`, `n_train`, `n_test`).
- **NDX identifier.** The market labelled NDX in the paper's tables is taken to be the NASDAQ Composite (^IXIC), as in the paper's data table.
- **Nile data.** The series is the copy shipped with statsmodels (100 annual values 1871–1970).
- **Fitting details the paper does not specify.** Eight deterministic starting points; numerical bounds |φ| ≤ 0.9999, 1e-6 ≤ α ≤ 5 and |ω/(1−φ)| ≤ 12 as the operational form of "bounded stationary level" (see `src/config.py`); GARCH comparators estimated by Gaussian/Student quasi-maximum likelihood with the stated restrictions; Parkinson and Garman-Klass proxies in their standard forms.
- **Permanent break (Figure B.3).** The paper does not state the timing of the delay and loss. The reported numbers use the filtered state after updating with y_t and a cumulative loss summed over the 300 post-break dates; summing the loss over all 400 dates gives 28.75/44.25, using the predicted state gives delays 30.05/43.76 and losses 32.07/47.61, and both together give losses 34.52/50.10 (`exp7_break_timing_sensitivity.csv`); these variants differ from the paper's loss values (26.234/41.600) by 10–32%, the delay-timing variant by 2–2.2% for delays. The differences of the two filters are 13.7–15.6 in all variants.
- **Jump contamination.** The paper does not specify the latent log-variance process or the RMSE target. The implementation uses a latent AR(1) log variance (φ = 0.97, shock scale 0.15, `src/config.py`) and RMSE of the filtered log variance against the latent log variance; with these choices the bounded-driver RMSE changes are below the paper's on the main seed. The extra nine seeds are an addition to show seed dispersion.
- **Shock grid.** The paper gives only B ∈ {35, 60, 100}; the grid B ∈ {1, 2, 3, 5, 10, 20, 35, 60, 100} is used.
- **Event-window endpoints.** The paper does not give the five-year window endpoints; the five calendar years ending the session before each event are used.
- **Nile persistence.** See the Nile section: the paper-like peaks are obtained only with φ pinned near one, which the paper does not state.
- **Random streams.** The paper's seeds are not available (except 20260430 for the break and jump designs); Monte Carlo experiments use documented seeds and differ from the paper at the level of the reported Monte Carlo errors.

## Not reproduced

- Per-market fitted coefficient, optimiser and path-derivative tables of Appendix B (Tables B.6–B.9, B.11) are not compared value by value with the paper; the saved files `exp4_fits.csv` and `exp4_diagnostics.csv` contain the aggregate and per-fit summaries.
- The jump-contamination RMSE changes and bound-crossing counts (see that section) are not matched, because the paper's latent process is not specified.
