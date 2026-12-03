# EDP wind refit results

## Verified run on the official EDP measurements

This run used **wind_refit** with the official 2016–2017 EDP measurements, author timestamps and input scalers. One newly fitted ANNsmall was held fixed per turbine. The Zenodo weight archive remained unavailable from the execution environment. Results describe the fitted models in this run. The stored physics-alignment scores and the paper's original ANN predictions require the archive.

| Turbine | Strict holdout observations | Holdout RMSE (kW) |
|---|---:|---:|
| Turbine A | 22,616 | 35.43 |
| Turbine B | 22,949 | 33.33 |

### RQ1. Separate fidelity and continuity scores

The table shows medians for the **early rising-power band**, with the fixed reference. Arrows indicate the preferred direction. The notebook also reports the other bands, time halves and reference setting.

| Method | A #27 ↓ | A #28 ↑ | A #32 ↓ | B #27 ↓ | B #28 ↑ | B #32 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Exact Shapley | 3.81 | 376.86 | 134.87 | 4.91 | 421.06 | 120.25 |
| LIME | 76.84 | 376.86 | 94.59 | 77.75 | 421.06 | 70.20 |
| Feature Ablation | 4.32 | 376.88 | 128.91 | 4.83 | 421.06 | 124.19 |
| Integrated Gradients | 4.22 | 376.86 | 136.32 | 5.22 | 421.06 | 123.11 |
| DeepLIFT | 4.02 | 376.86 | 136.27 | 5.21 | 421.06 | 121.29 |
| Gradient × Δinput | 27.38 | 376.86 | 116.40 | 33.91 | 421.06 | 120.72 |

LIME was smoothest in this slice on both turbines, but had the largest signed response error. The #28 medians were almost identical, so those values scarcely distinguished the methods.

### RQ2. Does continuity provide fidelity evidence?

| Conditions | Comparison | Estimable strata | Median Spearman | Range |
|---|---|---:|---:|---:|
| fixed | #27 vs #32 | 72/72 | 0.02 | -0.71 to 0.72 |
| fixed | #28 vs #32 | 72/72 | -0.24 | -0.81 to 0.61 |
| supported | #27 vs #32 | 72/72 | -0.06 | -0.71 to 0.89 |
| supported | #28 vs #32 | 72/72 | 0.06 | -0.91 to 0.60 |

The relationship was not reliably positive across settings. The signed #27 association changed from a median of +0.02 to −0.06. This study does not support using #32 on its own to replace a Fidelity check.

These summaries describe the distribution of stratum-level correlations. Each row groups results from both turbines, six methods, two time halves, and three speed bands. The notebook exports valid paired counts, weekly block intervals and pairwise agreement with ties. The same site and shared perturbation choices limit what the repetitions establish.

93.0% of scorable #28-versus-#32 method comparisons in the rising-power band tied on at least one metric. The supported setting retained over 99.8% of candidate masks. This version of the support filter was mild on these data.

[View the figure showing individual stratum correlations](figures/wind_refit_metric_agreement.png).

The additive control makes the distinction concrete. The honest explanation had zero #27 error and #32 of 29.42. The smooth explanation that assigned all credit to wind had #27 error of 5.72 kW and a better #32 of 9.81. The constant template reached #32 = 0 with #27 error of 5.75 kW. **A low #32 value alone cannot establish fidelity.**

The archived figure is a read-only result from this run. It is not imported during notebook execution. Run sections 5–9 to regenerate the main charts and all observation-level scores.

Run environment: numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, torch 2.6.0+cpu, captum 0.8.0, lime 0.2.0.1.
