<!-- QUANTITATIVE_XAI -->
## Quantitative explainable AI results

SHAP was evaluated on 600 held-out explanations from all 15 WDBC LSTM models (389 unique cases; 40 sampled cases per fold). Mean pairwise feature-rank Spearman correlation was 0.869; mean top-five Jaccard overlap was 0.665.

| Feature | Mean absolute SHAP | Top-five folds (of 15) |
|---|---:|---:|
| radius_worst | 0.0745 | 15 |
| perimeter_worst | 0.0523 | 15 |
| texture_worst | 0.0507 | 15 |
| area_worst | 0.0330 | 10 |
| radius_mean | 0.0318 | 7 |

Mean absolute probability change after replacing the five highest-attribution features was 0.1621, versus 0.0200 for five random features. These perturbations can break feature correlations.

Grad-CAM was evaluated on all 765 held-out BUSI images. Lesion localization uses 632 nonempty masks; 133 empty masks are excluded.

| Subset | Images | Peak inside lesion | Mean IoU | Mean Dice | Energy inside lesion |
|---|---:|---:|---:|---:|---:|
| All lesions | 632 | 0.1139 | 0.0332 | 0.0551 | 0.0957 |
| Benign lesions | 429 | 0.0746 | 0.0125 | 0.0219 | 0.0565 |
| Malignant lesions | 203 | 0.1970 | 0.0769 | 0.1251 | 0.1787 |

[Full quantitative XAI results and definitions](cross_validation/xai/RESULTS_XAI.md) · [Aggregate figure](cross_validation/xai/quantitative_xai.png). Per-image measurements, recorded-group bootstrap intervals and raw explanation arrays are saved alongside the report. No selected image examples are retained.
