# Quantitative explainable AI results

WDBC: 600 held-out SHAP explanations across 15 LSTM models, covering 389 unique cases. Forty cases per fold were sampled with seed 42; repeated-case explanations are not independent observations.

| Feature | Mean absolute SHAP | Fold SD | Top-five folds (of 15) |
|---|---:|---:|---:|
| radius_worst | 0.0745 | 0.0142 | 15 |
| perimeter_worst | 0.0523 | 0.0093 | 15 |
| texture_worst | 0.0507 | 0.0104 | 15 |
| area_worst | 0.0330 | 0.0081 | 10 |
| radius_mean | 0.0318 | 0.0136 | 7 |
| smoothness_worst | 0.0263 | 0.0058 | 7 |
| texture_mean | 0.0227 | 0.0098 | 4 |
| compactness_worst | 0.0207 | 0.0049 | 1 |
| perimeter_mean | 0.0183 | 0.0073 | 1 |
| area_mean | 0.0149 | 0.0045 | 0 |

Mean pairwise feature-ranking Spearman correlation: **0.869**. Mean top-five Jaccard overlap: **0.665**. These describe differences among fitted models and their sampled held-out cases; the 105 model pairs are dependent.

Replacing each case's five largest absolute-SHAP features with training-background means changed malignant probability by **0.1621** on average, versus **0.0200** for five random features (ten random sets per case). This perturbation check can create unrealistic combinations of correlated measurements; it is not causal validation. Mean SHAP additivity residual: 4.47e-09; maximum: 1.19e-07. Additivity is an arithmetic check, not evidence of clinical validity.

BUSI: all **765** held-out images from five CNN folds were evaluated. **632** have nonempty lesion masks; **133** empty-mask images are excluded from lesion-localization metrics. All available masks for an image are combined. Zero-positive Grad-CAM maps: **0** of 765.

| Subset | Lesion images | Peak inside lesion | Mean IoU | Mean Dice | Energy inside lesion | Lesion area fraction |
|---|---:|---:|---:|---:|---:|---:|
| All lesions | 632 | 0.1139 | 0.0332 | 0.0551 | 0.0957 | 0.0936 |
| Benign lesions | 429 | 0.0746 | 0.0125 | 0.0219 | 0.0565 | 0.0678 |
| Malignant lesions | 203 | 0.1970 | 0.0769 | 0.1251 | 0.1787 | 0.1482 |
| Correct classifications | 500 | 0.1000 | 0.0284 | 0.0472 | 0.0800 | 0.0849 |
| Incorrect classifications | 132 | 0.1667 | 0.0512 | 0.0848 | 0.1551 | 0.1266 |

Peak-inside-lesion 95% recorded-group bootstrap intervals:
- All lesions: 11.4% (8.7% to 14.3%).
- Malignant lesions: 19.7% (14.2% to 25.7%).

IoU and Dice compare the bilinearly resized map thresholded at 50% of its coarse positive maximum against the lesion mask; this threshold was fixed before evaluation. Peak-inside-lesion tests the highest-activation pixel. Energy measures the fraction of total positive map activation within the mask; lesion area is its uniform-attention reference. Zero-positive maps count as misses and zero overlap/energy. The target is malignant probability even for benign images; benign-mask overlap therefore describes malignant-score attention rather than an expectation that the model should detect benign lesions. Grad-CAM is a coarse attention method, not a segmentation model.

Recorded-group bootstrap 95% intervals (1,000 resamples), per-image measurements, maps, mask counts, fold summaries, SHAP values and feature rankings are saved here. Intervals condition on these fitted models and known duplicate groups. No selected image examples are included.

[Quantitative summary figure](quantitative_xai.png)

Method references: [Grad-CAM original paper](https://arxiv.org/abs/1610.02391), [SHAP documentation](https://shap.readthedocs.io/en/stable/).
