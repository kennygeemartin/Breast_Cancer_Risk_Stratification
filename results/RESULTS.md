# Cross-validation rerun results

Actual reruns on the downloaded WDBC and audited BUSI images. Each outer-fold prediction is from a model that excluded that observation from training, preprocessing and selection. WDBC uses three repeats of five folds; BUSI uses five folds with recorded duplicate groups kept together. Training/validation/test proportions are approximately 64%/16%/20% per fold.

## Overall held-out performance

WDBC values are the mean ± sample SD of three complete out-of-fold repeats (569 cases per repeat). BUSI values pool one out-of-fold prediction for each of 765 images. SD describes repeat variation; it is not a confidence interval.

| Dataset | Model | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BUSI | CNN_augmented_balanced | 0.8196 | 0.4433 | 0.9555 | 0.5660 | 0.8228 | 0.1370 | 0.0922 |
| WDBC | LSTM | 0.9613 ± 0.0046 | 0.9371 ± 0.0109 | 0.9757 ± 0.0016 | 0.9475 ± 0.0066 | 0.9883 ± 0.0015 | 0.0287 ± 0.0006 | 0.0184 ± 0.0026 |
| WDBC | Logistic_Regression | 0.9772 ± 0.0053 | 0.9575 ± 0.0142 | 0.9888 ± 0.0000 | 0.9689 ± 0.0074 | 0.9949 ± 0.0004 | 0.0195 ± 0.0011 | 0.0150 ± 0.0041 |
| WDBC | MLP | 0.9766 ± 0.0027 | 0.9607 ± 0.0027 | 0.9860 ± 0.0056 | 0.9683 ± 0.0034 | 0.9945 ± 0.0011 | 0.0188 ± 0.0010 | 0.0149 ± 0.0021 |
| WDBC | Random_Forest | 0.9543 ± 0.0061 | 0.9214 ± 0.0119 | 0.9739 ± 0.0043 | 0.9376 ± 0.0085 | 0.9891 ± 0.0013 | 0.0343 ± 0.0023 | 0.0323 ± 0.0019 |
| WDBC | SVM | 0.9777 ± 0.0044 | 0.9607 ± 0.0072 | 0.9879 ± 0.0065 | 0.9699 ± 0.0059 | 0.9950 ± 0.0007 | 0.0200 ± 0.0020 | 0.0209 ± 0.0014 |
| WDBC | SVM_Calibrated | 0.9736 ± 0.0046 | 0.9465 ± 0.0098 | 0.9897 ± 0.0016 | 0.9640 ± 0.0065 | 0.9949 ± 0.0005 | 0.0235 ± 0.0009 | 0.0389 ± 0.0046 |
| WDBC | XGBoost | 0.9578 ± 0.0081 | 0.9324 ± 0.0027 | 0.9729 ± 0.0113 | 0.9428 ± 0.0104 | 0.9908 ± 0.0023 | 0.0303 ± 0.0029 | 0.0192 ± 0.0029 |

WDBC contains 357 benign and 212 malignant cases. Audited BUSI contains 562 non-malignant and 203 malignant images; normal and benign map to 0, malignant to 1. Per-fold class counts are saved in `cross_validation/fold_class_distributions.csv`.

## Training and generalization

Accuracy below is measured in inference mode at the restored validation-loss checkpoint, without random augmentation. Values are fold means ± sample SD. CNN training loss during fitting uses class weights, while validation loss is unweighted; their magnitudes are not directly comparable.

| Dataset | Model | Training accuracy | Validation accuracy | Outer-test accuracy |
|---|---|---:|---:|---:|
| BUSI | CNN_augmented_balanced | 0.8373 ± 0.0298 | 0.8176 ± 0.0299 | 0.8196 ± 0.0468 |
| WDBC | LSTM | 0.9696 ± 0.0062 | 0.9708 ± 0.0153 | 0.9614 ± 0.0161 |
| WDBC | Logistic_Regression | 0.9883 ± 0.0030 | 0.9825 ± 0.0130 | 0.9772 ± 0.0158 |
| WDBC | MLP | 0.9971 ± 0.0019 | 0.9766 ± 0.0175 | 0.9766 ± 0.0131 |
| WDBC | Random_Forest | 1.0000 ± 0.0000 | 0.9532 ± 0.0147 | 0.9543 ± 0.0152 |
| WDBC | SVM | 0.9868 ± 0.0074 | 0.9759 ± 0.0144 | 0.9778 ± 0.0123 |
| WDBC | SVM_Calibrated | 0.9850 ± 0.0066 | 0.9759 ± 0.0150 | 0.9737 ± 0.0155 |
| WDBC | XGBoost | 1.0000 ± 0.0000 | 0.9605 ± 0.0143 | 0.9578 ± 0.0176 |

## Neural training runs

| Dataset | Model | Fits | Epochs run, range | Best epoch, range |
|---|---|---:|---:|---:|
| BUSI | CNN_augmented_balanced | 5 | 16–28 | 8–20 |
| WDBC | LSTM | 15 | 11–37 | 3–29 |

[BUSI loss curves](cross_validation/busi_training_curves.png) · [BUSI accuracy curves](cross_validation/busi_training_accuracy.png) · [WDBC LSTM loss curves, repeat 1](cross_validation/wdbc_training_curves.png)

All fold histories, checkpoints, confusion counts, predictions, repeat results and conditional bootstrap intervals are saved in `cross_validation/`. [Protocol](cross_validation/PROTOCOL.md) records the settings and statistical scope. These are internal public-dataset reruns; BUSI group identifiers are duplicate groups, not verified patient identifiers. No fused or clinical deployment performance is claimed.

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
