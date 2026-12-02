# Validation-selected follow-up results

These experiments use the downloaded real WDBC and BUSI data and preserve the original split IDs. WDBC was freshly verified against UCI. The author-hosted BUSI page timed out; the documented public PNG mirror remains the source.

| Dataset | Model | Accuracy | Sensitivity | Specificity | F1 | AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BUSI | CNN | 0.2650 | 1.0000 | 0.0000 | 0.4189 | 0.7584 | 0.2651 | 0.2655 |
| WDBC | Logistic_Regression | 0.9767 | 0.9688 | 0.9815 | 0.9688 | 0.9988 | 0.0127 | 0.0302 |
| WDBC | LSTM | 0.9884 | 0.9688 | 1.0000 | 0.9841 | 1.0000 | 0.0081 | 0.0180 |
| WDBC | MLP | 0.9767 | 0.9375 | 1.0000 | 0.9677 | 1.0000 | 0.0138 | 0.0255 |
| WDBC | Random_Forest | 0.9767 | 0.9375 | 1.0000 | 0.9677 | 0.9991 | 0.0214 | 0.0493 |
| WDBC | XGBoost | 0.9767 | 0.9375 | 1.0000 | 0.9677 | 1.0000 | 0.0119 | 0.0253 |
| WDBC | SVM_validation_selected | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0105 | 0.0381 |
| BUSI | CNN_BN090 | 0.8462 | 0.6452 | 0.9186 | 0.6897 | 0.8616 | 0.1265 | 0.1071 |

## Model selection

BUSI candidate validation log losses:
- CNN_BN090: 0.3462
- MobileNetV2_frozen: 0.3492

Selected BUSI model: CNN_BN090. The rejected candidate was not evaluated on the test set in this follow-up.

The reported selected CNN was trained from scratch. It preserves the original architecture and configured training settings, changing only BatchNorm momentum from 0.99 to 0.90; its validation-selected checkpoint is used. No ImageNet pretraining enters its reported test performance.

WDBC selected SVM configuration: C=1, gamma=0.01, minimum validation log loss. The SVM gets all 86 held-out cases right; its Brier score and ECE are worse than the original LSTM. Higher test accuracy therefore does not mean every performance dimension improved.

## Confidence and interpretation

All bootstrap intervals are saved in confidence_intervals.csv. With perfect empirical accuracy, resampling the same correctly classified observations yields [1,1]; it does not establish perfect population accuracy. Supplemental Wilson accuracy intervals:
- WDBC SVM_validation_selected: 95.72% to 100.00%. 
- BUSI CNN_BN090: 76.99% to 90.04%. The image-level Wilson interval does not account for correlated BUSI duplicate groups; use its group-bootstrap intervals as the primary intervals.

The improved CNN still misses 11 of 31 malignant test images (64.5% sensitivity) and falsely flags 7 of 86 non-malignant images (91.9% specificity). The accuracy improvement does not establish clinical adequacy.

The test sets were previously inspected for the baseline experiment. Although every follow-up choice used validation data, these are exploratory follow-up results, not an independent confirmatory test. BUSI lacks verified patient identifiers. Pretrained CNN performance is a separate method using ImageNet training, and must not be attributed to the manuscript CNN. WDBC and BUSI remain unpaired; no fused diagnostic result is calculated.

All new confusion counts, test IDs, AUC, and Brier scores were independently verified from predictions. The complete protocol and search tables document favorable and unfavorable validation candidates.

---

<!-- ORIGINAL_BASELINE_RESULTS -->

# Experiment results

These are separate internal validation experiments. No fusion result is reported. BUSI lacks verified patient identifiers, so its performance is exploratory image-level validation.

| Dataset | Model | TP | TN | FP | FN | Accuracy | ROC-AUC | F1 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BUSI | CNN | 31 | 0 | 86 | 0 | 0.2650 | 0.7584 | 0.4189 | 0.2651 | 0.2655 |
| WDBC | Logistic Regression | 31 | 53 | 1 | 1 | 0.9767 | 0.9988 | 0.9688 | 0.0127 | 0.0302 |
| WDBC | LSTM | 31 | 54 | 0 | 1 | 0.9884 | 1.0000 | 0.9841 | 0.0081 | 0.0180 |
| WDBC | MLP | 30 | 54 | 0 | 2 | 0.9767 | 1.0000 | 0.9677 | 0.0138 | 0.0255 |
| WDBC | Random Forest | 30 | 54 | 0 | 2 | 0.9767 | 0.9991 | 0.9677 | 0.0214 | 0.0493 |
| WDBC | XGBoost | 30 | 54 | 0 | 2 | 0.9767 | 1.0000 | 0.9677 | 0.0119 | 0.0253 |

## 95% confidence intervals

Intervals use 1,000 percentile bootstrap resamples. These are conditional on the fitted model and do not capture training-seed variation.

| Dataset | Model | Metric | Estimate | Lower | Upper | Valid resamples |
|---|---|---|---:|---:|---:|---:|
| BUSI | CNN | accuracy | 0.2650 | 0.1607 | 0.3846 | 1000 |
| BUSI | CNN | sensitivity | 1.0000 | 1.0000 | 1.0000 | 1000 |
| BUSI | CNN | specificity | 0.0000 | 0.0000 | 0.0000 | 1000 |
| BUSI | CNN | precision | 0.2650 | 0.1607 | 0.3846 | 1000 |
| BUSI | CNN | f1 | 0.4189 | 0.2768 | 0.5556 | 1000 |
| BUSI | CNN | roc_auc | 0.7584 | 0.5995 | 0.8720 | 1000 |
| BUSI | CNN | brier | 0.2651 | 0.2578 | 0.2714 | 1000 |
| BUSI | CNN | ece | 0.2655 | 0.1460 | 0.3697 | 1000 |
| WDBC | Logistic Regression | accuracy | 0.9767 | 0.9419 | 1.0000 | 1000 |
| WDBC | Logistic Regression | sensitivity | 0.9688 | 0.9000 | 1.0000 | 1000 |
| WDBC | Logistic Regression | specificity | 0.9815 | 0.9375 | 1.0000 | 1000 |
| WDBC | Logistic Regression | precision | 0.9688 | 0.9000 | 1.0000 | 1000 |
| WDBC | Logistic Regression | f1 | 0.9688 | 0.9200 | 1.0000 | 1000 |
| WDBC | Logistic Regression | roc_auc | 0.9988 | 0.9946 | 1.0000 | 1000 |
| WDBC | Logistic Regression | brier | 0.0127 | 0.0038 | 0.0242 | 1000 |
| WDBC | Logistic Regression | ece | 0.0302 | 0.0192 | 0.0579 | 1000 |
| WDBC | LSTM | accuracy | 0.9884 | 0.9651 | 1.0000 | 1000 |
| WDBC | LSTM | sensitivity | 0.9688 | 0.9000 | 1.0000 | 1000 |
| WDBC | LSTM | specificity | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | LSTM | precision | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | LSTM | f1 | 0.9841 | 0.9474 | 1.0000 | 1000 |
| WDBC | LSTM | roc_auc | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | LSTM | brier | 0.0081 | 0.0013 | 0.0170 | 1000 |
| WDBC | LSTM | ece | 0.0180 | 0.0112 | 0.0386 | 1000 |
| WDBC | MLP | accuracy | 0.9767 | 0.9419 | 1.0000 | 1000 |
| WDBC | MLP | sensitivity | 0.9375 | 0.8437 | 1.0000 | 1000 |
| WDBC | MLP | specificity | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | MLP | precision | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | MLP | f1 | 0.9677 | 0.9152 | 1.0000 | 1000 |
| WDBC | MLP | roc_auc | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | MLP | brier | 0.0138 | 0.0012 | 0.0319 | 1000 |
| WDBC | MLP | ece | 0.0255 | 0.0102 | 0.0534 | 1000 |
| WDBC | Random Forest | accuracy | 0.9767 | 0.9419 | 1.0000 | 1000 |
| WDBC | Random Forest | sensitivity | 0.9375 | 0.8333 | 1.0000 | 1000 |
| WDBC | Random Forest | specificity | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | Random Forest | precision | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | Random Forest | f1 | 0.9677 | 0.9091 | 1.0000 | 1000 |
| WDBC | Random Forest | roc_auc | 0.9991 | 0.9959 | 1.0000 | 1000 |
| WDBC | Random Forest | brier | 0.0214 | 0.0083 | 0.0397 | 1000 |
| WDBC | Random Forest | ece | 0.0493 | 0.0348 | 0.0834 | 1000 |
| WDBC | XGBoost | accuracy | 0.9767 | 0.9419 | 1.0000 | 1000 |
| WDBC | XGBoost | sensitivity | 0.9375 | 0.8462 | 1.0000 | 1000 |
| WDBC | XGBoost | specificity | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | XGBoost | precision | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | XGBoost | f1 | 0.9677 | 0.9167 | 1.0000 | 1000 |
| WDBC | XGBoost | roc_auc | 1.0000 | 1.0000 | 1.0000 | 1000 |
| WDBC | XGBoost | brier | 0.0119 | 0.0002 | 0.0291 | 1000 |
| WDBC | XGBoost | ece | 0.0253 | 0.0056 | 0.0517 | 1000 |

## WDBC split counts

y             0    1
split               
test         54   32
train       250  148
validation   53   32

## BUSI split counts

y             0    1
split               
test         86   31
train       392  141
validation   84   31

WDBC LSTM: trained 29 epochs; best validation loss at epoch 21.

BUSI CNN: trained 9 epochs; best validation loss at epoch 1.

## Interpretation and limitations

The CNN predicts every test image as malignant at threshold 0.5. Its sensitivity of 1.0 is accompanied by specificity of 0.0, and does not demonstrate useful diagnostic behavior. Early stopping selected epoch 1 after nine epochs. Validation loss worsened while training performance improved. A separate development experiment is needed to investigate training and normalization behavior; this test set must not become a tuning set.

The WDBC LSTM makes one error and each baseline makes two on the same 86 cases. A one-case improvement on one split does not establish superiority. Perfect empirical AUC can yield a bootstrap interval of [1,1]; this reflects the observed sample, not certainty of perfect population discrimination.

Do not compare WDBC and BUSI metrics as a paired modality experiment. Their cases, sample sizes and observation types differ. Baseline comparisons within WDBC use the same test cases and threshold. No test-set tuning or post-test architecture adjustment was performed.

BUSI duplicate groups combine the published audit with perceptual similarity. Conflicting binary-label groups are excluded; all other known duplicate groups stay within one split. This is not a guarantee of patient independence. Images may retain annotations, axilla views, and other acquisition artifacts; these can affect model behavior.

Reliability diagrams and ECE are descriptive on small test samples; no calibration model was fitted. Grad-CAM and SHAP are model explanations, not clinical or causal validation. See README.md for complete sources, preprocessing, architecture decisions and statistical limitations.

All confusion counts and metrics were independently recomputed from saved test predictions. AUC was independently checked using its rank-statistic definition. Workbook formula caches were verified; native Excel recalculation was unavailable.