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
