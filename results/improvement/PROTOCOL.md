# Validation-selected improvement experiment

This follow-up was requested after the original baseline test results had been inspected. It preserves every original split and duplicate group. Improved performance on the reused test set is exploratory follow-up evidence, not a newly independent confirmation. No synthetic observations or segmentation masks are used as predictors.

## Source verification

A fresh original UCI WDBC archive was retrieved and its SHA-256 matched the original experiment input. BUSI's author-hosted Cairo University page was attempted with and without `www`; both timed out. The existing public BUSI PNG archive from the documented Kaggle mirror is used. Matching original class counts and published duplicate filenames supports its identity, but a direct author-hosted archive comparison was unavailable. See `source_checks.json` and the original `results/data_provenance.json` for URLs, hashes and request outcomes.

## Prespecified model development

1. WDBC RBF SVM: C in {0.1,1,10,100}; gamma in {scale,0.01,0.1}. Probability estimation uses training data only. StandardScaler fits training data only. Select the configuration minimizing validation log loss. Keep threshold 0.5. Evaluate the selected model once on the original WDBC test cases.
2. BUSI controlled CNN correction: retain the original architecture, initialization seed, grayscale 128x128 preprocessing, optimizer, learning rate, batch size, early stopping and learning-rate schedule. Change only BatchNorm momentum from 0.99 to 0.90. The hypothesis is that default moving statistics lag behind small-dataset training, causing a training/inference mismatch. This is a hypothesis to investigate, not an established causal explanation of the original failure.
3. BUSI transfer learning: official Keras MobileNetV2 with ImageNet weights; frozen 1280-dimensional pooled features. Replicate grayscale into three channels and apply MobileNetV2 preprocessing. Standardize features using training data only. Fit logistic sigmoid heads with C in {0.001,0.01,0.1,1,10} and class_weight in {None,balanced}. Choose by validation log loss. No BUSI test features enter fitting or model selection.
4. Select between the two BUSI candidate families by minimum validation log loss, with a fixed test threshold of 0.5. Evaluate only the selected family's test predictions in this follow-up.

All validation candidate scores are retained. No claim of improvement is made until measured. All test metrics, including unfavorable ones, are reported. WDBC and BUSI remain separate. ImageNet pretraining is external training data and a methodological departure from the manuscript's CNN, not a reproduction of that architecture.

The bootstrap method remains 1,000 percentile resamples, observations for WDBC and duplicate groups for BUSI. The uncertainty is conditional on the selected fitted model and does not account for validation model-selection uncertainty. Verify any apparent gain with independent patient-level data before claiming clinical improvement.

## Technical references

- UCI WDBC: https://doi.org/10.24432/C5DW2B
- Original BUSI paper: https://doi.org/10.1016/j.dib.2019.104863
- BatchNorm training/inference behavior and momentum: https://keras.io/api/layers/normalization_layers/batch_normalization/
- Official MobileNetV2 weights and preprocessing: https://keras.io/api/applications/mobilenet/
