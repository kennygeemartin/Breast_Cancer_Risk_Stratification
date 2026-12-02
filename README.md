# Breast cancer experiment rerun

## Cross-validation rerun (current results)

The current `results/RESULTS.md` reports actual repeated outer-fold WDBC experiments and duplicate-group BUSI experiments. Prior single-split results are retained in `results/history/single_split_results.md`. Run from the workspace root:

```powershell
.venv/Scripts/python.exe scripts/verify_cross_validation_inputs.py
.venv/Scripts/python.exe scripts/run_cross_validation.py wdbc
.venv/Scripts/python.exe scripts/run_cross_validation.py busi
.venv/Scripts/python.exe scripts/report_cross_validation.py
.venv/Scripts/python.exe scripts/evaluate_xai.py wdbc
.venv/Scripts/python.exe scripts/evaluate_xai.py busi
.venv/Scripts/python.exe scripts/evaluate_xai.py summarize
.venv/Scripts/python.exe scripts/package_cross_validation.py
```

The two `run_cross_validation.py` commands resume completed folds. Reporting requires all 105 WDBC and five BUSI model fits to finish and verifies saved predictions before updating the primary report. Settings, training-only augmentation, class weights, fold selection and statistical scope are in `results/cross_validation/PROTOCOL.md`. All restored-checkpoint training, validation and outer-test predictions are retained; performance is not selected from the most favorable fold.

The sections below document historical single-split experiments. Their split settings, augmentation settings and output locations differ from the current cross-validation protocol.

## Validation-selected follow-up

The subsequent improvement experiment preserves the baseline results and all original split IDs. Run its bounded validation searches with:

```powershell
.venv/Scripts/python.exe scripts/verify_online_sources.py
.venv/Scripts/python.exe scripts/improve_experiments.py wdbc
.venv/Scripts/python.exe scripts/improve_experiments.py transfer
.venv/Scripts/python.exe scripts/improve_experiments.py scratch
.venv/Scripts/python.exe scripts/improve_experiments.py finalize
.venv/Scripts/python.exe scripts/report_improvements.py
```

The transfer branch downloads official Keras ImageNet weights into the workspace. It is a new model using external pretraining, distinct from the manuscript CNN. `results/improvement/PROTOCOL.md` records the candidate grid and selection rules. BUSI uses minimum validation log loss to choose between the controlled BatchNorm variant and the pretrained CNN. WDBC adds a validation-selected RBF SVM. Thresholds remain 0.5.

The original test outcomes were already inspected before this follow-up was requested; follow-up test results must be described as exploratory. A fresh UCI download matched the original WDBC input. The BUSI authors' original download page timed out; its documented public PNG mirror is retained. This limitation is recorded rather than claiming an unavailable direct author download.

Historical follow-up tables, confidence intervals and figures are under `results/improvement`; its workbook is `outputs/improved_experiments/improved_metrics.xlsx`. Running the original report builders overwrites `results/RESULTS.md` with historical single-split results; run `report_cross_validation.py` afterward to restore the current cross-validation report.

## Scope

WDBC and BUSI are evaluated independently. There is no patient pairing between these datasets. No fused accuracy, AUC, or other diagnostic performance is calculated. WDBC describes cytological features extracted from fine needle aspirate images, rather than general clinical variables.

This is a new reproducible internal validation experiment, not a reconstruction of unavailable original manuscript results. The reviewer PDF linked in the request could not be retrieved; the supplied checklist is the specification. Architecture details absent from the checklist are explicit implementation choices below.

## Run

The isolated environment is `.venv`, with Python 3.11.9. From this directory:

```powershell
.venv/Scripts/python.exe scripts/run_experiments.py --branch wdbc
.venv/Scripts/python.exe scripts/run_experiments.py --branch busi
.venv/Scripts/python.exe scripts/build_report.py
```

The input archives are `data/wdbc.zip` and `data/busi_verified.zip`, with the published duplicate audit in `data/busi_correspondence.xml`. Outputs go to `results`. Exact installed dependency versions are recorded in `requirements-lock.txt`; operating system, hardware, TensorFlow devices, and seed are recorded in `results/environment.json`.

## WDBC

- Original UCI source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Citation: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- 569 observations; 30 numeric features. ID and diagnosis are excluded from predictors. B maps to 0 and M maps to 1.
- A stratified 70/30 split is followed by a stratified equal split of the remaining 30% into validation and test, using seed 42. Integer rounding produces the recorded realized counts.
- StandardScaler is fitted exclusively on the training observations. Trees use unscaled inputs; logistic regression, MLP, and LSTM use standardized inputs.
- The LSTM input has ten rows, in the feature order radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension. Each row contains that measurement's mean, standard error, and worst value. These are not temporal steps.
- LSTM: 64 units returning sequences, dropout .30, 32 units, Dense(32, ReLU), dropout .30, Dense(16, ReLU), Dense(1, sigmoid). Adam .001.
- Baselines use fixed, documented parameters, with no test-set tuning: logistic regression (max_iter 5000); random forest (100 trees); XGBoost (100 trees, depth 6, learning rate .3); MLP (one 100-unit ReLU hidden layer, max_iter 2000). Full fitted parameters are saved. MLP's own convergence rule is used, not the LSTM validation callback.
- The recurrent architecture is a hypothesis about interactions among ordered feature groups, not an established advantage or a biological sequence. Baseline comparisons test whether its added complexity helps; a superior result would not establish temporal validity. Feature-order sensitivity and repeated-seed validation would be additional experiments.

## BUSI

- Original dataset paper: Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images. Data in Brief, 28, 104863. https://doi.org/10.1016/j.dib.2019.104863
- Download mirror: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
- The mirror's provenance is reported explicitly; it is not represented as a direct author-hosted download.
- Normal and benign map to non-malignant (0); malignant maps to 1. The original expected distribution is 133 normal, 437 benign, and 210 malignant, giving 570 non-malignant and 210 malignant before curation. Actual observed counts and post-curation counts are saved.
- Segmentation masks are excluded from predictors. Images are converted to grayscale, resized to 128 x 128 with OpenCV INTER_AREA, and divided by 255. These preprocessing choices are newly specified because the checklist did not provide them. No augmentation, oversampling, or segmentation masks are used.
- Independently published duplicate pairs from Table B1 of Pawlowska et al. (2023), DOI 10.1016/j.dib.2023.109247, are connected into groups. Additional suspected duplicates are connected using a 63-bit DCT perceptual hash with Hamming distance at most 6. Groups containing conflicting binary labels are quarantined. Group membership is determined before splitting. Candidate pairs are retained for review; heuristic similarity can both miss duplicates and link distinct images. Original benign/normal disagreements remain binary non-malignant but are visible in the source audit.
- Twenty stratified group folds are assigned using seed 42: folds 0-2 test, 3-5 validation, 6-19 training. This targets 15/15/70 while keeping duplicate groups intact. Group sizes can make realized proportions differ from these targets; manifests and actual counts take precedence over nominal percentages.
- No verified patient IDs are provided by this archive. Duplicate grouping does not establish patient independence. CNN metrics and group-bootstrap intervals are exploratory image-level internal validation, not validated clinical performance on new patients.
- CNN: four Conv2D blocks with 32,64,128,256 filters; 3 x 3 kernels, same padding, ReLU; each followed by batch normalization and 2 x 2 max pooling. Global average pooling, Dense(128, ReLU), dropout .40, Dense(64, ReLU), Dense(1, sigmoid). Adam .0001.
- Width doubles as spatial resolution decreases; global pooling limits parameters and dropout regularizes the classifier. These are design motivations, not evidence of an optimal architecture.

## Training and evaluation

Both neural networks use binary cross-entropy, batch size 32, at most 50 epochs, early stopping on validation loss (patience 8, best weights restored), and ReduceLROnPlateau (factor .5, patience 4, minimum 1e-6). Seed 42 is set for Python, NumPy, and TensorFlow, and deterministic TensorFlow operations are enabled. Hardware and library changes may still affect reproducibility.

The test set is evaluated after training. A threshold of 0.5 is fixed in advance for all models. No calibrator is fitted in this run: reliability diagrams, Brier scores, and ECE measure raw model calibration. Test labels are never used to fit a calibrator or select a decision threshold. ECE uses ten equal-width probability bins, weighted by the number of test observations in each bin; empty bins contribute zero.

Positive means malignant. Confusion matrix rows are actual labels and columns predicted labels, both ordered 0,1. Accuracy=(TP+TN)/N; sensitivity=TP/(TP+FN); specificity=TN/(TN+FP); precision=TP/(TP+FP); F1=2TP/(2TP+FP+FN). ROC-AUC uses continuous malignant probabilities. Undefined ratios are missing, not silently changed to zero.

Percentile 95% confidence intervals use 1,000 resamples with seed 42. WDBC resamples observations; BUSI resamples duplicate groups and includes all observations within selected groups. The intervals are conditional on this training run and held-out sample, and do not capture training-seed variation or external population shift. Invalid bootstrap statistics are omitted per metric and their valid counts reported. The same bootstrap sampling scheme is used across models within a branch.

SHAP explains the LSTM on standardized test features using 50 training background observations, KernelExplainer and 128 samples per explained observation. This is a computational approximation, not causal evidence. Grad-CAM always targets the malignant output from the final convolution. One available test example from each true/predicted class combination is selected by fixed manifest order, rather than selected for an attractive heatmap.

## Audit outputs

- `split_manifest.csv`: stable IDs, labels, and split assignment.
- `test_predictions.csv` per model: test IDs, truth, probabilities, predictions, bootstrap groups.
- `model_comparison.csv`: confusion counts, metrics, Brier score, ECE.
- `confidence_intervals.csv`: estimates, percentile limits, and valid resample counts.
- Neural checkpoints, architectures, training logs and plots; SHAP values and plot; Grad-CAM examples and selection IDs.
- `data_provenance.json`: source archive hashes and origins.

CSV tables can be opened directly in spreadsheet software. ROC-AUC and bootstrap limits require the saved per-case probabilities; they cannot be recovered from a confusion matrix alone.

The metric-verification workbook is `outputs/breast_cancer_rerun/reviewer_metrics.xlsx`. The preferred Artifact Tool spreadsheet runtime was unavailable on this computer, so the permitted XlsxWriter fallback is used. Formula caches are checked against independently recomputed prediction metrics. Native Excel recalculation was not available. The main results and limitations are in `results/RESULTS.md`.

In this run, the CNN's selected Grad-CAM examples have no positive activation after ReLU. The figure explicitly labels this outcome; no artificial colored heatmap is substituted. The example IDs and raw activation maps are saved. A zero map should not be interpreted as lesion localization.

## References for implementation and limitations

- BUSI duplicate/label correspondence: https://pmc.ncbi.nlm.nih.gov/articles/PMC10293973/
- Stratified group splitting: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
- TensorFlow random seeds: https://www.tensorflow.org/api_docs/python/tf/keras/utils/set_random_seed

Before manuscript submission, review the duplicate candidate audit, disclose patient-ID limitations, and report all models rather than choosing a favorable test result. These experiments cannot guarantee reviewer acceptance or replace external patient-level validation.

## Quantitative explainable AI audit

Current explanation results are in `results/cross_validation/xai/RESULTS_XAI.md`. All LSTM folds contribute to SHAP ranking stability; all BUSI held-out images contribute to the Grad-CAM audit, with nonempty lesion masks used for localization metrics. Illustrative examples have been removed. The old first-fold explanation command now runs the full quantitative evaluation.
