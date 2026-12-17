This repository contains the data quality control pipeline and PC-MTL model
for constructing and modeling a national-scale matched satellite-in-situ
dataset from remote sensing reflectance.

Environment Requirements

- Google Earth Engine (GEE) Code Editor (for JavaScript satellite matching)
- Python 3.8 - 3.11
- Python packages: pandas, numpy, scikit-learn, matplotlib, seaborn, torch, joblib

Install Python dependencies:
  pip install pandas numpy scikit-learn matplotlib seaborn torch joblib

File Structure

  01_GEE_Landsat_Matchup.js          Landsat 8/9 satellite-in-situ matching
  02_GEE_Sentinel2_Matchup.js        Sentinel-2 satellite-in-situ matching
  03_Data_Cleaning_and_QC.py         Five-step data quality control and filtering
  04_PC_MTL_Train_and_Evaluate.py    PC-MTL five-fold CV, full-model training, test evaluation
  README.txt                         This document

Pipeline Execution Order

Step 1: Satellite Matchup Extraction
  Run 01_GEE_Landsat_Matchup.js and 02_GEE_Sentinel2_Matchup.js on the GEE Code
  Editor to export matched satellite-in-situ CSV files.

Step 2: Data Quality Control
  Run 03_Data_Cleaning_and_QC.py locally to perform:
  - Physical and spectral boundary constraints
  - Spatial homogeneity filtering (CV <= 0.2, auto-relax to 0.3)
  - Isolation Forest multivariate outlier detection (contamination=0.05)
  - OWT-based robust regression (Huber, |z| <= 3)
  - 99.5th percentile truncation for water quality parameters

  Usage:
    python 03_Data_Cleaning_and_QC.py --input ./raw_data.csv --output_dir ./outputs

Step 3: PC-MTL Model Training and Evaluation
  Run 04_PC_MTL_Train_and_Evaluate.py locally to perform:
  - Station-independent five-fold cross-validation of PC-MTL
  - Full-model training on the fixed representative split (20,699 train /
    2,622 validation / 3,603 hold-out test)
  - Test-set evaluation of the full model (R2 and RMSE per target)

  Usage:
    python 04_PC_MTL_Train_and_Evaluate.py

Output Files

  matched_clean.csv                  Cleaned matched dataset (final output only)
  test_stations.npy                  Station-independent hold-out identifier list
  best_model_full.pth                Full PC-MTL model weights
  scaler_opt_full.pkl                Full-model optical-feature scaler
  scaler_drv_full.pkl                Full-model driver-feature scaler
  scaler_tgt_full.pkl                Full-model target scaler
  best_model_fold{0..4}.pth          Per-fold PC-MTL weights (five-fold CV)
  scaler_opt_fold{0..4}.pkl          Per-fold optical-feature scalers
  scaler_drv_fold{0..4}.pkl          Per-fold driver-feature scalers
  scaler_tgt_fold{0..4}.pkl          Per-fold target scalers
  training_history_full.csv          Epoch-wise training and validation loss
  cv_results.csv                     Per-fold R2 and RMSE (mean +- SD reported in Table 1)
  full_model_test_metrics.csv        Full-model R2 and RMSE on the 3,603-sample test set

Quality Control Steps Detail

Step 1 - Physical & Spectral Constraints:
  - Valid reflectance range [0, 1] for all six bands (Blue, Green, Red, NIR, SWIR1, SWIR2)
  - Red reflectance < 0.5 (water surface criteria)
  - Turbidity >= 50, or (Turbidity < 50 and NIR < Red)

Step 2 - Spatial Homogeneity (CV Filter):
  - Coefficient of variation (std/mean) calculated for Blue, Green, Red, NIR
  - CV <= 0.2 for all four bands; auto-relax to 0.3 if no samples retained

Step 3 - Isolation Forest:
  - Features: Red, NIR, log10(Turbidity)
  - Contamination rate: 0.05

Step 4 - OWT + Huber Regression:
  - K-Means clustering (n=4) on standardized six-band reflectance
  - Huber regression within each OWT (Red, NIR vs log10(Turbidity))
  - Retain samples with |residual_z| <= 3

Step 5 - Column-level WQ Cleaning:
-Physically plausible bounds applied to all water quality parameters:
	-WT: 0-40 °C
	-pH: 4-10
	-DO: 0.1-20 mg/L
	-Cond: 10-5000 µS/cm
	-CODMn: 0.1-100 mg/L
 	-NH3_N: 0.01-50 mg/L
	-TP: 0.005-10 mg/L
	-TN: 0.05-50 mg/L
	-Chla: 0.001-0.5 mg/L
	-Algal_Density: 1×10⁴-1×10⁹ cells/L
-Values above 99.5th percentile set to NaN

Model Architecture

The PC-MTL (Physics-Constrained Multi-Task Learning) model takes two inputs:
x_optics (8 dims: Blue, Green, Red, NIR, SWIR1, SWIR2, NDTI, BSI) and
x_drivers (10 dims: 1/3/7-day antecedent precipitation, cropland/urban/forest
fractions, normalized latitude, normalized longitude, sin(DOY), cos(DOY)).

  optics_encoder : Linear(8 -> 64) -> BatchNorm1d -> GELU -> Dropout(0.2)
  turbidity_head : Linear(64 -> 1), predicting log10(Turbidity + 1)
  driver_encoder : Linear(10 -> 64) -> BatchNorm1d -> GELU -> Dropout(0.2)
  fusion_layer   : GatedFusion(opt_dim=65, drv_dim=64, out_dim=64)
  biochem_head   : Linear(64 -> 32) -> GELU -> Linear(32 -> 3), predicting
                   log10(TN + 0.001), log10(TP + 0.001), log10(CODMn + 0.001)

Gated fusion (Eqs. 3-4 of the manuscript):
  g       = sigmoid(W_gate * [h_opt; y_turb; h_drv] + b_gate)   (129 -> 64)
  h_fused = g * W_opt [h_opt; y_turb] + (1 - g) * W_drv h_drv   (64 dim)

Loss:
  L = 0.5 * MSE(y_turb_hat, y_turb) + 1.5 * MSE(y_bio_hat, y_bio)

Training:
  Optimizer : Adam, lr = 1e-3, weight_decay = 1e-5
  Batch size: 512
  Max epochs: 200
  Early stop: patience = 30 on validation loss
  LR sched  : ReduceLROnPlateau (factor 0.5, patience 10) during CV only
  Gradient clipping: max_norm = 1.0
  Random seed: 42 (Python, NumPy, PyTorch, cuDNN deterministic)

Validation:
  - Station-independent splits (all samples from a station fall in a single subset)
  - Five-fold GroupKFold for architectural ablation and baseline benchmarking
  - Fixed representative split (20,699 train / 2,622 validation / 3,603 test)
    for full-model evaluation and all downstream analyses
  - All R2 and RMSE reported in the original physical domain (NTU; mg/L)

Note

This repository is for peer review purposes only. All rights reserved.
The in-situ water quality dataset is subject to institutional restrictions and
is not publicly redistributable.