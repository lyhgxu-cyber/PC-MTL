PC-MTL: Physics-Constrained Multi-Task Learning for Water Quality Estimation
Anonymous Repository for Peer Review

This repository contains the complete processing pipeline for constructing a
national-scale matched satellite-in-situ dataset and training the PC-MTL
framework for simultaneous estimation of turbidity, Total Nitrogen (TN),
Total Phosphorus (TP), and Permanganate Index (CODMn) from remote sensing
reflectance.


Environment Requirements

- Google Earth Engine (GEE) Code Editor (for JavaScript satellite matching)
- Python 3.8 - 3.11
- PyTorch >= 1.12.0
- Python packages: pandas, numpy, scikit-learn, matplotlib, seaborn, joblib

Install Python dependencies:
  pip install -r requirements.txt


File Structure

  01_GEE_Landsat_Matchup.js          Landsat 8/9 satellite-in-situ matching
  02_GEE_Sentinel2_Matchup.js        Sentinel-2 satellite-in-situ matching
  03_Data_Cleaning_and_QC.py         Four-step data quality control and filtering
  04_PC_MTL_Train_and_Evaluate.py    PC-MTL model training with 5-fold GroupKFold
  requirements.txt                   Python package dependencies
  README.txt                         This document


Pipeline Execution Order

Step 1: Satellite Matchup Extraction
  Run 01_GEE_Landsat_Matchup.js and 02_GEE_Sentinel2_Matchup.js on the GEE Code
  Editor to export matched satellite-in-situ CSV files.

Step 2: Data Quality Control
  Run 03_Data_Cleaning_and_QC.py locally to perform:
  - Physical and spectral boundary constraints
  - Spatial homogeneity filtering (CV <= 0.2)
  - Isolation Forest multivariate outlier detection
  - OWT-based robust regression (Huber, |z| <= 3)
  - 99.5th percentile truncation for biochemical targets (TN, TP, CODMn)

  Usage:
    python 03_Data_Cleaning_and_QC.py --input ./raw_data.csv --output_dir ./cleaned_outputs

Step 3: Model Training
  Run 04_PC_MTL_Train_and_Evaluate.py to train the PC-MTL model with 5-fold
  GroupKFold cross-validation (strictly by station ID to prevent spatial leakage).

  Usage:
    python 04_PC_MTL_Train_and_Evaluate.py --data_path ./cleaned_outputs/LS_1day_clean_all_params.csv --output_dir ./model_outputs


Model Overview

- Input Features:
  8 optical features: Blue, Green, Red, NIR, SWIR1, SWIR2, NDTI, BSI
  10 environmental drivers: precipitation (1/3/7-day), LULC (forest/cropland/urban),
  normalized latitude/longitude, sin(DOY)/cos(DOY)

- Architecture: Dual-encoder with optics-guided gated fusion mechanism

- Physical Constraint: Intermediate turbidity prediction as an optical proxy

- Loss Function: Weighted MSE (lambda_turb = 0.5, lambda_bio = 1.5)

- Cross-Validation: 5-fold GroupKFold by station ID (80% train, 10% val, 10% test per fold)

- Uncertainty Quantification: Monte Carlo Dropout (100 forward passes)


Output Files

  LS_1day_clean_all_params.csv       Cleaned matched dataset
  Table_S1_Row_QC.csv                Row-level quality control log
  Table_S2_Column_QC.csv             Column-level QC log (TN, TP, CODMn)
  Fig_S2_CV.png                      CV distribution ECDF before/after filtering
  Fig_S3_IF_Hexbin.png               Isolation Forest outlier removal visualization
  Fig_S4_WQ_Params.png               KDE of CODMn, TN, TP before/after column cleaning
  best_model_fold{0..4}.pth          Trained model weights for each fold
  scaler_opt_fold{0..4}.pkl          Fitted optical feature scalers
  scaler_drv_fold{0..4}.pkl          Fitted driver feature scalers
  scaler_tgt_fold{0..4}.pkl          Fitted target scalers
  fold_results_verC.csv              R^2 metrics for all folds and targets


Note

This repository is for peer review purposes only. All rights reserved.
The in-situ water quality dataset is subject to institutional restrictions and
is not publicly redistributable.