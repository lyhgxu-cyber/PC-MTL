#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_full_verC.py

5-fold GroupKFold training of PC-MTL model with:
- 8 optical features (6 bands + NDTI + BSI)
- 10 environmental drivers (precip, LULC, lat/lon norm, sin/cos DOY)
- Gated fusion module
- Loss weights: 0.5 (turbidity) / 1.5 (biochemical targets)

Outputs per fold: best_model_fold{i}.pth, scaler_*.pkl
Outputs overall: fold_results_verC.csv

Usage:
    python train_full_verC.py --data_path ./data.csv --output_dir ./outputs
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
import joblib

# ======================== ARGPARSE ================================
parser = argparse.ArgumentParser(description='PC-MTL training (Version C)')
parser.add_argument('--data_path', type=str, required=True,
                    help='Path to cleaned CSV file')
parser.add_argument('--output_dir', type=str, default='./model_outputs_verC',
                    help='Directory to save models and scalers')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ======================== CONFIG ================================
optics_raw = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
driver_cols = [
    'Precip_1d_mm', 'Precip_3d_mm', 'Precip_7d_mm',
    'LULC_Forest_Pct', 'LULC_Crop_Pct', 'LULC_Urban_Pct',
    'Lat_Norm', 'Lon_Norm', 'Time_Sin', 'Time_Cos'
]
target_cols = ['logTurbidity', 'logTN', 'logTP', 'logCODMn']

BATCH_SIZE = 256
EPOCHS = 200
LR = 1e-3
PATIENCE = 30
HIDDEN_DIM = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ======================== DATA LOADING ===========================
print("Loading data...")
df = pd.read_csv(args.data_path, low_memory=False)
df = df[df['Basin_ID'] != -1].copy()

eps = 1e-8
df['NDTI'] = (df['Red'] - df['Green']) / (df['Red'] + df['Green'] + eps)
df['BSI'] = ((df['SWIR1'] + df['Red']) - (df['NIR'] + df['Blue'])) / \
            ((df['SWIR1'] + df['Red']) + (df['NIR'] + df['Blue']) + eps)
df['logTurbidity'] = np.log10(df['Turbidity'] + 1)
df['logTN'] = np.log10(df['TN'] + 0.001)
df['logTP'] = np.log10(df['TP'] + 0.001)
df['logCODMn'] = np.log10(df['CODMn'] + 0.001)

optics_cols = optics_raw + ['NDTI', 'BSI']
required = optics_cols + driver_cols + target_cols + ['Station_Unique_ID']
df = df.dropna(subset=required)
print(f"Effective samples: {len(df)}")

# ======================== DATASET CLASS ==========================
class WQDataset(Dataset):
    def __init__(self, X_opt, X_drv, Y):
        self.X_opt = torch.tensor(X_opt, dtype=torch.float32)
        self.X_drv = torch.tensor(X_drv, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X_opt)

    def __getitem__(self, idx):
        return self.X_opt[idx], self.X_drv[idx], self.Y[idx]

# ======================== MODEL DEFINITION =======================
class GatedFusion(nn.Module):
    def __init__(self, opt_dim, drv_dim, out_dim):
        super().__init__()
        self.fc_opt = nn.Linear(opt_dim, out_dim)
        self.fc_drv = nn.Linear(drv_dim, out_dim)
        self.gate = nn.Sequential(
            nn.Linear(opt_dim + drv_dim, out_dim),
            nn.Sigmoid()
        )

    def forward(self, opt_feat, drv_feat):
        h_opt = self.fc_opt(opt_feat)
        h_drv = self.fc_drv(drv_feat)
        g = self.gate(torch.cat([opt_feat, drv_feat], dim=1))
        return g * h_opt + (1 - g) * h_drv

class PC_MTL_Net_Advanced(nn.Module):
    def __init__(self, optics_dim=8, driver_dim=10, hidden_dim=64):
        super().__init__()
        self.optics_encoder = nn.Sequential(
            nn.Linear(optics_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.turbidity_head = nn.Linear(hidden_dim, 1)
        self.driver_encoder = nn.Sequential(
            nn.Linear(driver_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.fusion_layer = GatedFusion(hidden_dim + 1, hidden_dim, hidden_dim)
        self.biochem_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3)
        )

    def forward(self, x_optics, x_drivers):
        opt_feat = self.optics_encoder(x_optics)
        pred_logT = self.turbidity_head(opt_feat)
        drv_feat = self.driver_encoder(x_drivers)
        opt_phys_feat = torch.cat([opt_feat, pred_logT], dim=1)
        fused_feat = self.fusion_layer(opt_phys_feat, drv_feat)
        pred_biochem = self.biochem_head(fused_feat)
        return pred_logT, pred_biochem

# ======================== 5-FOLD GROUPKFOLD ======================
groups = df['Station_Unique_ID'].values
gkf = GroupKFold(n_splits=5)
fold_results = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(df, groups=groups)):
    print(f"\n{'='*60}\nFold {fold+1}/5\n{'='*60}")

    train_val_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Split 80% train / 10% val from the 90% training pool
    unique_stations = train_val_df['Station_Unique_ID'].unique()
    np.random.seed(42)
    val_stations = np.random.choice(
        unique_stations,
        size=int(0.111 * len(unique_stations)),  # ~10% of total (10/90)
        replace=False
    )
    val_mask = train_val_df['Station_Unique_ID'].isin(val_stations)
    val_df = train_val_df[val_mask].copy()
    train_df = train_val_df[~val_mask].copy()

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Scalers fitted on training only
    scaler_opt = StandardScaler().fit(train_df[optics_cols])
    scaler_drv = StandardScaler().fit(train_df[driver_cols])
    scaler_tgt = StandardScaler().fit(train_df[target_cols])

    X_train_opt = scaler_opt.transform(train_df[optics_cols])
    X_val_opt   = scaler_opt.transform(val_df[optics_cols])
    X_test_opt  = scaler_opt.transform(test_df[optics_cols])

    X_train_drv = scaler_drv.transform(train_df[driver_cols])
    X_val_drv   = scaler_drv.transform(val_df[driver_cols])
    X_test_drv  = scaler_drv.transform(test_df[driver_cols])

    Y_train = scaler_tgt.transform(train_df[target_cols])
    Y_val   = scaler_tgt.transform(val_df[target_cols])
    Y_test  = scaler_tgt.transform(test_df[target_cols])

    train_loader = DataLoader(WQDataset(X_train_opt, X_train_drv, Y_train),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(WQDataset(X_val_opt, X_val_drv, Y_val),
                              batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(WQDataset(X_test_opt, X_test_drv, Y_test),
                              batch_size=BATCH_SIZE, shuffle=False)

    model = PC_MTL_Net_Advanced(optics_dim=8, driver_dim=10, hidden_dim=HIDDEN_DIM).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val_loss = float('inf')
    patience_cnt = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for X_opt, X_drv, Y in train_loader:
            X_opt, X_drv, Y = X_opt.to(DEVICE), X_drv.to(DEVICE), Y.to(DEVICE)
            optimizer.zero_grad()
            pred_logT, pred_bio = model(X_opt, X_drv)

            loss_turb = criterion(pred_logT, Y[:, 0:1])
            loss_bio = criterion(pred_bio, Y[:, 1:4])
            loss = 0.5 * loss_turb + 1.5 * loss_bio   # Weighted: emphasize biochemical tasks

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_opt.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_opt, X_drv, Y in val_loader:
                X_opt, X_drv, Y = X_opt.to(DEVICE), X_drv.to(DEVICE), Y.to(DEVICE)
                pred_logT, pred_bio = model(X_opt, X_drv)
                loss_turb = criterion(pred_logT, Y[:, 0:1])
                loss_bio = criterion(pred_bio, Y[:, 1:4])
                loss = 0.5 * loss_turb + 1.5 * loss_bio
                val_loss += loss.item() * X_opt.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_cnt = 0
            torch.save(model.state_dict(),
                       os.path.join(args.output_dir, f'best_model_fold{fold}.pth'))
            joblib.dump(scaler_opt,
                        os.path.join(args.output_dir, f'scaler_opt_fold{fold}.pkl'))
            joblib.dump(scaler_drv,
                        os.path.join(args.output_dir, f'scaler_drv_fold{fold}.pkl'))
            joblib.dump(scaler_tgt,
                        os.path.join(args.output_dir, f'scaler_tgt_fold{fold}.pkl'))
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # ---- Evaluation on test set ----
    model.load_state_dict(torch.load(
        os.path.join(args.output_dir, f'best_model_fold{fold}.pth')
    ))
    model.eval()

    preds_logT, preds_bio = [], []
    with torch.no_grad():
        for X_opt, X_drv, _ in test_loader:
            X_opt, X_drv = X_opt.to(DEVICE), X_drv.to(DEVICE)
            p_logT, p_bio = model(X_opt, X_drv)
            preds_logT.append(p_logT.cpu().numpy())
            preds_bio.append(p_bio.cpu().numpy())

    pred_logT = np.concatenate(preds_logT).flatten()
    pred_bio = np.concatenate(preds_bio)

    # Inverse transform
    Y_test_inv = scaler_tgt.inverse_transform(Y_test)
    pred_all = np.hstack([pred_logT.reshape(-1, 1), pred_bio])
    pred_all_inv = scaler_tgt.inverse_transform(pred_all)

    turb_true = 10**Y_test_inv[:, 0] - 1
    turb_pred = 10**pred_all_inv[:, 0] - 1
    tn_true   = 10**Y_test_inv[:, 1] - 0.001
    tn_pred   = 10**pred_all_inv[:, 1] - 0.001
    tp_true   = 10**Y_test_inv[:, 2] - 0.001
    tp_pred   = 10**pred_all_inv[:, 2] - 0.001
    cod_true  = 10**Y_test_inv[:, 3] - 0.001
    cod_pred  = 10**pred_all_inv[:, 3] - 0.001

    r2_turb = r2_score(turb_true, turb_pred)
    r2_tn   = r2_score(tn_true, tn_pred)
    r2_tp   = r2_score(tp_true, tp_pred)
    r2_cod  = r2_score(cod_true, cod_pred)

    fold_results.append({
        'fold': fold,
        'r2_turb': r2_turb,
        'r2_tn': r2_tn,
        'r2_tp': r2_tp,
        'r2_cod': r2_cod
    })

    print(f"Fold {fold} Test R²: Turbidity={r2_turb:.4f}, TN={r2_tn:.4f}, TP={r2_tp:.4f}, CODMn={r2_cod:.4f}")

# ======================== SUMMARY ================================
fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(os.path.join(args.output_dir, 'fold_results_verC.csv'), index=False)

print("\n" + "="*60)
print("Version C (Spatiotemporal + Gated Fusion + Weighted Loss) Summary")
print("="*60)
for res in fold_results:
    print(f"Fold {res['fold']}: Turb {res['r2_turb']:.4f}, TN {res['r2_tn']:.4f}, TP {res['r2_tp']:.4f}, CODMn {res['r2_cod']:.4f}")

print(f"\nMean ± Std:")
for target in ['r2_turb', 'r2_tn', 'r2_tp', 'r2_cod']:
    vals = [r[target] for r in fold_results]
    print(f"  {target}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")