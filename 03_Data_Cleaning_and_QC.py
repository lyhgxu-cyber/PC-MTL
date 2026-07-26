#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_Data_Cleaning_and_QC.py

Rigorous four-step quality control pipeline for satellite-in-situ matchups:
1) Physical & spectral boundary constraints
2) Spatial homogeneity filtering (CV <= 0.2, auto-relax to 0.3 if no data)
3) Multivariate anomaly detection (Isolation Forest, contamination=0.05)
4) OWT-based robust regression (K-Means n=4, Huber Regressor, |z| <= 3)

Column-level extreme-value truncation (99.5th percentile) is applied exclusively
to the three biochemical targets: TN, TP, and CODMn.

Supplementary figures generated: S2 (CV ECDF), S3 (IF Hexbin), S4 (WQ KDE).

Usage:
    python 03_Data_Cleaning_and_QC.py --input ./raw_data.csv --output_dir ./outputs

Requirements:
    pandas, numpy, scikit-learn, matplotlib, seaborn, joblib
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter, MaxNLocator
import warnings
warnings.filterwarnings('ignore')


# ======================== GLOBAL PLOT SETTINGS =========================
def set_plot_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 18,
        "axes.linewidth": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "figure.dpi": 600,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold"
    })


# ======================== STEP FUNCTIONS ==============================

def load_and_prepare_data(input_path: str) -> pd.DataFrame:
    """
    Load CSV, rename band columns, clip reflectance to [0,1], fill NaNs with median.
    """
    df = pd.read_csv(input_path, low_memory=False)
    df = df.rename(columns={
        "Blue_mean": "Blue", "Green_mean": "Green", "Red_mean": "Red",
        "NIR_mean": "NIR", "SWIR1_mean": "SWIR1", "SWIR2_mean": "SWIR2"
    })
    bands = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
    for col in bands:
        df[col] = df[col].fillna(df[col].median()).clip(0, 1)
    df["Turbidity"] = df["Turbidity"].clip(lower=1e-3, upper=5000)
    return df, bands


def step1_physical_spectral(df: pd.DataFrame, bands: list) -> pd.DataFrame:
    """
    Step 1: Exclude invalid spectra and high-reflectance (Red > 0.5).
    Additional rule: (Turbidity >= 50) OR (Turbidity < 50 AND NIR < Red).
    """
    mask_valid = (df["Turbidity"] > 0) & df[bands].notna().all(axis=1) & \
                 (df[bands] >= 0).all(axis=1) & (df[bands] <= 1).all(axis=1) & \
                 (df["Red"] < 0.5)
    mask_spectral = (df["Turbidity"] >= 50) | ((df["Turbidity"] < 50) & (df["NIR"] < df["Red"]))
    return df[mask_valid & mask_spectral].copy()


def step2_cv_filter(df: pd.DataFrame, threshold: float = 0.2) -> tuple:
    """
    Step 2: Spatial homogeneity based on CV across Blue, Green, Red, NIR.
    CV = stdDev / mean (with protection for zero mean).
    If no data remain after threshold, automatically relax to 0.3 and warn.
    Returns (filtered_df, used_threshold).
    """
    df_work = df.copy()
    cv_cols = []
    for b in ["Blue", "Green", "Red", "NIR"]:
        mean_col = b
        std_col = f"{b}_stdDev"
        if std_col not in df_work.columns:
            raise ValueError(f"Required column '{std_col}' not found in data.")
        df_work[f"{b}_CV"] = (df_work[std_col] / (df_work[mean_col].replace(0, 1e-6))).clip(0, 1)
        cv_cols.append(f"{b}_CV")

    mask = (df_work[cv_cols] <= threshold).all(axis=1)
    filtered = df_work[mask].copy()
    used = threshold

    if len(filtered) == 0 and threshold == 0.2:
        print("WARNING: CV <= 0.2 retains zero samples. Auto-relaxing to 0.3.")
        mask = (df_work[cv_cols] <= 0.3).all(axis=1)
        filtered = df_work[mask].copy()
        used = 0.3

    return filtered, used


def step3_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 3: Multivariate outlier detection using Isolation Forest
    on [Red, NIR, log10(Turbidity)], contamination=0.05.
    """
    df_work = df.copy()
    df_work["logT"] = np.log10(df_work["Turbidity"].replace(0, 1e-3))
    X_iso = StandardScaler().fit_transform(df_work[["Red", "NIR", "logT"]])
    iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    df_work["iso_label"] = iso.fit_predict(X_iso)
    return df_work[df_work["iso_label"] == 1].copy()


def step4_huber_owt(df: pd.DataFrame, bands: list) -> pd.DataFrame:
    """
    Step 4: OWT clustering (K-Means, n=4, on standardized 6 bands),
    then Huber regression within each OWT (Red, NIR vs logT).
    Keep samples with |residual_z| <= 3, using Huber's robust scale (MAD).
    """
    df_work = df.copy()
    df_work["logT"] = np.log10(df_work["Turbidity"].replace(0, 1e-3))

    X_owt = StandardScaler().fit_transform(df_work[bands])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_work["OWT"] = kmeans.fit_predict(X_owt)

    df_work["residual_z"] = np.nan
    for c in range(4):
        sub = df_work[df_work["OWT"] == c].dropna(subset=["Red", "NIR", "logT"])
        if len(sub) < 50:
            continue
        Xr = sub[["Red", "NIR"]]
        yr = sub["logT"]
        huber = HuberRegressor()
        huber.fit(Xr, yr)
        preds = huber.predict(Xr)
        df_work.loc[sub.index, "residual_z"] = (yr - preds) / huber.scale_

    return df_work[np.abs(df_work["residual_z"]) <= 3].copy()


def clean_wq_columns(df: pd.DataFrame) -> tuple:
    """
    Column-level quality control for the three biochemical targets (TN, TP, CODMn):
    - Apply physically plausible bounds
    - Truncate at 99.5th percentile (set to NaN, not delete rows)
    Returns cleaned DataFrame and a log list for Table S2.
    """
    wq_params = ['TN', 'TP', 'CODMn']
    existing = [p for p in wq_params if p in df.columns]
    df_out = df.copy()

    bounds = {
        'TN': (0.05, 50),
        'TP': (0.005, 10),
        'CODMn': (0.1, 100)
    }

    col_log = []
    for p in existing:
        initial = df_out[p].notna().sum()
        vmin, vmax = bounds[p]
        out_of_bounds = (df_out[p] < vmin) | (df_out[p] > vmax)
        df_out.loc[out_of_bounds, p] = np.nan
        if df_out[p].notna().sum() > 100:
            p995 = df_out[p].quantile(0.995)
            if p995 > vmax:
                p995 = vmax
            df_out.loc[df_out[p] > p995, p] = np.nan
        final = df_out[p].notna().sum()
        col_log.append({
            "Parameter": p,
            "Unit": "mg/L",
            "Initial_valid": initial,
            "Retained_valid": final,
            "Removed_invalid": initial - final,
            "Retention_%": round(100 * final / initial, 2) if initial > 0 else 0
        })
    return df_out, col_log


def generate_figures(df1, df2, df3, df4, d_final, output_dir: str):
    """
    Generate supplementary figures S2–S4 as PNG with 600 dpi.
    Fig S1 (time difference & spatial distribution) is excluded per request.
    """
    os.makedirs(output_dir, exist_ok=True)
    set_plot_style()

    # ---------- Fig S2: CV ECDF ----------
    fig_s2, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, (ax, b) in enumerate(zip(axes.flatten(), ["Blue", "Green", "Red", "NIR"])):
        if f"{b}_CV" in df1.columns and f"{b}_CV" in df2.columns:
            sns.ecdfplot(data=df1, x=f"{b}_CV", ax=ax, label="Before", color="gray", linestyle="--", linewidth=2)
            sns.ecdfplot(data=df2, x=f"{b}_CV", ax=ax, label="After", color="darkred", linewidth=2.5, linestyle="-")
            ax.axvline(0.2, color='black', linestyle=':', linewidth=1.5, label="Threshold")
            ax.set_xlim(0, 0.5)
            ax.set_xlabel(f"{b} CV", fontsize=22)
            ax.set_ylabel("Cumulative Probability", fontsize=22)
            ax.tick_params(axis='both', labelsize=20)
            ax.tick_params(axis='x', rotation=45)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            if i == 0:
                ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 0),
                          fontsize=20, handletextpad=0.2, borderpad=0.2)
    plt.subplots_adjust(wspace=0.25, hspace=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "Fig_S2_CV.png"), dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()

    # ---------- Fig S3: IF hexbin ----------
    fig_s3, axes = plt.subplots(1, 2, figsize=(12, 5))
    plt.subplots_adjust(wspace=0.18, left=0.08, right=0.92, bottom=0.12, top=0.93)
    ax_left = axes[0]
    inliers = df2[df2["iso_label"] == 1] if "iso_label" in df2.columns else df2
    outliers = df2[df2["iso_label"] == -1] if "iso_label" in df2.columns else pd.DataFrame()
    if len(inliers) > 0:
        ax_left.hexbin(inliers["Red"], inliers["logT"], gridsize=60, cmap="Blues", bins='log', mincnt=1, linewidths=0.2)
    if len(outliers) > 0:
        ax_left.scatter(outliers["Red"], outliers["logT"], facecolors='none', edgecolors='#d62728',
                        s=10, alpha=0.5, linewidth=0.8, zorder=3)
    ax_left.set_xlim(0, 0.5)
    ax_left.set_xlabel("Red Reflectance", fontsize=22)
    ax_left.set_ylabel(r"$\log_{10}(\text{Turbidity})$ [NTU]", fontsize=22)
    ax_left.tick_params(axis='both', labelsize=20)
    ax_left.spines['top'].set_visible(False)
    ax_left.spines['right'].set_visible(False)
    blue_dot = Line2D([0], [0], marker='o', color='w', markerfacecolor=to_rgba('steelblue', 0.85), markersize=10, label="Retained")
    red_dot = Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markeredgecolor='#d62728',
                     markeredgewidth=1.0, markersize=8, label="IF Outliers")
    ax_left.legend(handles=[blue_dot, red_dot], loc='lower center', bbox_to_anchor=(0.5, 0.9),
                   ncol=2, frameon=False, columnspacing=0.4, handletextpad=-0.4, borderpad=0.1,
                   prop={'size': 20, 'family': 'Times New Roman'})

    ax_right = axes[1]
    if len(d_final) > 0 and "logTurbidity" in d_final.columns:
        hb_right = ax_right.hexbin(d_final["Red"], d_final["logTurbidity"],
                                   gridsize=60, cmap="Blues", bins='log', mincnt=1, linewidths=0.2)
        ax_right.set_xlim(0, 0.5)
        ax_right.set_xlabel("Red Reflectance", fontsize=22)
        ax_right.set_ylabel(r"$\log_{10}(\text{Turbidity})$ [NTU]", fontsize=22)
        ax_right.tick_params(axis='both', labelsize=20)
        ax_right.spines['top'].set_visible(False)
        ax_right.spines['right'].set_visible(False)
        cb = plt.colorbar(hb_right, ax=ax_right, fraction=0.046, pad=0.02)
        cb.set_label(r"$\log_{10}(\text{Density Counts})$", size=20)
        cb.ax.tick_params(labelsize=18)
    plt.savefig(os.path.join(output_dir, "Fig_S3_IF_Hexbin.png"), dpi=600, bbox_inches='tight', pad_inches=0.05, facecolor='white')
    plt.close()

    # ---------- Fig S4: WQ KDE (CODMn, TN, TP) ----------
    selected = ['CODMn', 'TN', 'TP']
    available = [p for p in selected if p in d_final.columns and p in df4.columns]
    if len(available) == 3:
        fig_wq, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for i, p in enumerate(available):
            raw = df4[p].dropna()
            clean = d_final[p].dropna()
            if len(raw) > 0:
                sns.kdeplot(np.log10(raw + 1e-6), ax=axes[i], label="Raw (d4)", color="gray", linestyle="--", linewidth=2)
            if len(clean) > 0:
                sns.kdeplot(np.log10(clean + 1e-6), ax=axes[i], label="Cleaned", color="darkblue", linewidth=2.5)
            axes[i].set_xlabel(f"log10({p})", fontsize=20)
            axes[i].set_ylabel("Density", fontsize=20)
            axes[i].tick_params(axis='both', labelsize=18)
            axes[i].spines['top'].set_visible(False)
            axes[i].spines['right'].set_visible(False)
            if i == 0:
                axes[i].legend(frameon=False, fontsize=18, loc='upper left', bbox_to_anchor=(0, 1.2))
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "Fig_S4_WQ_Params.png"), dpi=600, bbox_inches='tight', facecolor='white')
        plt.close()


def log_row_step(step: str, rule: str, n0: int, n_rm: int, n_rt: int, log_list: list):
    """Append a row to the QC log."""
    retention = 0.0 if n0 == 0 else round(100 * n_rt / n0, 2)
    log_list.append({
        "Step": step,
        "Rule": rule,
        "Initial_rows": n0,
        "Removed_rows": n_rm,
        "Retained_rows": n_rt,
        "Retention_%": retention
    })


# ======================== MAIN PIPELINE ===============================

def main():
    parser = argparse.ArgumentParser(description="Data cleaning and QC for satellite-in-situ matchups.")
    parser.add_argument('--input', type=str, required=True,
                        help='Path to raw CSV file (e.g., LS_1day_all.csv)')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Directory to save cleaned data, logs, and figures')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading data...")
    df, bands = load_and_prepare_data(args.input)
    n0 = len(df)

    row_log = []

    print("Step 1: Physical & spectral constraints...")
    df1 = step1_physical_spectral(df, bands)
    log_row_step("Step1", "Physical (Red<0.5) + Spectral", n0, n0 - len(df1), len(df1), row_log)

    print("Step 2: Spatial homogeneity (CV filter)...")
    df2, used_cv = step2_cv_filter(df1, threshold=0.2)
    log_row_step("Step2", f"CV <= {used_cv}", len(df1), len(df1) - len(df2), len(df2), row_log)

    print("Step 3: Isolation Forest...")
    df3 = step3_isolation_forest(df2)
    log_row_step("Step3", "Isolation Forest (5%)", len(df2), len(df2) - len(df3), len(df3), row_log)

    print("Step 4: OWT + Huber regression...")
    df4 = step4_huber_owt(df3, bands)
    log_row_step("Step4", "Huber |z| <= 3", len(df3), len(df3) - len(df4), len(df4), row_log)

    print("Column-level WQ cleaning (TN, TP, CODMn)...")
    d_final, col_log = clean_wq_columns(df4)

    pd.DataFrame(row_log).to_csv(os.path.join(args.output_dir, "Table_S1_Row_QC.csv"), index=False)
    pd.DataFrame(col_log).to_csv(os.path.join(args.output_dir, "Table_S2_Column_QC.csv"), index=False, encoding='utf-8-sig')
    d_final.to_csv(os.path.join(args.output_dir, "LS_1day_clean_all_params.csv"), index=False)
    print(f"Final cleaned data saved to {args.output_dir}. Total rows: {len(d_final)}")

    print("Generating supplementary figures (S2, S3, S4)...")
    generate_figures(df1, df2, df3, df4, d_final, args.output_dir)

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()