"""
scatter_analysis.py
----------------------
Scatter plot ANALISIS Aktual vs Prediksi (tbs_ton) untuk setiap model,
memakai data test-set yang sudah diexport ke predictions.db
(src/export_predictions.py). Titik yang semakin dekat ke garis diagonal
y=x berarti prediksi semakin akurat.

Jalankan:
    python src/scatter_analysis.py
"""
import argparse
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import regression_metrics

MODEL_COLORS = {
    "GraphSAGE": "#2E7D32",
    "GCN": "#66BB6A",
    "RandomForest": "#FF7043",
    "XGBoost": "#42A5F5",
    "SVR": "#AB47BC",
}


def load_predictions(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT model, actual_tbs_ton, predicted_tbs_ton FROM predictions", conn)
    conn.close()
    return df


def plot_scatter_grid(df, out_path, max_points_per_model=4000, seed=42):
    models = [m for m in MODEL_COLORS if m in df["model"].unique()]
    n = len(models)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5 * nrows))
    axes = np.array(axes).reshape(-1)
    rng = np.random.default_rng(seed)

    lims_all = (df["actual_tbs_ton"].min(), df["actual_tbs_ton"].max())

    for i, model in enumerate(models):
        ax = axes[i]
        sub = df[df["model"] == model]
        if len(sub) > max_points_per_model:
            idx = rng.choice(len(sub), size=max_points_per_model, replace=False)
            sub_plot = sub.iloc[idx]
        else:
            sub_plot = sub

        metrics = regression_metrics(sub["actual_tbs_ton"].values, sub["predicted_tbs_ton"].values)

        ax.scatter(sub_plot["actual_tbs_ton"], sub_plot["predicted_tbs_ton"],
                   s=10, alpha=0.35, color=MODEL_COLORS.get(model, "#555"), edgecolors="none")

        lo, hi = lims_all
        pad = (hi - lo) * 0.03
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#333", linewidth=1.2,
                linestyle="--", label="y = x (prediksi sempurna)")

        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{model}\nR²={metrics['R2']:.3f}  RMSE={metrics['RMSE']:.2f}  MAPE={metrics['MAPE(%)']:.1f}%",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Aktual (ton)")
        ax.set_ylabel("Prediksi (ton)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Scatter Plot: Aktual vs Prediksi (tbs_ton) per Model — Test Set", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Grafik disimpan: {out_path}")


def plot_residuals_grid(df, out_path, max_points_per_model=4000, seed=42):
    """Grafik tambahan: residual (prediksi - aktual) vs aktual, untuk
    melihat apakah model bias sistematis pada rentang nilai tertentu
    (mis. cenderung under/over-predict pada tbs_ton rendah/tinggi)."""
    models = [m for m in MODEL_COLORS if m in df["model"].unique()]
    n = len(models)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows))
    axes = np.array(axes).reshape(-1)
    rng = np.random.default_rng(seed)

    for i, model in enumerate(models):
        ax = axes[i]
        sub = df[df["model"] == model].copy()
        sub["residual"] = sub["predicted_tbs_ton"] - sub["actual_tbs_ton"]
        if len(sub) > max_points_per_model:
            idx = rng.choice(len(sub), size=max_points_per_model, replace=False)
            sub_plot = sub.iloc[idx]
        else:
            sub_plot = sub

        ax.scatter(sub_plot["actual_tbs_ton"], sub_plot["residual"],
                   s=10, alpha=0.35, color=MODEL_COLORS.get(model, "#555"), edgecolors="none")
        ax.axhline(0, color="#333", linewidth=1.2, linestyle="--")
        ax.set_title(model, fontsize=11, fontweight="bold")
        ax.set_xlabel("Aktual (ton)")
        ax.set_ylabel("Residual (Prediksi - Aktual)")
        ax.grid(alpha=0.25)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Analisis Residual per Model — Test Set", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Grafik disimpan: {out_path}")


def run(db_path="outputs/results/predictions.db", out_dir="outputs"):
    df = load_predictions(db_path)
    plot_scatter_grid(df, f"{out_dir}/figures/scatter_actual_vs_predicted.png")
    plot_residuals_grid(df, f"{out_dir}/figures/residuals_per_model.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="outputs/results/predictions.db")
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()
    run(args.db, args.out_dir)
