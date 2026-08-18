"""
evaluate_compare.py
----------------------
Menggabungkan hasil metrik semua model (GCN, GraphSAGE, RandomForest,
SVR, XGBoost) menjadi satu tabel perbandingan + grafik batang.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def combine_results(out_dir):
    with open(f"{out_dir}/results/gnn_metrics.json") as f:
        gnn_results = json.load(f)
    with open(f"{out_dir}/results/baseline_metrics.json") as f:
        baseline_results = json.load(f)

    all_results = {**gnn_results, **baseline_results}
    df = pd.DataFrame(all_results).T
    df.index.name = "Model"
    df = df.reset_index()
    df.to_csv(f"{out_dir}/results/model_comparison.csv", index=False)
    return df


def plot_comparison(df: pd.DataFrame, out_dir):
    metrics = ["RMSE", "MAE", "R2", "MAPE(%)"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 4.5))
    colors = ["#2E7D32", "#66BB6A", "#FF7043", "#42A5F5", "#AB47BC", "#FFCA28"]

    for ax, metric in zip(axes, metrics):
        ax.bar(df["Model"], df[metric], color=colors[: len(df)])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Perbandingan Performa Model Prediksi Spatio-Temporal (tbs_ton)", fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/figures/model_comparison.png", dpi=150)
    print(f"Grafik disimpan: {out_dir}/figures/model_comparison.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    df = combine_results(args.out_dir)
    print(df)
    plot_comparison(df, args.out_dir)
