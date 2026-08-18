"""
ablation_study.py
---------------------
ABLATION STUDY sungguhan untuk mengukur kontribusi komponen SPASIAL dan
TEMPORAL pada graph terhadap performa GraphSAGE. Memakai skema evaluasi
yang SAMA dengan cross_validation.py (5-fold walk-forward, kronologis per
tahun) supaya hasilnya adil dan bisa dibandingkan.

4 varian:
  1. Full Model   -> edge spasial + temporal (model utama)
  2. w/o Spatial  -> hanya edge temporal
  3. w/o Temporal -> hanya edge spasial
  4. w/o Both     -> tanpa edge (self-loop saja, setara model tanpa graph)

Jalankan:
    python src/ablation_study.py
    python src/ablation_study.py --sample_frac 0.15 --epochs 20   # uji cepat
"""
import argparse
import time

import pandas as pd

from data_preprocessing import load_and_prepare_raw, engineer_features, assign_walkforward_folds, apply_walkforward_split
from cross_validation import _train_gnn_fold
from utils import set_seed

VARIANTS = {
    "Full Model": "full",
    "w/o Spatial": "temporal_only",
    "w/o Temporal": "spatial_only",
    "w/o Both": "none",
}


def run_ablation(data_csv, model_name="GraphSAGE", n_folds=5, sample_frac=1.0,
                  epochs=500, min_year=2019, out_dir="outputs"):
    set_seed(42)
    df_raw = load_and_prepare_raw(data_csv, sample_frac=sample_frac)
    df = engineer_features(df_raw)
    fold_info = assign_walkforward_folds(df, n_folds=n_folds, min_year=min_year)

    print(f"Ablation Study untuk model: {model_name}")
    print("Definisi fold (walk-forward):")
    for f, info in fold_info.items():
        n_test = df["tahun_tanam"].isin(info["years"]).sum()
        print(f"  Fold {f+1}: {info['label']} ({n_test:,} baris test)")

    all_rows = []
    for variant_name, edge_mode in VARIANTS.items():
        print(f"\n=== Varian: {variant_name} (edge_mode={edge_mode}) ===")
        for f in sorted(fold_info.keys()):
            t0 = time.time()
            df_fold = apply_walkforward_split(df, fold_info, test_fold=f)
            n_train = (df_fold["split"] == "train").sum()
            if n_train == 0:
                print(f"  Fold {f+1}: DILEWATI (tidak ada training pool)")
                continue

            metrics, _, _ = _train_gnn_fold(model_name, df_fold, epochs, edge_mode=edge_mode)
            elapsed = round(time.time() - t0, 2)

            row = {
                "variant": variant_name,
                "edge_mode": edge_mode,
                "fold": f + 1,
                "test_period": fold_info[f]["label"],
                "RMSE": round(metrics["RMSE"], 3),
                "MAE": round(metrics["MAE"], 3),
                "MAPE(%)": round(metrics["MAPE(%)"], 2),
                "R2": round(metrics["R2"], 3),
                "time_sec": elapsed,
            }
            all_rows.append(row)
            print(f"  Fold {f+1} ({fold_info[f]['label']}): RMSE={row['RMSE']} "
                  f"MAPE={row['MAPE(%)']} R2={row['R2']} ({elapsed}s)")

    detail_df = pd.DataFrame(all_rows)
    detail_df.to_csv(f"{out_dir}/results/ablation_detail.csv", index=False)

    summary_rows = []
    for variant_name in VARIANTS:
        sub = detail_df[detail_df["variant"] == variant_name]
        summary_rows.append({
            "variant": variant_name,
            "RMSE_mean": round(sub["RMSE"].mean(), 3), "RMSE_std": round(sub["RMSE"].std(), 3),
            "MAPE_mean": round(sub["MAPE(%)"].mean(), 2), "MAPE_std": round(sub["MAPE(%)"].std(), 2),
            "R2_mean": round(sub["R2"].mean(), 3), "R2_std": round(sub["R2"].std(), 3),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(f"{out_dir}/results/ablation_summary.csv", index=False)

    print("\n=== Ringkasan Ablation Study (Mean ± Std, 5-fold walk-forward) ===")
    print(summary_df.to_string(index=False))

    return detail_df, summary_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--model", default="GraphSAGE", choices=["GraphSAGE", "GCN"])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--min_year", type=int, default=2019)
    ap.add_argument("--sample_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    run_ablation(args.data, args.model, args.n_folds, args.sample_frac,
                 args.epochs, args.min_year, args.out_dir)
