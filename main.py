"""
main.py
--------
Menjalankan seluruh pipeline eksperimen dari awal sampai akhir:

  1. Parsing SQL -> CSV (jika data/dataset_raw.csv belum ada)
  2. Training baseline: Random Forest, SVR, XGBoost
  3. Training GNN: GCN, GraphSAGE
  4. Evaluasi & perbandingan semua model (tabel + grafik)
  5. Optimasi alokasi tenaga kerja: RF-ILP Branch & Bound

Contoh menjalankan (dari root folder project):
    python main.py --sql data/spasiotemporal.sql
    python main.py --sample_frac 0.2 --epochs 15      # uji cepat / debugging
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from parse_sql import parse_sql_dump                     # noqa: E402
import train_baseline                                     # noqa: E402
import train_gnn                                           # noqa: E402
import evaluate_compare                                    # noqa: E402
import optimization_rf_ilp                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", default=None, help="Path file .sql mentah (opsional)")
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--sample_frac", type=float, default=1.0,
                     help="Fraksi blok yang dipakai (1.0 = semua data, "
                          "gunakan nilai kecil untuk uji cepat)")
    ap.add_argument("--epochs", type=int, default=30, help="Epoch training GNN")
    ap.add_argument("--svr_max_train", type=int, default=15000)
    ap.add_argument("--budget_ratio", type=float, default=0.90)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--skip_baseline", action="store_true")
    ap.add_argument("--skip_gnn", action="store_true")
    ap.add_argument("--skip_optimization", action="store_true")
    args = ap.parse_args()

    os.makedirs(f"{args.out_dir}/models", exist_ok=True)
    os.makedirs(f"{args.out_dir}/figures", exist_ok=True)
    os.makedirs(f"{args.out_dir}/results", exist_ok=True)

    if args.sql and not os.path.exists(args.data):
        print(f"[1/5] Parsing {args.sql} -> {args.data}")
        df = parse_sql_dump(args.sql)
        df.to_csv(args.data, index=False)
    else:
        print(f"[1/5] Menggunakan dataset yang sudah ada: {args.data}")

    if not args.skip_baseline:
        print("\n[2/5] Training model baseline (RandomForest, SVR, XGBoost)...")
        train_baseline.run(args.data, args.sample_frac, args.svr_max_train, args.out_dir)
    else:
        print("\n[2/5] Melewati training baseline (--skip_baseline)")

    if not args.skip_gnn:
        print("\n[3/5] Training model GNN (GCN, GraphSAGE)...")
        train_gnn.run(args.data, args.sample_frac, args.epochs, args.out_dir)
    else:
        print("\n[3/5] Melewati training GNN (--skip_gnn)")

    print("\n[4/5] Evaluasi & perbandingan model...")
    comp_df = evaluate_compare.combine_results(args.out_dir)
    evaluate_compare.plot_comparison(comp_df, args.out_dir)
    print(comp_df)

    if not args.skip_optimization:
        print("\n[5/5] Optimasi alokasi tenaga kerja (RF-ILP Branch & Bound)...")
        optimization_rf_ilp.run_optimization(
            args.data,
            f"{args.out_dir}/models/random_forest.joblib",
            args.out_dir,
            budget_ratio=args.budget_ratio,
        )
    else:
        print("\n[5/5] Melewati optimasi (--skip_optimization)")

    print("\nSelesai. Lihat folder outputs/ untuk model, grafik, dan hasil.")


if __name__ == "__main__":
    main()
