"""
export_predictions.py
------------------------
Menjalankan seluruh model terlatih (RF, XGBoost, SVR, GCN, GraphSAGE) pada
TEST SET dan menyimpan hasil prediksi (actual vs predicted) ke SQLite DB
`outputs/results/predictions.db`, dipakai oleh halaman "Analisa" pada
aplikasi Flask (DataTable dengan filter divisi/blok/model).
"""
import argparse
import sqlite3

import joblib
import numpy as np
import pandas as pd
import torch

from data_preprocessing import load_and_prepare, get_feature_matrix, NUMERIC_FEATURES
from graph_builder import build_graph
from models_gnn import GCNRegressor, GraphSAGERegressor


def export_baseline_predictions(df, out_dir, model_name, model_path):
    model = joblib.load(model_path)
    test_df = df[df["split"] == "test"].copy()
    X_test, y_test, _ = get_feature_matrix(test_df)
    preds = model.predict(X_test)

    result = pd.DataFrame({
        "model": model_name,
        "blok": test_df["blok"].values,
        "divisi": test_df["divisi"].values,
        "tahun_tanam": test_df["tahun_tanam"].values,
        "bulan": test_df["bulan"].values,
        "actual_tbs_ton": y_test,
        "predicted_tbs_ton": preds,
    })
    return result


def export_gnn_predictions(df, out_dir, model_name, ModelCls, model_path):
    data = build_graph(df)
    in_channels = data.x.shape[1]
    model = ModelCls(in_channels=in_channels, hidden_channels=64, dropout=0.2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        preds = (out.numpy() * data.y_std + data.y_mean)

    df_reset = df.reset_index(drop=True)
    test_mask = df_reset["split"] == "test"
    result = pd.DataFrame({
        "model": model_name,
        "blok": df_reset.loc[test_mask, "blok"].values,
        "divisi": df_reset.loc[test_mask, "divisi"].values,
        "tahun_tanam": df_reset.loc[test_mask, "tahun_tanam"].values,
        "bulan": df_reset.loc[test_mask, "bulan"].values,
        "actual_tbs_ton": df_reset.loc[test_mask, "tbs_ton"].values,
        "predicted_tbs_ton": preds[test_mask.values],
    })
    return result


def run(data_csv, out_dir, db_path):
    df = load_and_prepare(data_csv)

    frames = []

    baseline_specs = [
        ("RandomForest", f"{out_dir}/models/random_forest.joblib"),
        ("XGBoost", f"{out_dir}/models/xgboost.joblib"),
        ("SVR", f"{out_dir}/models/svr.joblib"),
    ]
    for name, path in baseline_specs:
        try:
            frames.append(export_baseline_predictions(df, out_dir, name, path))
            print(f"OK: {name}")
        except FileNotFoundError:
            print(f"Lewati {name}: model belum tersedia di {path}")

    gnn_specs = [
        ("GCN", GCNRegressor, f"{out_dir}/models/gcn.pt"),
        ("GraphSAGE", GraphSAGERegressor, f"{out_dir}/models/graphsage.pt"),
    ]
    for name, cls, path in gnn_specs:
        try:
            frames.append(export_gnn_predictions(df, out_dir, name, cls, path))
            print(f"OK: {name}")
        except FileNotFoundError:
            print(f"Lewati {name}: model belum tersedia di {path}")

    if not frames:
        raise RuntimeError("Tidak ada model yang tersedia untuk export prediksi.")

    combined = pd.concat(frames, ignore_index=True)
    combined["abs_error"] = (combined["actual_tbs_ton"] - combined["predicted_tbs_ton"]).abs()
    combined["error_pct"] = (combined["abs_error"] / combined["actual_tbs_ton"].replace(0, np.nan)) * 100

    conn = sqlite3.connect(db_path)
    combined.to_sql("predictions", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_model ON predictions(model)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_divisi ON predictions(divisi)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_blok ON predictions(blok)")
    conn.commit()
    conn.close()

    print(f"Selesai. {len(combined):,} baris prediksi disimpan ke {db_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--db", default="outputs/results/predictions.db")
    args = ap.parse_args()

    run(args.data, args.out_dir, args.db)
