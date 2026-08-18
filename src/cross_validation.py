"""
cross_validation.py
----------------------
K-Fold Cross-Validation KRONOLOGIS (bukan random) untuk seluruh model:
GCN, GraphSAGE, Random Forest, SVR, XGBoost.

Setiap fold menggunakan satu BLOK PERIODE TAHUN (berdasarkan `tahun_tanam`)
sebagai test set, sedangkan sisa data (fold lain) dipakai sebagai
train/val (time-based split per blok di dalamnya) -> meniru skema
"Table IV: GraphSAGE Per-Fold Cross-Validation Results" pada naskah
jurnal (Fold, RMSE, MAE, MAPE, R², Test Period + baris Mean & Std).

Jalankan:
    python src/cross_validation.py --models GraphSAGE GCN RandomForest XGBoost SVR
    python src/cross_validation.py --models GraphSAGE --sample_frac 0.1 --epochs 20   # uji cepat
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data_preprocessing import (
    load_and_prepare_raw, engineer_features, assign_year_folds,
    apply_cv_fold_split, assign_walkforward_folds, apply_walkforward_split,
    get_feature_matrix,
)
from graph_builder import build_graph
from models_gnn import GCNRegressor, GraphSAGERegressor
from models_baseline import build_random_forest, build_xgboost, make_svr_pipeline
from utils import regression_metrics, set_seed

GNN_MODELS = {"GCN": GCNRegressor, "GraphSAGE": GraphSAGERegressor}
BASELINE_MODELS = {"RandomForest", "SVR", "XGBoost"}


def _train_gnn_fold(model_name, df_fold, epochs, svr_max_train=None, edge_mode="full"):
    data = build_graph(df_fold, edge_mode=edge_mode)
    ModelCls = GNN_MODELS[model_name]
    model = ModelCls(in_channels=data.x.shape[1], hidden_channels=64, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    loss_history = []
    best_val_rmse, best_state, no_improve, patience = float("inf"), None, 0, 8
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        train_loss = F.mse_loss(out[data.train_mask], data.y[data.train_mask])
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            val_loss = F.mse_loss(out[data.val_mask], data.y[data.val_mask]).item()
            val_pred = out[data.val_mask].numpy() * data.y_std + data.y_mean
            val_true = data.y_raw[data.val_mask].numpy()
        val_rmse = regression_metrics(val_true, val_pred)["RMSE"]
        loss_history.append({"epoch": epoch, "train_loss": round(train_loss.item(), 5),
                              "val_loss": round(val_loss, 5)})

        if val_rmse < best_val_rmse - 1e-4:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        test_pred = out[data.test_mask].numpy() * data.y_std + data.y_mean
        test_true = data.y_raw[data.test_mask].numpy()

    predictions = {"actual": [round(float(v), 3) for v in test_true],
                   "predicted": [round(float(v), 3) for v in test_pred]}
    return regression_metrics(test_true, test_pred), loss_history, predictions


def _train_baseline_fold(model_name, df_fold, svr_max_train=8000):
    X_train, y_train, _ = get_feature_matrix(df_fold[df_fold["split"] == "train"])
    X_val, y_val, _ = get_feature_matrix(df_fold[df_fold["split"] == "val"])
    X_test, y_test, _ = get_feature_matrix(df_fold[df_fold["split"] == "test"])

    if model_name == "RandomForest":
        model = build_random_forest()
        model.fit(X_train, y_train)
    elif model_name == "XGBoost":
        model = build_xgboost()
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif model_name == "SVR":
        if len(X_train) > svr_max_train:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_train), size=svr_max_train, replace=False)
            X_train, y_train = X_train[idx], y_train[idx]
        model = make_svr_pipeline()
        model.fit(X_train, y_train)
    else:
        raise ValueError(model_name)

    preds = model.predict(X_test)
    return regression_metrics(y_test, preds)


def run_cross_validation(data_csv, models, n_folds=5, sample_frac=1.0, epochs=500,
                          svr_max_train=15000, out_dir="outputs",
                          min_year=None, max_year=None, scheme="walkforward"):
    """scheme:
      - 'walkforward' (default, DISARANKAN): tiap fold dilatih HANYA dari
        data sebelum periode test-nya (expanding window) -- sesuai konteks
        forecasting sebenarnya & konsisten dengan test period yang berjalan
        maju kronologis seperti pada naskah jurnal.
      - 'blocked': tiap fold dilatih dari SEMUA fold lain (termasuk yang
        datang setelah periode test) -- K-fold CV klasik, tapi kurang
        realistis untuk time-series forecasting.
    """
    set_seed(42)
    df_raw = load_and_prepare_raw(data_csv, sample_frac=sample_frac)
    df = engineer_features(df_raw)

    if scheme == "walkforward":
        fold_info = assign_walkforward_folds(df, n_folds=n_folds, min_year=min_year, max_year=max_year)
    else:
        df, fold_info = assign_year_folds(df, n_folds=n_folds, min_year=min_year, max_year=max_year)

    print(f"Skema CV: {scheme}")
    print("Definisi fold (periode tahun_tanam):")
    for f, info in fold_info.items():
        n_test = df["tahun_tanam"].isin(info["years"]).sum()
        print(f"  Fold {f+1}: {info['label']} ({n_test:,} baris test)")

    all_rows = []
    gnn_details = {}  # {model_name: {fold: {"loss_history": [...], "predictions": {...}, "test_period": str}}}
    for model_name in models:
        print(f"\n=== Cross-Validation: {model_name} ===")
        if model_name in GNN_MODELS:
            gnn_details[model_name] = {}
        for f in sorted(fold_info.keys()):
            t0 = time.time()
            if scheme == "walkforward":
                df_fold = apply_walkforward_split(df, fold_info, test_fold=f)
            else:
                df_fold = apply_cv_fold_split(df, fold_info, test_fold=f)

            n_test = (df_fold["split"] == "test").sum()
            n_train = (df_fold["split"] == "train").sum()
            if n_train == 0:
                print(f"  Fold {f+1} ({fold_info[f]['label']}): DILEWATI -- tidak ada data training "
                      f"sebelum periode ini.")
                continue

            if model_name in GNN_MODELS:
                metrics, loss_history, predictions = _train_gnn_fold(model_name, df_fold, epochs)
                gnn_details[model_name][f + 1] = {
                    "loss_history": loss_history,
                    "predictions": predictions,
                    "test_period": fold_info[f]["label"],
                }
            else:
                metrics = _train_baseline_fold(model_name, df_fold, svr_max_train)

            elapsed = round(time.time() - t0, 2)
            row = {
                "model": model_name,
                "fold": f + 1,
                "test_period": fold_info[f]["label"],
                "n_train": int(n_train),
                "n_test": int(n_test),
                "RMSE": round(metrics["RMSE"], 3),
                "MAE": round(metrics["MAE"], 3),
                "MAPE(%)": round(metrics["MAPE(%)"], 2),
                "R2": round(metrics["R2"], 3),
                "time_sec": elapsed,
            }
            all_rows.append(row)
            print(f"  Fold {f+1} ({fold_info[f]['label']}, n_train={n_train:,}, n_test={n_test:,}): "
                  f"RMSE={row['RMSE']} MAE={row['MAE']} MAPE={row['MAPE(%)']} R2={row['R2']} ({elapsed}s)")

    cv_df = pd.DataFrame(all_rows)
    cv_df.to_csv(f"{out_dir}/results/cv_results.csv", index=False)

    if gnn_details:
        with open(f"{out_dir}/results/cv_gnn_details.json", "w") as fh:
            json.dump(gnn_details, fh)

    # ringkasan Mean +/- Std per model
    summary_rows = []
    for model_name in models:
        sub = cv_df[cv_df["model"] == model_name]
        summary_rows.append({
            "model": model_name,
            "RMSE_mean": round(sub["RMSE"].mean(), 3), "RMSE_std": round(sub["RMSE"].std(), 3),
            "MAE_mean": round(sub["MAE"].mean(), 3), "MAE_std": round(sub["MAE"].std(), 3),
            "MAPE_mean": round(sub["MAPE(%)"].mean(), 2), "MAPE_std": round(sub["MAPE(%)"].std(), 2),
            "R2_mean": round(sub["R2"].mean(), 3), "R2_std": round(sub["R2"].std(), 3),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(f"{out_dir}/results/cv_summary.csv", index=False)

    print("\n=== Ringkasan Cross-Validation (Mean ± Std) ===")
    print(summary_df.to_string(index=False))

    return cv_df, summary_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--models", nargs="+",
                     default=["GraphSAGE", "GCN", "RandomForest", "XGBoost", "SVR"])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--scheme", choices=["walkforward", "blocked"], default="walkforward",
                     help="walkforward = train hanya dari data sebelum periode test (disarankan); "
                          "blocked = train dari semua fold lain (K-fold klasik)")
    ap.add_argument("--min_year", type=int, default=None,
                     help="Batas bawah tahun_tanam yang dipakai untuk CV (mis. 2019)")
    ap.add_argument("--max_year", type=int, default=None,
                     help="Batas atas tahun_tanam yang dipakai untuk CV")
    ap.add_argument("--sample_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--svr_max_train", type=int, default=15000)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    run_cross_validation(args.data, args.models, args.n_folds, args.sample_frac,
                          args.epochs, args.svr_max_train, args.out_dir,
                          min_year=args.min_year, max_year=args.max_year, scheme=args.scheme)
