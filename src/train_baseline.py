"""
train_baseline.py
-------------------
Melatih Random Forest, SVR, dan XGBoost sebagai baseline non-graph,
lalu mengevaluasi pada test set (time-based split).
"""
import argparse
import json
import time
import joblib
import numpy as np

from data_preprocessing import load_and_prepare, get_feature_matrix
from models_baseline import build_random_forest, build_xgboost, make_svr_pipeline
from utils import regression_metrics, set_seed


def run(data_csv, sample_frac, svr_max_train, out_dir):
    set_seed(42)
    df = load_and_prepare(data_csv, sample_frac=sample_frac)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    X_train, y_train, feat_cols = get_feature_matrix(train_df)
    X_val, y_val, _ = get_feature_matrix(val_df)
    X_test, y_test, _ = get_feature_matrix(test_df)

    print(f"Train={len(X_train):,}  Val={len(X_val):,}  Test={len(X_test):,}  Fitur={len(feat_cols)}")

    results = {}

    # ---------------- Random Forest ----------------
    t0 = time.time()
    rf = build_random_forest()
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    results["RandomForest"] = regression_metrics(y_test, pred)
    results["RandomForest"]["train_time_sec"] = round(time.time() - t0, 2)
    joblib.dump(rf, f"{out_dir}/models/random_forest.joblib")
    print("RandomForest:", results["RandomForest"])

    # ---------------- XGBoost ----------------
    t0 = time.time()
    xgb = build_xgboost()
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    pred = xgb.predict(X_test)
    results["XGBoost"] = regression_metrics(y_test, pred)
    results["XGBoost"]["train_time_sec"] = round(time.time() - t0, 2)
    joblib.dump(xgb, f"{out_dir}/models/xgboost.joblib")
    print("XGBoost:", results["XGBoost"])

    # ---------------- SVR ----------------
    # SVR (kernel RBF) kompleksitasnya kuadratik-kubik terhadap n_sample,
    # sehingga di-subsample agar tetap tractable pada dataset besar.
    t0 = time.time()
    if len(X_train) > svr_max_train:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_train), size=svr_max_train, replace=False)
        X_train_svr, y_train_svr = X_train[idx], y_train[idx]
    else:
        X_train_svr, y_train_svr = X_train, y_train

    svr = make_svr_pipeline()
    svr.fit(X_train_svr, y_train_svr)
    pred = svr.predict(X_test)
    results["SVR"] = regression_metrics(y_test, pred)
    results["SVR"]["train_time_sec"] = round(time.time() - t0, 2)
    results["SVR"]["n_train_used"] = len(X_train_svr)
    joblib.dump(svr, f"{out_dir}/models/svr.joblib")
    print("SVR:", results["SVR"])

    with open(f"{out_dir}/results/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--sample_frac", type=float, default=1.0)
    ap.add_argument("--svr_max_train", type=int, default=15000)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    run(args.data, args.sample_frac, args.svr_max_train, args.out_dir)
