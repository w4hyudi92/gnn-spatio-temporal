"""
training_stream.py
---------------------
Fungsi generator untuk simulasi training yang di-stream secara live ke
frontend (Server-Sent Events) pada halaman "Simulasi Training" aplikasi
Flask. Berbeda dari main.py (pipeline eksperimen penuh untuk hasil final
di jurnal), modul ini dipakai untuk DEMO interaktif di browser -> memakai
sample_frac & epoch yang lebih kecil agar tetap responsif secara real-time.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from data_preprocessing import load_and_prepare, get_feature_matrix
from graph_builder import build_graph
from models_gnn import GCNRegressor, GraphSAGERegressor
from models_baseline import build_random_forest, build_xgboost, make_svr_pipeline
from utils import regression_metrics, set_seed

GNN_MODELS = {"GCN": GCNRegressor, "GraphSAGE": GraphSAGERegressor}
BASELINE_MODELS = {"RandomForest", "XGBoost", "SVR"}


def stream_training(model_name, sample_frac=0.08, epochs=25, data_csv="data/dataset_raw.csv"):
    """Generator yang menghasilkan dict event per langkah training.
    Event types: 'log', 'epoch', 'done', 'error'."""
    try:
        set_seed(42)
        t_start = time.time()

        yield {"type": "log", "message": f"Memuat & memproses dataset (sample_frac={sample_frac})..."}
        df = load_and_prepare(data_csv, sample_frac=sample_frac)
        n_train = (df["split"] == "train").sum()
        n_val = (df["split"] == "val").sum()
        n_test = (df["split"] == "test").sum()
        yield {"type": "log", "message": f"Data siap: train={n_train:,}, val={n_val:,}, test={n_test:,}"}

        if model_name in GNN_MODELS:
            yield from _stream_gnn(model_name, df, epochs)
        elif model_name in BASELINE_MODELS:
            yield from _stream_baseline(model_name, df)
        else:
            yield {"type": "error", "message": f"Model tidak dikenal: {model_name}"}
            return

        elapsed = round(time.time() - t_start, 2)
        yield {"type": "log", "message": f"Total waktu simulasi: {elapsed} detik"}
        yield {"type": "done"}

    except Exception as e:  # noqa: BLE001
        yield {"type": "error", "message": str(e)}


def _stream_gnn(model_name, df, epochs):
    yield {"type": "log", "message": "Membangun graph spatio-temporal (PyTorch Geometric)..."}
    data = build_graph(df)
    yield {"type": "log", "message": f"Graph: {data.num_nodes:,} node, {data.edge_index.shape[1]:,} edge"}

    ModelCls = GNN_MODELS[model_name]
    model = ModelCls(in_channels=data.x.shape[1], hidden_channels=64, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_rmse = float("inf")
    best_epoch = 0
    patience, no_improve = 8, 0

    yield {"type": "log", "message": f"Mulai training {model_name} ({epochs} epoch)..."}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.mse_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            val_loss_norm = F.mse_loss(out[data.val_mask], data.y[data.val_mask]).item()
            val_pred = out[data.val_mask].numpy() * data.y_std + data.y_mean
            val_true = data.y_raw[data.val_mask].numpy()
        val_metrics = regression_metrics(val_true, val_pred)

        improved = val_metrics["RMSE"] < best_val_rmse - 1e-4
        if improved:
            best_val_rmse = val_metrics["RMSE"]
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        yield {
            "type": "epoch",
            "epoch": epoch,
            "train_loss": round(loss.item(), 4),
            "val_loss": round(val_loss_norm, 4),
            "val_rmse": round(val_metrics["RMSE"], 4),
            "val_r2": round(val_metrics["R2"], 4),
            "is_best": improved,
        }
        time.sleep(0.05)  # jeda kecil agar terlihat 'live' di UI

        if no_improve >= patience:
            yield {"type": "log", "message": f"Early stopping pada epoch {epoch} (terbaik epoch {best_epoch})"}
            break

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        test_pred = out[data.test_mask].numpy() * data.y_std + data.y_mean
        test_true = data.y_raw[data.test_mask].numpy()
    test_metrics = regression_metrics(test_true, test_pred)
    yield {"type": "log", "message": f"TEST metrics: {test_metrics}"}
    yield {"type": "final_metrics", "metrics": test_metrics}


def _stream_baseline(model_name, df):
    X_train, y_train, feat_cols = get_feature_matrix(df[df["split"] == "train"])
    X_val, y_val, _ = get_feature_matrix(df[df["split"] == "val"])
    X_test, y_test, _ = get_feature_matrix(df[df["split"] == "test"])

    yield {"type": "log", "message": f"Melatih {model_name} pada {len(X_train):,} baris..."}
    t0 = time.time()

    if model_name == "RandomForest":
        model = build_random_forest()
        model.fit(X_train, y_train)
    elif model_name == "XGBoost":
        model = build_xgboost()
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif model_name == "SVR":
        max_train = 8000
        if len(X_train) > max_train:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_train), size=max_train, replace=False)
            X_train, y_train = X_train[idx], y_train[idx]
            yield {"type": "log", "message": f"SVR di-subsample menjadi {max_train:,} baris"}
        model = make_svr_pipeline()
        model.fit(X_train, y_train)

    train_time = round(time.time() - t0, 2)
    preds = model.predict(X_test)
    test_metrics = regression_metrics(y_test, preds)
    test_metrics["train_time_sec"] = train_time

    yield {"type": "log", "message": f"Training selesai dalam {train_time} detik"}
    yield {"type": "epoch", "epoch": 1, "train_loss": None, "val_loss": None,
           "val_rmse": test_metrics["RMSE"], "val_r2": test_metrics["R2"], "is_best": True}
    yield {"type": "final_metrics", "metrics": test_metrics}
