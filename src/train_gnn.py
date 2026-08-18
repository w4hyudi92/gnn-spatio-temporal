"""
train_gnn.py
-------------
Melatih GCN dan GraphSAGE pada graph spatio-temporal secara FULL-BATCH
(transductive, seperti pada paper asli GCN/GraphSAGE). Graph hasil
graph_builder.py berukuran moderat (puluhan-ratusan ribu node/edge)
sehingga full-batch training pada CPU tetap tractable dan tidak
memerlukan dependensi tambahan (pyg-lib / torch-sparse) yang dibutuhkan
untuk neighbor sampling mini-batch.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from data_preprocessing import load_and_prepare
from graph_builder import build_graph
from models_gnn import GCNRegressor, GraphSAGERegressor
from utils import regression_metrics, set_seed


def train_one_model(model, data, device, epochs=30, lr=0.01, patience=8):
    model = model.to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    # riwayat loss (skala MSE ternormalisasi -> agar train & val loss
    # berada pada skala yang sama dan bisa dibandingkan langsung di grafik)
    history = {"epoch": [], "train_loss": [], "val_loss": []}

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
            # val loss pada skala ternormalisasi (sama seperti train loss)
            val_loss_norm = F.mse_loss(out[data.val_mask], data.y[data.val_mask]).item()
            # metrik pada skala asli (ton) -> dipakai untuk early stopping & pelaporan
            val_pred = out[data.val_mask].cpu().numpy() * data.y_std + data.y_mean
            val_true = data.y_raw[data.val_mask].cpu().numpy()
        val_metrics = regression_metrics(val_true, val_pred)

        history["epoch"].append(epoch)
        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss_norm)

        print(f"  Epoch {epoch:02d} | train_loss={loss.item():.4f} "
              f"| val_loss={val_loss_norm:.4f} "
              f"| val_RMSE={val_metrics['RMSE']:.4f} | val_R2={val_metrics['R2']:.4f}")

        if val_metrics["RMSE"] < best_val_rmse - 1e-4:
            best_val_rmse = val_metrics["RMSE"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping pada epoch {epoch} (val_RMSE terbaik={best_val_rmse:.4f} "
                      f"pada epoch {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, data, history, best_epoch


def plot_loss_curve(history, model_name, best_epoch, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(history["epoch"], history["train_loss"], color="#C8860D",
            marker="o", markersize=3, linewidth=2, label="Train Loss")
    ax.plot(history["epoch"], history["val_loss"], color="#D32F2F",
            marker="o", markersize=3, linewidth=1.5, linestyle="--",
            markerfacecolor="white", label="Val Loss")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle=":", linewidth=1)
        ax.text(best_epoch, max(history["train_loss"]) * 0.95,
                f" epoch terbaik={best_epoch}", fontsize=8, color="gray")

    ax.set_title(f"Train Loss vs Val Loss — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("MSE Loss (skala ternormalisasi)", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_path = f"{out_dir}/figures/{model_name.lower()}_loss_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Grafik loss disimpan: {out_path}")


@torch.no_grad()
def evaluate(model, data, mask, device):
    model.eval()
    out = model(data.x, data.edge_index)
    preds = out[mask].cpu().numpy() * data.y_std + data.y_mean
    trues = data.y_raw[mask].cpu().numpy()
    return regression_metrics(trues, preds)


def run(data_csv, sample_frac, epochs, out_dir):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = load_and_prepare(data_csv, sample_frac=sample_frac)
    data = build_graph(df)
    print(data)

    in_channels = data.x.shape[1]
    results = {}

    for name, ModelCls in [("GCN", GCNRegressor), ("GraphSAGE", GraphSAGERegressor)]:
        print(f"\n=== Training {name} ===")
        t0 = time.time()
        model = ModelCls(in_channels=in_channels, hidden_channels=64, dropout=0.2)
        model, data, history, best_epoch = train_one_model(model, data, device, epochs=epochs)
        test_metrics = evaluate(model, data, data.test_mask, device)
        test_metrics["train_time_sec"] = round(time.time() - t0, 2)
        results[name] = test_metrics
        print(f"{name} TEST metrics:", test_metrics)
        torch.save(model.state_dict(), f"{out_dir}/models/{name.lower()}.pt")

        plot_loss_curve(history, name, best_epoch, out_dir)
        with open(f"{out_dir}/results/{name.lower()}_loss_history.json", "w") as f:
            json.dump(history, f, indent=2)

    with open(f"{out_dir}/results/gnn_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--sample_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    run(args.data, args.sample_frac, args.epochs, args.out_dir)
