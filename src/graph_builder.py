"""
graph_builder.py
------------------
Membangun graph spatio-temporal untuk GCN / GraphSAGE.

Node   : setiap baris observasi (blok x siklus tahun_tanam x bulan)
Fitur  : NUMERIC_FEATURES + divisi one-hot (lihat data_preprocessing.py)
Target : tbs_ton

Edge (2 jenis, digabung jadi satu graph tak berarah):
  1. TEMPORAL  : menghubungkan rel_time_index t -> t+1 dalam blok yang sama
                 (menangkap dinamika waktu pada blok tsb).
  2. SPATIAL   : menghubungkan node-node yang berada pada divisi yang sama
                 DAN rel_time_index yang sama (proxy "blok tetangga yang
                 sedang berada pada titik siklus operasional yang sama").
                 Dibentuk sebagai ring (setiap node terhubung ke node
                 berikutnya dalam grup) agar jumlah edge tetap linear
                 terhadap jumlah node (skalabel untuk ~118rb baris).
"""
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from data_preprocessing import NUMERIC_FEATURES, TARGET


def build_temporal_edges(df: pd.DataFrame) -> np.ndarray:
    edges = []
    for _, g in df.groupby("blok"):
        idx = g.sort_values("rel_time_index").index.to_numpy()
        if len(idx) > 1:
            src = idx[:-1]
            dst = idx[1:]
            edges.append(np.stack([src, dst], axis=0))
    if not edges:
        return np.empty((2, 0), dtype=np.int64)
    return np.concatenate(edges, axis=1)


def build_spatial_edges(df: pd.DataFrame) -> np.ndarray:
    edges = []
    for _, g in df.groupby(["divisi", "rel_time_index"]):
        idx = g.index.to_numpy()
        if len(idx) > 1:
            src = idx
            dst = np.roll(idx, -1)  # ring: node i -> node i+1 (circular)
            edges.append(np.stack([src, dst], axis=0))
    if not edges:
        return np.empty((2, 0), dtype=np.int64)
    return np.concatenate(edges, axis=1)


def build_graph(df: pd.DataFrame, edge_mode: str = "full") -> Data:
    """df harus sudah melalui engineer_features() + time_based_split()
    dan memiliki index default RangeIndex (0..N-1) -> dipakai sbg node id.

    edge_mode: mengontrol jenis edge yang dipakai -- dipakai untuk ABLATION
    STUDY (src/ablation_study.py) guna mengukur kontribusi komponen
    spasial vs temporal pada graph:
      - "full"          : temporal + spatial (default, model utama)
      - "spatial_only"  : hanya edge spasial (w/o Temporal)
      - "temporal_only" : hanya edge temporal (w/o Spatial)
      - "none"          : tanpa edge sama sekali (w/o Both) -- diisi
                           self-loop saja agar GCNConv/SAGEConv tidak
                           menghasilkan NaN pada agregasi tetangga kosong;
                           secara efektif model hanya memakai fitur node
                           itu sendiri, tanpa message passing sungguhan.
    """
    df = df.reset_index(drop=True)

    divisi_cols = df.attrs.get("divisi_columns")
    if divisi_cols is None:
        divisi_cols = [c for c in df.columns if c.startswith("div_")]

    feat_cols = list(NUMERIC_FEATURES) + list(divisi_cols)
    X = df[feat_cols].astype(float).values
    y = df[TARGET].astype(float).values

    # Standardisasi fitur numerik (mean/std dihitung HANYA dari train split
    # supaya tidak ada kebocoran informasi) -> penting untuk stabilitas
    # training GCN/GraphSAGE karena skala fitur mentah sangat berbeda
    # (mis. jumlah_pohon ~ribuan vs bulan_sin ~[-1,1]).
    train_mask_np = (df["split"] == "train").values
    n_numeric = len(NUMERIC_FEATURES)
    mu = X[train_mask_np, :n_numeric].mean(axis=0)
    sigma = X[train_mask_np, :n_numeric].std(axis=0)
    sigma[sigma == 0] = 1.0
    X[:, :n_numeric] = (X[:, :n_numeric] - mu) / sigma

    if edge_mode == "full":
        temporal_edges = build_temporal_edges(df)
        spatial_edges = build_spatial_edges(df)
        edge_index = np.concatenate([temporal_edges, spatial_edges], axis=1)
    elif edge_mode == "temporal_only":
        edge_index = build_temporal_edges(df)
    elif edge_mode == "spatial_only":
        edge_index = build_spatial_edges(df)
    elif edge_mode == "none":
        edge_index = np.empty((2, 0), dtype=np.int64)
    else:
        raise ValueError(f"edge_mode tidak dikenal: {edge_mode}")

    if edge_index.shape[1] == 0:
        # graph tanpa edge -> tambahkan self-loop agar tidak NaN saat
        # agregasi tetangga kosong (lihat docstring "none" di atas)
        n = len(df)
        self_loops = np.stack([np.arange(n), np.arange(n)])
        edge_index = self_loops
    else:
        # jadikan tak berarah (tambah arah sebaliknya)
        edge_index = np.concatenate([edge_index, edge_index[::-1, :]], axis=1)
        edge_index = np.unique(edge_index, axis=1)

    # Standardisasi target (mean/std dari train split saja) -> loss MSE
    # jadi lebih stabil untuk dioptimasi; prediksi di-inverse-transform
    # kembali ke skala ton saat evaluasi (train_gnn.py).
    y_mu = float(y[train_mask_np].mean())
    y_sigma = float(y[train_mask_np].std())
    if y_sigma == 0:
        y_sigma = 1.0
    y_norm = (y - y_mu) / y_sigma

    data = Data(
        x=torch.tensor(X, dtype=torch.float),
        y=torch.tensor(y_norm, dtype=torch.float),
        y_raw=torch.tensor(y, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
    )
    data.y_mean = y_mu
    data.y_std = y_sigma
    # mean/std fitur numerik (train split) -- dibutuhkan untuk menstandardisasi
    # nilai fitur baru secara konsisten saat inference (mis. kandidat tenaga
    # kerja pada optimization_gnn_ilp.py)
    data.feat_mu = torch.tensor(mu, dtype=torch.float)
    data.feat_sigma = torch.tensor(sigma, dtype=torch.float)

    for split_name in ["train", "val", "test"]:
        mask = torch.tensor((df["split"] == split_name).values, dtype=torch.bool)
        data[f"{split_name}_mask"] = mask

    data.feature_names = feat_cols
    return data


if __name__ == "__main__":
    from data_preprocessing import load_and_prepare

    df = load_and_prepare("data/dataset_raw.csv", sample_frac=0.05)
    data = build_graph(df)
    print(data)
    print("Train/Val/Test nodes:", data.train_mask.sum().item(),
          data.val_mask.sum().item(), data.test_mask.sum().item())
