"""
optimization_gnn_ilp.py
-------------------------
Model hibrida GraphSAGE-ILP B&B untuk OPTIMASI ALOKASI TENAGA KERJA.

Sama seperti optimization_rf_ilp.py, tapi surrogate "kurva respons hasil
terhadap tenaga kerja" per blok dibangun memakai model GraphSAGE terlatih
(bukan Random Forest) -- konsisten dengan model utama pada paper.

Alur:
  1. Bangun graph spatio-temporal penuh (graph_builder.build_graph) persis
     seperti saat training GraphSAGE (train_gnn.py), lalu muat bobot model
     terlatih (outputs/models/graphsage.pt).
  2. Untuk setiap blok, ambil node snapshot TERBARU (rel_time_index maksimum).
     Untuk setiap kandidat level tenaga kerja, nilai fitur
     `tenaga_kerja_orang` pada node tsb DIUBAH (fitur lain & seluruh graph
     tetap), lalu dijalankan forward pass PENUH pada graph -> prediksi
     node tsb menjadi satu titik kurva respons blok tsb. Fitur diubah
     satu-per-satu (bukan disimulasikan bersamaan) sehingga message
     passing tetap konsisten dengan graph asli.
  3. Kurva respons ini menjadi koefisien pada model Integer Linear
     Programming (ILP): pilih SATU level tenaga kerja per blok dari
     himpunan kandidat, agar total prediksi hasil (tbs_ton) MAKSIMUM,
     dengan kendala total tenaga kerja <= anggaran tenaga kerja yang
     tersedia serta batas min/maks tenaga kerja per blok.
  4. ILP diselesaikan dengan PuLP + solver CBC (Branch & Bound).

Keluaran: sama seperti optimization_rf_ilp.py (perbandingan alokasi
EKSISTING vs alokasi HASIL OPTIMASI).
"""
import argparse
import json

import pandas as pd
import pulp
import torch

from data_preprocessing import NUMERIC_FEATURES, load_and_prepare
from graph_builder import build_graph
from models_gnn import GraphSAGERegressor

LABOR_FEAT_IDX = NUMERIC_FEATURES.index("tenaga_kerja_orang")


def latest_snapshot_per_block(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby("blok")["rel_time_index"].idxmax()
    return df.loc[idx].reset_index(drop=True)


@torch.no_grad()
def build_response_curve(model, data, node_idx, labor_candidates):
    """Prediksi tbs_ton (skala asli) untuk setiap kandidat level tenaga kerja
    pada satu node, fitur lain & seluruh graph ditahan konstan. Fitur
    `tenaga_kerja_orang` node tsb diubah SATU KANDIDAT PADA SATU WAKTU
    (di-restore setelah tiap forward pass) sehingga message passing tetap
    memakai graph asli untuk node-node lain."""
    mu = data.feat_mu[LABOR_FEAT_IDX].item()
    sigma = data.feat_sigma[LABOR_FEAT_IDX].item()
    original_value = data.x[node_idx, LABOR_FEAT_IDX].item()

    curve = {}
    for labor in labor_candidates:
        data.x[node_idx, LABOR_FEAT_IDX] = (labor - mu) / sigma
        out = model(data.x, data.edge_index)
        pred_norm = out[node_idx].item()
        curve[labor] = pred_norm * data.y_std + data.y_mean

    data.x[node_idx, LABOR_FEAT_IDX] = original_value
    return curve


def run_optimization(data_csv, gnn_model_path, out_dir,
                      budget_ratio=0.90, labor_delta=6, min_labor=3):
    df = load_and_prepare(data_csv)
    data = build_graph(df)

    model = GraphSAGERegressor(in_channels=data.x.shape[1], hidden_channels=64, dropout=0.2)
    model.load_state_dict(torch.load(gnn_model_path, map_location="cpu"))
    model.eval()

    latest = latest_snapshot_per_block(df)
    print(f"Jumlah blok pada snapshot terbaru: {len(latest)}")

    current_total_labor = int(latest["tenaga_kerja_orang"].sum())
    labor_budget = int(round(current_total_labor * budget_ratio))
    print(f"Total tenaga kerja eksisting: {current_total_labor}")
    print(f"Anggaran tenaga kerja hasil optimasi (rasio={budget_ratio}): {labor_budget}")

    # ---- Bangun kurva respons per blok (surrogate GraphSAGE) ----
    block_curves = {}
    block_current_labor = {}
    for node_idx, row in latest.iterrows():
        blok = row["blok"]
        current = int(row["tenaga_kerja_orang"])
        block_current_labor[blok] = current
        lo = max(min_labor, current - labor_delta)
        hi = current + labor_delta
        candidates = list(range(lo, hi + 1))
        block_curves[blok] = build_response_curve(model, data, node_idx, candidates)

    # ---- Prediksi baseline (alokasi eksisting, tanpa optimasi) ----
    baseline_yield = 0.0
    for blok, curve in block_curves.items():
        cur = block_current_labor[blok]
        baseline_yield += curve.get(cur, list(curve.values())[0])

    # ---- Formulasi ILP ----
    prob = pulp.LpProblem("Labor_Allocation_Optimization_GraphSAGE", pulp.LpMaximize)

    x = {}
    for blok, curve in block_curves.items():
        for labor in curve.keys():
            x[(blok, labor)] = pulp.LpVariable(f"x_{blok}_{labor}", cat="Binary")

    # objective: maksimalkan total prediksi tbs_ton
    prob += pulp.lpSum(
        curve[labor] * x[(blok, labor)]
        for blok, curve in block_curves.items() for labor in curve.keys()
    )

    # setiap blok memilih tepat satu level tenaga kerja
    for blok, curve in block_curves.items():
        prob += pulp.lpSum(x[(blok, labor)] for labor in curve.keys()) == 1

    # kendala total anggaran tenaga kerja
    prob += pulp.lpSum(
        labor * x[(blok, labor)]
        for blok, curve in block_curves.items() for labor in curve.keys()
    ) <= labor_budget

    # solver CBC (branch & bound) - default PuLP
    solver = pulp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)

    status = pulp.LpStatus[prob.status]
    print("Status solver (Branch & Bound):", status)

    # ---- Ekstrak solusi ----
    allocation = {}
    optimized_yield = 0.0
    optimized_labor = 0
    for blok, curve in block_curves.items():
        for labor in curve.keys():
            if pulp.value(x[(blok, labor)]) == 1:
                allocation[blok] = labor
                optimized_yield += curve[labor]
                optimized_labor += labor
                break

    summary = {
        "surrogate_model": "GraphSAGE",
        "status": status,
        "current_total_labor": current_total_labor,
        "labor_budget_used": labor_budget,
        "optimized_total_labor": optimized_labor,
        "baseline_predicted_total_tbs_ton": round(baseline_yield, 2),
        "optimized_predicted_total_tbs_ton": round(optimized_yield, 2),
        "yield_change_pct": round(
            (optimized_yield - baseline_yield) / baseline_yield * 100, 2
        ) if baseline_yield else None,
        "labor_change_pct": round(
            (optimized_labor - current_total_labor) / current_total_labor * 100, 2
        ),
    }

    print(json.dumps(summary, indent=2))

    alloc_df = pd.DataFrame([
        {"blok": b, "tenaga_kerja_eksisting": block_current_labor[b],
         "tenaga_kerja_optimal": allocation[b]}
        for b in allocation
    ])
    alloc_df.to_csv(f"{out_dir}/results/labor_allocation_optimal.csv", index=False)
    with open(f"{out_dir}/results/optimization_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary, alloc_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_raw.csv")
    ap.add_argument("--gnn_model", default="outputs/models/graphsage.pt")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--budget_ratio", type=float, default=0.90,
                     help="Rasio anggaran tenaga kerja terhadap total eksisting")
    ap.add_argument("--labor_delta", type=int, default=6,
                     help="Rentang +/- kandidat tenaga kerja per blok")
    args = ap.parse_args()

    run_optimization(args.data, args.gnn_model, args.out_dir,
                      budget_ratio=args.budget_ratio, labor_delta=args.labor_delta)
