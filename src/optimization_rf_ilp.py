"""
optimization_rf_ilp.py
-------------------------
Model hibrida RF-ILP B&B untuk OPTIMASI ALOKASI TENAGA KERJA.

Alur:
  1. Model Random Forest (hasil train_baseline.py) dipakai sebagai
     "surrogate" yang memprediksi tbs_ton sebagai fungsi dari jumlah
     tenaga_kerja_orang (fitur lain pada snapshot terbaru tiap blok
     ditahan konstan) -> menghasilkan kurva respons hasil-terhadap-tenaga
     kerja per blok.
  2. Kurva respons ini menjadi koefisien pada model Integer Linear
     Programming (ILP): pilih SATU level tenaga kerja per blok dari
     himpunan kandidat, agar total prediksi hasil (tbs_ton) MAKSIMUM,
     dengan kendala total tenaga kerja <= anggaran tenaga kerja yang
     tersedia (mis. hasil efisiensi/pengurangan tertentu dari kondisi
     eksisting) serta batas min/maks tenaga kerja per blok.
  3. ILP diselesaikan dengan PuLP + solver CBC, yang secara internal
     memakai algoritma Branch & Bound (B&B) -> inilah komponen "B&B"
     pada RF-ILP B&B.

Keluaran: perbandingan alokasi EKSISTING vs alokasi HASIL OPTIMASI
(total tenaga kerja terpakai & total prediksi hasil tbs_ton).
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import pulp

from data_preprocessing import load_and_prepare, NUMERIC_FEATURES


def latest_snapshot_per_block(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby("blok")["rel_time_index"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def build_response_curve(rf_model, row: pd.Series, feat_cols, labor_candidates):
    """Prediksi tbs_ton untuk setiap kandidat level tenaga kerja,
    fitur lain ditahan konstan pada nilai snapshot terbaru blok tsb."""
    rows = []
    for labor in labor_candidates:
        r = row.copy()
        r["tenaga_kerja_orang"] = labor
        rows.append(r[feat_cols].astype(float).values)
    X = np.vstack(rows)
    preds = rf_model.predict(X)
    return dict(zip(labor_candidates, preds))


def run_optimization(data_csv, rf_model_path, out_dir,
                      budget_ratio=0.90, labor_delta=6, min_labor=3):
    df = load_and_prepare(data_csv)
    divisi_cols = df.attrs.get("divisi_columns")
    feat_cols = list(NUMERIC_FEATURES) + list(divisi_cols)

    rf_model = joblib.load(rf_model_path)

    latest = latest_snapshot_per_block(df)
    print(f"Jumlah blok pada snapshot terbaru: {len(latest)}")

    current_total_labor = int(latest["tenaga_kerja_orang"].sum())
    labor_budget = int(round(current_total_labor * budget_ratio))
    print(f"Total tenaga kerja eksisting: {current_total_labor}")
    print(f"Anggaran tenaga kerja hasil optimasi (rasio={budget_ratio}): {labor_budget}")

    # ---- Bangun kurva respons per blok (surrogate Random Forest) ----
    block_curves = {}
    block_current_labor = {}
    for _, row in latest.iterrows():
        blok = row["blok"]
        current = int(row["tenaga_kerja_orang"])
        block_current_labor[blok] = current
        lo = max(min_labor, current - labor_delta)
        hi = current + labor_delta
        candidates = list(range(lo, hi + 1))
        block_curves[blok] = build_response_curve(rf_model, row, feat_cols, candidates)

    # ---- Prediksi baseline (alokasi eksisting, tanpa optimasi) ----
    baseline_yield = 0.0
    for blok, curve in block_curves.items():
        cur = block_current_labor[blok]
        baseline_yield += curve.get(cur, list(curve.values())[0])

    # ---- Formulasi ILP ----
    prob = pulp.LpProblem("Labor_Allocation_Optimization", pulp.LpMaximize)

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
    ap.add_argument("--rf_model", default="outputs/models/random_forest.joblib")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--budget_ratio", type=float, default=0.90,
                     help="Rasio anggaran tenaga kerja terhadap total eksisting")
    ap.add_argument("--labor_delta", type=int, default=6,
                     help="Rentang +/- kandidat tenaga kerja per blok")
    args = ap.parse_args()

    run_optimization(args.data, args.rf_model, args.out_dir,
                      budget_ratio=args.budget_ratio, labor_delta=args.labor_delta)
