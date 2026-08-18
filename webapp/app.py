"""
app.py
-------
Aplikasi Flask: Dashboard, Simulasi Training (live SSE), Perbandingan
Model, dan Analisa (DataTable server-side dengan filter divisi/blok/model).

Jalankan (dari root folder project):
    cd webapp
    python app.py
Lalu buka http://127.0.0.1:5000
"""
import json
import os
import sqlite3
import sys

import pandas as pd
from flask import Flask, render_template, request, jsonify, Response, stream_with_context

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # root project
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

DATA_CSV = os.path.join(BASE_DIR, "data", "dataset_raw.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DB_PATH = os.path.join(OUT_DIR, "results", "predictions.db")
COMPARISON_CSV = os.path.join(OUT_DIR, "results", "model_comparison.csv")
OPTIMIZATION_SUMMARY_JSON = os.path.join(OUT_DIR, "results", "optimization_summary.json")
LABOR_ALLOCATION_CSV = os.path.join(OUT_DIR, "results", "labor_allocation_optimal.csv")

app = Flask(__name__)

MODEL_FILES = {
    "GCN": "models/gcn.pt",
    "GraphSAGE": "models/graphsage.pt",
    "RandomForest": "models/random_forest.joblib",
    "XGBoost": "models/xgboost.joblib",
    "SVR": "models/svr.joblib",
}


# ---------------------------------------------------------------- helpers
def _dataset_stats():
    if not os.path.exists(DATA_CSV):
        return {"total_rows": "-", "total_blocks": "-", "total_divisi": "-", "trained_models": 0}
    df = pd.read_csv(DATA_CSV, usecols=["blok", "divisi"])
    trained = sum(1 for p in MODEL_FILES.values() if os.path.exists(os.path.join(OUT_DIR, p)))
    return {
        "total_rows": f"{len(df):,}",
        "total_blocks": df["blok"].nunique(),
        "total_divisi": df["divisi"].nunique(),
        "trained_models": trained,
    }


def _load_comparison():
    if not os.path.exists(COMPARISON_CSV):
        return None
    df = pd.read_csv(COMPARISON_CSV)
    return df


# ---------------------------------------------------------------- pages
@app.route("/figures/<path:filename>")
def serve_figure(filename):
    from flask import send_from_directory
    return send_from_directory(os.path.join(OUT_DIR, "figures"), filename)


@app.route("/")
def dashboard():
    stats = _dataset_stats()
    comp = _load_comparison()
    best_model = None
    if comp is not None and len(comp):
        best_model = comp.loc[comp["R2"].idxmax()].to_dict()
    return render_template("dashboard.html", active="dashboard", stats=stats, best_model=best_model)


@app.route("/training")
def training():
    return render_template("training.html", active="training")


@app.route("/comparison")
def comparison():
    comp = _load_comparison()
    comparison_rows = comp.to_dict(orient="records") if comp is not None else None
    labels = comp["Model"].tolist() if comp is not None else []
    rmse = comp["RMSE"].round(3).tolist() if comp is not None else []
    mae = comp["MAE"].round(3).tolist() if comp is not None else []
    r2 = comp["R2"].round(3).tolist() if comp is not None else []
    mape = comp["MAPE(%)"].round(2).tolist() if comp is not None else []
    scatter_available = os.path.exists(os.path.join(OUT_DIR, "figures", "scatter_actual_vs_predicted.png"))
    return render_template(
        "comparison.html", active="comparison", comparison=comparison_rows,
        labels=labels, rmse=rmse, mae=mae, r2=r2, mape=mape,
        scatter_available=scatter_available,
    )


@app.route("/analysis")
def analysis():
    has_data = os.path.exists(DB_PATH)
    models, divisi_list, blok_list = [], [], []
    if has_data:
        conn = sqlite3.connect(DB_PATH)
        models = [r[0] for r in conn.execute("SELECT DISTINCT model FROM predictions ORDER BY model")]
        divisi_list = [r[0] for r in conn.execute("SELECT DISTINCT divisi FROM predictions ORDER BY divisi")]
        blok_list = [r[0] for r in conn.execute("SELECT DISTINCT blok FROM predictions ORDER BY blok")]
        conn.close()
    return render_template(
        "analysis.html", active="analysis", has_data=has_data,
        models=models, divisi_list=divisi_list, blok_list=blok_list,
    )


@app.route("/cross-validation")
def cross_validation_page():
    cv_path = os.path.join(OUT_DIR, "results", "cv_results.csv")
    summary_path = os.path.join(OUT_DIR, "results", "cv_summary.csv")
    gnn_details_path = os.path.join(OUT_DIR, "results", "cv_gnn_details.json")
    has_data = os.path.exists(cv_path)

    cv_data, summary, models, gnn_details = [], [], [], {}
    if has_data:
        cv_df = pd.read_csv(cv_path)
        cv_data = cv_df.to_dict(orient="records")
        models = sorted(cv_df["model"].unique().tolist())
        if os.path.exists(summary_path):
            summary = pd.read_csv(summary_path).to_dict(orient="records")
        if os.path.exists(gnn_details_path):
            with open(gnn_details_path) as fh:
                gnn_details = json.load(fh)

    return render_template(
        "cross_validation.html", active="cross_validation", has_data=has_data,
        cv_data=cv_data, summary=summary, models=models, gnn_details=gnn_details,
    )


# ---------------------------------------------------------------- API: training stream (SSE)
@app.route("/api/train/stream")
def api_train_stream():
    model_name = request.args.get("model", "GraphSAGE")
    sample_frac = float(request.args.get("sample_frac", 0.08))
    epochs = int(request.args.get("epochs", 25))

    from training_stream import stream_training

    def event_generator():
        for event in stream_training(model_name, sample_frac=sample_frac, epochs=epochs, data_csv=DATA_CSV):
            yield f"data: {json.dumps(event)}\n\n"

    response = Response(stream_with_context(event_generator()), mimetype="text/event-stream")
    # Header wajib agar respons streaming TIDAK dibuffer oleh browser/proxy
    # (penyebab paling umum error "Koneksi streaming terputus" / ERR_CONNECTION_RESET pada SSE)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"   # nonaktifkan buffering nginx (jika ada)
    return response


# ---------------------------------------------------------------- API: analysis (DataTables server-side)
COLUMN_MAP = ["model", "blok", "divisi", "tahun_tanam", "bulan",
              "actual_tbs_ton", "predicted_tbs_ton", "abs_error", "error_pct"]


@app.route("/api/analysis", methods=["POST"])
def api_analysis():
    if not os.path.exists(DB_PATH):
        return jsonify({"draw": 0, "recordsTotal": 0, "recordsFiltered": 0, "data": []})

    draw = int(request.form.get("draw", 1))
    start = int(request.form.get("start", 0))
    length = int(request.form.get("length", 15))
    search_value = request.form.get("search[value]", "").strip()

    order_col_idx = int(request.form.get("order[0][column]", 7))
    order_dir = request.form.get("order[0][dir]", "desc")
    order_col = COLUMN_MAP[order_col_idx] if order_col_idx < len(COLUMN_MAP) else "abs_error"
    order_dir = "ASC" if order_dir == "asc" else "DESC"

    f_model = request.form.get("model", "").strip()
    f_divisi = request.form.get("divisi", "").strip()
    f_blok = request.form.get("blok", "").strip()

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    where, params = [], []
    if f_model:
        where.append("model = ?"); params.append(f_model)
    if f_divisi:
        where.append("divisi = ?"); params.append(f_divisi)
    if f_blok:
        where.append("blok = ?"); params.append(f_blok)
    if search_value:
        where.append("(blok LIKE ? OR divisi LIKE ? OR model LIKE ?)")
        like = f"%{search_value}%"
        params += [like, like, like]

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    filtered = conn.execute(f"SELECT COUNT(*) FROM predictions {where_sql}", params).fetchone()[0]

    rows = conn.execute(
        f"""SELECT model, blok, divisi, tahun_tanam, bulan,
                   ROUND(actual_tbs_ton,2) actual_tbs_ton,
                   ROUND(predicted_tbs_ton,2) predicted_tbs_ton,
                   ROUND(abs_error,2) abs_error,
                   ROUND(error_pct,2) error_pct
            FROM predictions {where_sql}
            ORDER BY {order_col} {order_dir}
            LIMIT ? OFFSET ?""",
        params + [length, start],
    ).fetchall()
    conn.close()

    data = [dict(r) for r in rows]
    return jsonify({"draw": draw, "recordsTotal": total, "recordsFiltered": filtered, "data": data})


@app.route("/optimization-result")
def optimization_result():
    has_data = os.path.exists(OPTIMIZATION_SUMMARY_JSON) and os.path.exists(LABOR_ALLOCATION_CSV)

    summary, allocation = {}, []
    n_optimized, n_unchanged, n_reduced = 0, 0, 0
    if has_data:
        with open(OPTIMIZATION_SUMMARY_JSON) as f:
            summary = json.load(f)

        alloc_df = pd.read_csv(LABOR_ALLOCATION_CSV)
        alloc_df["selisih"] = alloc_df["tenaga_kerja_optimal"] - alloc_df["tenaga_kerja_eksisting"]
        alloc_df["persentase"] = (
            alloc_df["selisih"] / alloc_df["tenaga_kerja_eksisting"] * 100
        ).round(2)
        alloc_df = alloc_df.sort_values("selisih").reset_index(drop=True)
        allocation = alloc_df.to_dict(orient="records")

        n_reduced = int((alloc_df["selisih"] < 0).sum())
        n_optimized = int((alloc_df["selisih"] > 0).sum())
        n_unchanged = int((alloc_df["selisih"] == 0).sum())

    return render_template(
        "optimization_result.html", active="optimization_result", has_data=has_data,
        summary=summary, allocation=allocation,
        n_reduced=n_reduced, n_optimized=n_optimized, n_unchanged=n_unchanged,
    )


@app.route("/ablation")
def ablation_page():
    summary_path = os.path.join(OUT_DIR, "results", "ablation_summary.csv")
    detail_path = os.path.join(OUT_DIR, "results", "ablation_detail.csv")
    has_data = os.path.exists(summary_path)

    summary, detail = [], []
    if has_data:
        summary = pd.read_csv(summary_path).to_dict(orient="records")
        if os.path.exists(detail_path):
            detail = pd.read_csv(detail_path).to_dict(orient="records")

    return render_template("ablation.html", active="ablation", has_data=has_data,
                            summary=summary, detail=detail)


if __name__ == "__main__":
    # Flask dev server (Werkzeug) TIDAK dirancang untuk koneksi streaming (SSE)
    # yang stabil -> sering menyebabkan ERR_CONNECTION_RESET / koneksi terputus,
    # terutama di Windows. Kita pakai Waitress (WSGI server production-grade,
    # cross-platform, stabil untuk long-lived connection) sebagai default,
    # dengan fallback ke Flask dev server jika waitress belum terinstall.
    try:
        from waitress import serve
        print("Menjalankan server dengan Waitress di http://127.0.0.1:5000 ...")
        print("(Tekan CTRL+C untuk berhenti)")
        serve(app, host="0.0.0.0", port=5000, threads=8)
    except ImportError:
        print("Waitress belum terinstall (pip install waitress) — fallback ke Flask dev server.")
        print("CATATAN: Flask dev server kurang stabil untuk streaming (SSE) pada beberapa OS/browser.")
        app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)
