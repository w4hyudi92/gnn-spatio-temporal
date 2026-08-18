"""
app_streamlit.py
-------------------
Aplikasi interaktif (Streamlit) untuk:
  1. Menampilkan perbandingan performa model (GCN, GraphSAGE, RF, SVR, XGBoost)
  2. Menjalankan simulasi prediksi hasil TBS untuk sebuah blok
  3. Menjalankan optimasi alokasi tenaga kerja (RF-ILP Branch & Bound) secara
     interaktif dengan parameter anggaran tenaga kerja yang bisa diatur.

Jalankan:
    streamlit run app_streamlit.py
(pastikan sudah menjalankan main.py minimal sekali agar model & hasil
 tersedia di folder outputs/)
"""
import json
import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_preprocessing import load_and_prepare, NUMERIC_FEATURES   # noqa: E402
from optimization_rf_ilp import run_optimization                     # noqa: E402

st.set_page_config(page_title="Optimasi Alokasi Tenaga Kerja Kebun Sawit (GNN)", layout="wide")

DATA_PATH = "data/dataset_raw.csv"
OUT_DIR = "outputs"

st.title("🌴 Prediksi Spatio-Temporal & Optimasi Alokasi Tenaga Kerja")
st.caption(
    "Berdasarkan paper: *Optimization of Spatio-Temporal Prediction-Based Labor "
    "Allocation Using Graph Neural Network (GNN) Models in Oil Palm Plantations*"
)

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset tidak ditemukan di `{DATA_PATH}`. Jalankan parsing dataset terlebih dahulu.")
    st.stop()


@st.cache_data
def get_data():
    return load_and_prepare(DATA_PATH)


df = get_data()

tab1, tab2, tab3 = st.tabs(["📊 Perbandingan Model", "🔮 Simulasi Prediksi Blok", "⚙️ Optimasi Tenaga Kerja"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.subheader("Perbandingan Performa Model")
    comp_path = f"{OUT_DIR}/results/model_comparison.csv"
    if os.path.exists(comp_path):
        comp_df = pd.read_csv(comp_path)
        st.dataframe(comp_df, use_container_width=True)

        best_model = comp_df.loc[comp_df["R2"].idxmax(), "Model"]
        st.success(f"Model dengan R² tertinggi pada test set: **{best_model}**")

        fig_path = f"{OUT_DIR}/figures/model_comparison.png"
        if os.path.exists(fig_path):
            st.image(fig_path, caption="Perbandingan RMSE / MAE / R² / MAPE antar model")
    else:
        st.warning("Belum ada hasil. Jalankan `python main.py` terlebih dahulu.")

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.subheader("Simulasi Prediksi Hasil TBS per Blok (model Random Forest)")
    rf_path = f"{OUT_DIR}/models/random_forest.joblib"
    if not os.path.exists(rf_path):
        st.warning("Model Random Forest belum tersedia. Jalankan `python main.py` terlebih dahulu.")
    else:
        rf_model = joblib.load(rf_path)
        blocks = sorted(df["blok"].unique())
        selected_block = st.selectbox("Pilih Blok", blocks)

        block_rows = df[df["blok"] == selected_block].sort_values("rel_time_index")
        latest_row = block_rows.iloc[-1]

        col1, col2, col3 = st.columns(3)
        with col1:
            umur = st.number_input("Umur Pohon (tahun)", value=int(latest_row["umur_pohon"]), min_value=1)
            luas = st.number_input("Luas (Ha)", value=float(latest_row["luas_ha"]))
        with col2:
            jml_pohon = st.number_input("Jumlah Pohon", value=int(latest_row["jumlah_pohon"]))
            tenaga_kerja = st.slider("Tenaga Kerja (orang)", 1, 40, int(latest_row["tenaga_kerja_orang"]))
        with col3:
            suhu = st.number_input("Suhu (°C)", value=int(latest_row["suhu"]))
            curah_hujan = st.number_input("Curah Hujan (mm)", value=int(latest_row["curah_hujan"]))

        sim_row = latest_row.copy()
        sim_row["umur_pohon"] = umur
        sim_row["luas_ha"] = luas
        sim_row["jumlah_pohon"] = jml_pohon
        sim_row["tenaga_kerja_orang"] = tenaga_kerja
        sim_row["suhu"] = suhu
        sim_row["curah_hujan"] = curah_hujan

        divisi_cols = df.attrs.get("divisi_columns")
        feat_cols = list(NUMERIC_FEATURES) + list(divisi_cols)
        X_sim = sim_row[feat_cols].astype(float).values.reshape(1, -1)
        pred_tbs = rf_model.predict(X_sim)[0]

        st.metric("Prediksi Hasil TBS", f"{pred_tbs:.2f} ton")
        st.caption(
            f"Data historis terakhir blok {selected_block}: "
            f"tbs_ton aktual = {latest_row['tbs_ton']:.2f} ton dengan "
            f"tenaga kerja = {int(latest_row['tenaga_kerja_orang'])} orang."
        )

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.subheader("Optimasi Alokasi Tenaga Kerja (RF-ILP Branch & Bound)")
    st.markdown(
        "Model Random Forest dipakai sebagai *surrogate* untuk memprediksi hasil "
        "TBS sebagai fungsi dari jumlah tenaga kerja per blok. Hasil ini menjadi "
        "koefisien pada model Integer Linear Programming yang diselesaikan dengan "
        "solver CBC (Branch & Bound) untuk memaksimalkan total prediksi hasil "
        "TBS dengan kendala anggaran total tenaga kerja."
    )

    budget_ratio = st.slider("Rasio anggaran tenaga kerja terhadap kondisi eksisting", 0.5, 1.2, 0.90, 0.05)
    labor_delta = st.slider("Rentang eksplorasi kandidat tenaga kerja (+/-)", 2, 10, 6)

    if st.button("🚀 Jalankan Optimasi"):
        rf_path = f"{OUT_DIR}/models/random_forest.joblib"
        if not os.path.exists(rf_path):
            st.error("Model Random Forest belum tersedia. Jalankan `python main.py` terlebih dahulu.")
        else:
            with st.spinner("Menjalankan Branch & Bound (CBC solver)..."):
                summary, alloc_df = run_optimization(
                    DATA_PATH, rf_path, OUT_DIR,
                    budget_ratio=budget_ratio, labor_delta=labor_delta,
                )

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Tenaga Kerja", f"{summary['optimized_total_labor']}",
                      f"{summary['labor_change_pct']}%")
            c2.metric("Prediksi Total Hasil TBS (Optimal)",
                      f"{summary['optimized_predicted_total_tbs_ton']:.1f} ton",
                      f"{summary['yield_change_pct']}%")
            c3.metric("Status Solver", summary["status"])

            st.dataframe(alloc_df, use_container_width=True)
            st.download_button(
                "⬇️ Unduh Hasil Alokasi (CSV)",
                alloc_df.to_csv(index=False).encode("utf-8"),
                file_name="labor_allocation_optimal.csv",
            )
