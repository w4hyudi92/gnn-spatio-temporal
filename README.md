# Optimasi Alokasi Tenaga Kerja Berbasis Prediksi Spatio-Temporal (GNN) — Kebun Sawit

Implementasi Python untuk eksperimen terkait judul jurnal:
**"Optimization of Spatio-Temporal Prediction-Based Labor Allocation Using Graph
Neural Network (GNN) Models in Oil Palm Plantations"**

Model yang diimplementasikan:
- **GraphSAGE** & **GCN** (Graph Convolutional Network) — prediksi spatio-temporal
- **Random Forest**, **SVR**, **XGBoost** — baseline non-graph
- **RF-ILP B&B** (Random Forest + Integer Linear Programming + Branch & Bound) —
  model hibrida untuk **optimasi alokasi tenaga kerja**

---

## 1. Dataset

Sumber: `datasetsawit` (`spasiotemporal.sql`) — 117.896 baris, 500 blok kebun,
10 divisi, observasi bulanan (2007–2023) dengan kolom:

| Kolom | Deskripsi |
|---|---|
| umur_pohon | Umur pohon sawit (tahun) |
| blok / divisi | Identitas spasial blok & divisi |
| luas_ha / jumlah_pohon | Luas lahan & jumlah pohon per blok |
| tahun_tanam / bulan | Penanda waktu |
| tenaga_kerja_orang | Jumlah tenaga kerja (fitur **dan** variabel keputusan optimasi) |
| suhu / curah_hujan | Variabel iklim |
| frekuensi_pemupukan_per_bulan | Intensitas pemupukan |
| **tbs_ton** | **Target prediksi** — hasil Tandan Buah Segar (ton) |

## 2. Asumsi Desain Penting (baca sebelum menyesuaikan ke naskah jurnal Anda)

Dataset **tidak** memiliki koordinat lokasi (lat/long) maupun kolom "tahun
observasi" yang konsisten secara global antar blok (nilai `tahun_tanam` pada
satu `blok` yang sama bisa berubah-ubah antar baris — indikasi data bersifat
sintetis/simulasi). Karena itu, graph spatio-temporal dibangun dengan
pendekatan berikut (didokumentasikan secara eksplisit agar transparan dan
mudah disesuaikan bila metodologi asli di jurnal Anda berbeda):

1. **Node** = satu baris observasi (blok pada satu siklus tahun_tanam+bulan).
2. **Waktu relatif per blok** (`rel_time_index`): baris tiap blok diurutkan
   sendiri berdasarkan `(tahun_tanam, bulan)` → indeks 0..N-1. Ini menjaga
   urutan kronologis yang valid untuk blok tsb tanpa perlu asumsi kalender
   global yang konsisten.
3. **Edge temporal**: menghubungkan `rel_time_index t → t+1` pada blok yang
   sama (menangkap dinamika waktu blok tsb).
4. **Edge spasial**: menghubungkan blok-blok dengan `divisi` yang sama pada
   `rel_time_index` yang sama (proxy "blok tetangga secara administratif,
   pada titik siklus operasional yang sama"), dibentuk sebagai *ring* agar
   jumlah edge tetap linear terhadap jumlah node (skalabel untuk ~118rb baris).
5. **Split train/val/test**: time-based per blok (70/15/15 berdasarkan
   `rel_time_index`) — BUKAN random split — untuk mencegah kebocoran data
   dari masa depan ke masa lalu (sesuai konteks forecasting).
6. **Target optimasi**: prediksi `tbs_ton` digunakan sebagai dasar model
   RF-ILP B&B untuk mengalokasikan ulang `tenaga_kerja_orang` secara optimal.

> Jika naskah jurnal Anda mendefinisikan graph/relasi spasial secara berbeda
> (mis. berdasarkan jarak geografis aktual), sesuaikan fungsi
> `build_spatial_edges()` pada `src/graph_builder.py`.

## 3. Struktur Project

```
palm_gnn_project/
├── data/
│   └── dataset_raw.csv          # hasil parsing spasiotemporal.sql
├── src/
│   ├── parse_sql.py             # parsing dump SQL -> CSV
│   ├── data_preprocessing.py    # feature engineering + split time-based
│   ├── graph_builder.py         # konstruksi graph spatio-temporal (PyG)
│   ├── models_gnn.py            # arsitektur GCN & GraphSAGE
│   ├── models_baseline.py       # RandomForest, SVR, XGBoost
│   ├── train_baseline.py        # training + evaluasi baseline
│   ├── train_gnn.py             # training + evaluasi GCN/GraphSAGE (full-batch)
│   ├── optimization_rf_ilp.py   # RF-ILP Branch & Bound (alokasi tenaga kerja)
│   ├── export_predictions.py    # export prediksi test-set semua model -> SQLite
│   ├── cross_validation.py      # 5-Fold Cross-Validation kronologis (semua model)
│   ├── ablation_study.py        # Ablation study edge spasial vs temporal (GraphSAGE)
│   ├── scatter_analysis.py      # Scatter plot & analisis residual aktual vs prediksi
│   ├── training_stream.py       # generator live-training utk aplikasi web
│   ├── evaluate_compare.py      # tabel & grafik perbandingan model
│   └── utils.py                 # metrik evaluasi (RMSE, MAE, R2, MAPE)
├── webapp/
│   ├── app.py                   # aplikasi Flask (Dashboard/Training/Comparison/Analysis)
│   ├── templates/                # halaman HTML (Jinja2)
│   └── static/css/style.css      # styling (background putih)
├── outputs/
│   ├── models/                  # model terlatih (.pt / .joblib)
│   ├── figures/                 # grafik perbandingan & kurva loss
│   └── results/                 # metrik, hasil optimasi, predictions.db (json/csv/sqlite)
├── app_streamlit.py             # aplikasi Streamlit alternatif (opsional)
├── main.py                      # menjalankan seluruh pipeline
└── requirements.txt
```

## 4. Instalasi

```bash
python -m venv venv && source venv/bin/activate     # opsional
pip install -r requirements.txt
```

## 5. Menjalankan Pipeline Lengkap

```bash
# Jika mulai dari file .sql mentah:
python main.py --sql data/spasiotemporal.sql

# Jika data/dataset_raw.csv sudah ada:
python main.py

# Uji cepat / debugging (subset 5% blok, epoch sedikit):
python main.py --sample_frac 0.05 --epochs 5
```

Argumen penting `main.py`:
| Argumen | Default | Keterangan |
|---|---|---|
| `--sample_frac` | 1.0 | Fraksi blok yang dipakai (untuk uji cepat) |
| `--epochs` | 30 | Jumlah epoch GCN/GraphSAGE |
| `--svr_max_train` | 15000 | Batas subsampling data latih SVR (kompleksitas kuadratik) |
| `--budget_ratio` | 0.90 | Rasio anggaran tenaga kerja pada tahap optimasi |
| `--skip_baseline` / `--skip_gnn` / `--skip_optimization` | - | Lewati tahap tertentu |

Dapat juga menjalankan setiap tahap terpisah:
```bash
cd src
python train_baseline.py --sample_frac 1.0
python train_gnn.py --epochs 60
python evaluate_compare.py
python optimization_rf_ilp.py --budget_ratio 0.85
```

## 6. Aplikasi Web (Flask)

Aplikasi web utama ada di folder `webapp/` dengan 4 menu:

| Menu | Fungsi |
|---|---|
| **Dashboard** | Ringkasan dataset (jumlah baris, blok, divisi) & status model terlatih |
| **Simulasi Training** | Latih model (GCN/GraphSAGE/RF/SVR/XGBoost) secara *live* di browser — progres tiap epoch & kurva loss ditampilkan real-time (via Server-Sent Events) |
| **Perbandingan Model** | Grafik & tabel RMSE/MAE/R²/MAPE seluruh model pada test set |
| **Analisa** | Tabel interaktif (DataTable, server-side) prediksi vs aktual per baris test set — filter berdasarkan **model**, **divisi**, dan **blok** |

Background putih bersih, tabel & filter memakai **DataTables** (server-side
processing agar tetap cepat meski datanya besar), grafik memakai **Chart.js**.

### Cara menjalankan

```bash
# 1) Pastikan sudah pernah menjalankan pipeline utama minimal sekali
python main.py

# 2) Build database prediksi untuk halaman Analisa
python src/export_predictions.py

# 3) Jalankan aplikasi web
cd webapp
python app.py
```

Lalu buka **http://127.0.0.1:5000** di browser.

> Server dijalankan dengan **Waitress** (WSGI server production-grade,
> cross-platform) secara otomatis jika sudah terinstall (`pip install -r
> requirements.txt` sudah mencakupnya). Ini penting untuk kestabilan
> koneksi streaming (SSE) pada menu Simulasi Training — Flask dev server
> bawaan (Werkzeug) sering menyebabkan `ERR_CONNECTION_RESET` / koneksi
> terputus pada streaming, terutama di Windows. Jika `waitress` belum
> terinstall, aplikasi otomatis fallback ke Flask dev server (kurang stabil
> untuk SSE, tapi tetap berfungsi untuk halaman lain).

> Menu "Simulasi Training" menjalankan training SUNGGUHAN (bukan animasi
> palsu) tapi pada `sample_frac` kecil (default 0.08 / bisa diatur lewat
> slider) agar tetap responsif secara real-time di browser. Untuk hasil
> final skala penuh (yang dipakai pada Bagian 7 di bawah), tetap gunakan
> `python main.py` / `src/train_gnn.py` dengan `sample_frac=1.0`.

> Setiap kali Anda melatih ulang model dengan data/parameter berbeda,
> jalankan ulang `python src/export_predictions.py` agar halaman Analisa
> menampilkan prediksi model yang terbaru.

## 7. Hasil Eksperimen (100% data, 60 epoch, split time-based per blok)

| Model | RMSE | MAE | R² | MAPE (%) |
|---|---|---|---|---|
| GCN | 5.854 | 4.600 | 0.540 | 14.52 |
| **GraphSAGE** | **3.907** | **3.085** | **0.795** | **9.89** |
| Random Forest | 4.417 | 3.439 | 0.738 | 11.42 |
| XGBoost | 4.141 | 3.307 | 0.770 | 10.52 |
| SVR | 5.124 | 4.005 | 0.648 | 12.57 |

**GraphSAGE memberikan performa terbaik** pada seluruh metrik — mengonfirmasi
manfaat pemodelan relasi spasial (antar-divisi) dan temporal (antar-siklus
blok) dibanding model tabular biasa. GCN tertinggal dari GraphSAGE, konsisten
dengan literatur: agregasi *mean/pooling* GraphSAGE umumnya lebih toleran
terhadap variasi derajat node dibanding normalisasi simetris GCN pada graph
dengan struktur derajat tidak seragam seperti graph spatio-temporal ini.

*(SVR dilatih pada subsample 15.000 baris karena kompleksitas kernel RBF
~O(n²–n³); RF dibatasi `max_depth=18` untuk menjaga ukuran model & generalisasi.)*

### Optimasi RF-ILP B&B (contoh: anggaran tenaga kerja diturunkan 10%)

| | Eksisting | Hasil Optimasi |
|---|---|---|
| Total tenaga kerja | 7.750 orang | 6.975 orang (−10%) |
| Prediksi total hasil TBS | 15.553,6 ton | 15.693,9 ton (**+0,9%**) |

Realokasi tenaga kerja antar-blok (dari blok dengan respons marjinal rendah
ke blok dengan respons marjinal tinggi terhadap tambahan tenaga kerja)
menghasilkan **penghematan tenaga kerja 10% dengan prediksi hasil yang tetap
naik**, sesuai tujuan optimasi pada judul jurnal.

## 8. 5-Fold Cross-Validation (Walk-Forward, per Tahun)

Selain evaluasi 1x split (Bagian 7), tersedia juga **K-Fold Cross-Validation
walk-forward** (`src/cross_validation.py`) untuk mengukur konsistensi model
lintas periode waktu yang berbeda — meniru format Tabel "Per-Fold
Cross-Validation Results" pada naskah jurnal.

**Skema**: setiap fold = SATU TAHUN sebagai test period (2019, 2020, 2021,
2022, 2023 — mengikuti rentang tahun_tanam ≥ 2019, sesuai contoh Tabel IV di
naskah jurnal Anda). Training memakai **walk-forward / expanding window**:
HANYA data dari tahun-tahun SEBELUM periode test (termasuk histori 2007–2018
yang tersedia di dataset) — bukan seluruh fold lain seperti K-fold acak
biasa. Ini penting agar tidak ada informasi masa depan yang "bocor" ke
training, sesuai konteks forecasting yang sebenarnya.

| Fold | Test Period | n_train | n_test |
|---|---|---|---|
| 1 | 2019 | 85.277 | 1.620 |
| 2 | 2020 | 86.643 | 3.252 |
| 3 | 2021 | 89.385 | 4.848 |
| 4 | 2022 | 93.486 | 5.000 |
| 5 | 2023 | 97.793 | 2.605 |

### Menjalankan

```bash
python src/cross_validation.py --models GraphSAGE GCN RandomForest XGBoost SVR --min_year 2019 --scheme walkforward
# uji cepat:
python src/cross_validation.py --models GraphSAGE --sample_frac 0.15 --epochs 15 --min_year 2019
```

Argumen tambahan: `--scheme walkforward|blocked`, `--min_year`, `--max_year`,
`--n_folds`. Hasil disimpan ke `outputs/results/cv_results.csv` (per-fold)
dan `cv_summary.csv` (Mean ± Std), serta bisa dilihat interaktif di menu
**Cross-Validation** pada aplikasi web.

### Hasil (100% data, walk-forward, min_year=2019)

| Model | RMSE | MAE | MAPE (%) | R² |
|---|---|---|---|---|
| **XGBoost** | **4.824 ± 1.628** | **3.918 ± 1.399** | 15.35 ± 12.14 | **0.538 ± 0.370** |
| GraphSAGE | 4.828 ± 1.715 | 3.911 ± 1.511 | **15.54 ± 12.80** | 0.537 ± 0.370 |
| Random Forest | 5.375 ± 2.731 | 4.334 ± 2.330 | 17.89 ± 17.56 | 0.359 ± 0.752 |
| GCN | 6.385 ± 1.393 | 5.141 ± 1.282 | 19.63 ± 13.44 | 0.241 ± 0.370 |
| SVR | 6.182 ± 2.521 | 5.056 ± 2.303 | 19.93 ± 17.86 | 0.219 ± 0.702 |

GraphSAGE dan XGBoost **hampir seri** di skema walk-forward ini (selisih
RMSE < 0,01 ton) — detail per fold ada di `outputs/results/cv_results.csv`.

### ⚠️ Temuan Penting: Anomali Fold 1 (2019)

**Fold 1 (test period 2019) tampil jauh lebih buruk di SEMUA model**
(GraphSAGE R²=-0.111, MAPE=38,4%; Random Forest R²=-0.986, MAPE=49,3%),
sedangkan Fold 2–5 normal (R² 0,57–0,76 untuk GraphSAGE). Ini bukan bug —
sudah saya telusuri akar penyebabnya:

> **100% baris pada test set 2019 berasal dari pohon berumur 4–5 tahun**
> (tanaman muda), sedangkan pada data training (tahun < 2019) hanya
> **1,9%** barisnya yang punya pohon semuda itu. Model praktis dipaksa
> **mengekstrapolasi** ke rentang umur pohon yang nyaris tidak pernah
> ia lihat saat training — hasil hasil panen pohon muda secara alami jauh
> lebih rendah (rata-rata tbs_ton 2019 = 21,6 ton vs 36,0 ton di tahun
> lain), sehingga seluruh model salah prediksi ke arah yang sama (terlalu
> tinggi).

Ini temuan yang **layak dilaporkan di bagian Diskusi/Limitasi** paper Anda
(bukan disembunyikan) — menunjukkan model bekerja baik untuk kondisi yang
representatif secara historis, tapi perlu kehati-hatian untuk kohort
ekstrem yang jarang muncul di data training (mis. tanaman yang baru
ditanam/replanting). Jika Fold 1 dikeluarkan, performa GraphSAGE pada
Fold 2–5 saja jauh lebih stabil (R² 0,57–0,76, MAPE 9–11%) — konsisten
dengan hasil evaluasi single-split di Bagian 7.

## 9. Ablation Study — Kontribusi Edge Spasial vs Temporal

`src/ablation_study.py` menguji 4 varian graph untuk GraphSAGE, dievaluasi
dengan skema 5-fold walk-forward yang sama dengan Bagian 8, supaya hasilnya
adil dan bisa dibandingkan langsung.

```bash
python src/ablation_study.py
# uji cepat:
python src/ablation_study.py --sample_frac 0.15 --epochs 20
```

### Hasil (100% data, min_year=2019)

| Variant | RMSE (ton) | MAPE (%) | R² |
|---|---|---|---|
| Full Model (spasial + temporal) | 4.828 ± 1.715 | 15.54 ± 12.80 | 0.537 ± 0.370 |
| **w/o Spatial** (hanya temporal) | **2.447 ± 0.309** | **7.20 ± 4.09** | **0.891 ± 0.035** |
| w/o Temporal (hanya spasial) | 6.013 ± 2.152 | 19.62 ± 15.96 | 0.280 ± 0.586 |
| w/o Both (tanpa edge) | 5.591 ± 1.865 | 18.76 ± 14.81 | 0.379 ± 0.494 |

### ⚠️ Temuan Penting (dilaporkan apa adanya, tidak dipoles)

**Edge SPASIAL pada desain graph saat ini justru MERUSAK performa model**,
bukan membantu. Model tanpa edge spasial (**w/o Spatial**, hanya pakai edge
temporal) memberikan hasil **jauh lebih baik dan lebih stabil** dibanding
Full Model (RMSE turun dari 4,83 → 2,45 ton; R² naik dari 0,537 → 0,891;
std R² turun drastis dari 0,370 → 0,035). Sebaliknya, edge TEMPORAL
terbukti bermanfaat — **w/o Temporal** (hanya edge spasial) adalah varian
**terburuk** dari semuanya.

**Kemungkinan penyebab**: edge spasial pada implementasi ini dibangun
sebagai proxy (menghubungkan blok-blok dalam `divisi` yang sama pada
`rel_time_index` yang sama — lihat Bagian 2), karena dataset tidak punya
koordinat geografis asli. `divisi` adalah pengelompokan administratif yang
mencakup wilayah cukup luas dan heterogen, sehingga blok-blok yang
"terhubung" lewat edge ini belum tentu benar-benar mirip kondisinya —
edge ini kemungkinan lebih banyak menyuntikkan NOISE ketimbang sinyal
spasial yang berguna, terutama pada fold-fold dengan distribusi data yang
sudah sulit (mis. Fold 1/2019 yang dibahas di Bagian 8).

**Implikasi untuk paper Anda**: ini adalah temuan ablation yang **valid dan
layak dilaporkan** — bukan berarti pendekatan GNN gagal, justru menunjukkan
bahwa desain relasi spasial adalah komponen yang KRITIS dan perlu
dirancang hati-hati. Beberapa opsi tindak lanjut:
1. Laporkan temuan ini sebagai bagian dari ablation study & diskusi
   limitasi — nilai ilmiah yang baik justru dari mengetahui komponen mana
   yang benar-benar berkontribusi.
2. Jika naskah jurnal Anda punya definisi relasi spasial yang berbeda
   (mis. berdasarkan jarak geografis aktual antar blok, bukan proxy
   `divisi`), beri tahu saya datanya (kalau ada koordinat blok) — bisa
   saya implementasikan definisi edge spasial yang lebih bermakna di
   `build_spatial_edges()` (`src/graph_builder.py`), lalu ulangi ablation
   ini untuk melihat apakah hasilnya berubah.
3. Sebagai alternatif, model "temporal-only" ini sendiri bisa dijadikan
   varian utama yang dilaporkan (mengingat hasilnya justru terbaik),
   dengan tetap menjelaskan mengapa spasial belum berkontribusi positif.

## 10. Scatter Plot & Analisis Residual

`src/scatter_analysis.py` menghasilkan 2 grafik dari data test-set seluruh
model (`predictions.db`, hasil `export_predictions.py`):

```bash
python src/export_predictions.py   # kalau belum
python src/scatter_analysis.py
```

- **`outputs/figures/scatter_actual_vs_predicted.png`** — scatter plot
  Aktual vs Prediksi per model, dengan garis diagonal y=x sebagai acuan
  prediksi sempurna, plus anotasi R²/RMSE/MAPE per model.
- **`outputs/figures/residuals_per_model.png`** — residual (Prediksi −
  Aktual) terhadap nilai aktual, untuk melihat apakah model bias
  sistematis under/over-predict pada rentang nilai tertentu.

Kedua grafik ini juga tampil otomatis di menu **Perbandingan Model** pada
aplikasi web.

## 11. Menyesuaikan dengan Naskah Jurnal Anda

Karena saya tidak memiliki teks lengkap jurnal Anda (hanya judul), beberapa
pilihan desain dibuat berdasarkan asumsi yang wajar & didokumentasikan (lihat
Bagian 2). Bagian yang paling mungkin perlu disesuaikan:
- Definisi edge spasial (`build_spatial_edges` di `graph_builder.py`) jika
  jurnal Anda mendefinisikan ketetanggaan blok secara berbeda.
- Hyperparameter GCN/GraphSAGE (`hidden_channels`, jumlah layer, dropout) di
  `models_gnn.py` bila jurnal menetapkan arsitektur spesifik.
- Formulasi constraint ILP (`optimization_rf_ilp.py`) bila ada batasan lain
  (mis. anggaran biaya, bukan hanya jumlah tenaga kerja).
