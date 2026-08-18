"""
data_preprocessing.py
----------------------
Feature engineering untuk prediksi spatio-temporal hasil TBS (tbs_ton).

Asumsi desain (karena dataset tidak memiliki koordinat spasial eksplisit
maupun kolom "tahun observasi" yang konsisten global):

1. Setiap BLOK memiliki urutan waktunya sendiri. Baris milik satu blok
   diurutkan berdasarkan (tahun_tanam, bulan) lalu diberi
   `rel_time_index` = 0..N-1 (urutan kronologis relatif blok tsb).
2. Kolom `divisi` pada tiap baris dipakai sebagai penanda klaster spasial
   (proxy lokasi, karena tidak ada lat/long).
3. Fitur lag (`lag_tbs_1`, `roll_mean_tbs_3`) dibangun mengikuti urutan
   rel_time_index per blok -> menangkap dependensi temporal.
4. Split train/val/test dilakukan secara TIME-BASED per blok (70/15/15
   berdasarkan rel_time_index), bukan random split, supaya tidak ada
   kebocoran informasi masa depan (data leakage) -- sesuai konteks
   spatio-temporal forecasting.

Target prediksi utama: `tbs_ton` (hasil panen, ton).
`tenaga_kerja_orang` diperlakukan sebagai FITUR (jumlah tenaga kerja saat
itu) sekaligus sebagai variabel keputusan pada tahap optimasi RF-ILP B&B.
"""
import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "umur_pohon", "luas_ha", "jumlah_pohon", "tenaga_kerja_orang",
    "suhu", "curah_hujan", "frekuensi_pemupukan_per_bulan",
    "bulan_sin", "bulan_cos", "lag_tbs_1", "roll_mean_tbs_3",
]
CATEGORICAL_FEATURE = "divisi"
TARGET = "tbs_ton"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["blok", "tahun_tanam", "bulan"]).reset_index(drop=True)

    # urutan waktu relatif per blok
    df["rel_time_index"] = df.groupby("blok").cumcount()
    df["blok_n_obs"] = df.groupby("blok")["blok"].transform("count")

    # encoding musiman siklik untuk bulan
    df["bulan_sin"] = np.sin(2 * np.pi * df["bulan"] / 12)
    df["bulan_cos"] = np.cos(2 * np.pi * df["bulan"] / 12)

    # fitur lag & rolling mean tbs_ton (berdasarkan histori blok itu sendiri)
    grp = df.groupby("blok")["tbs_ton"]
    df["lag_tbs_1"] = grp.shift(1)
    df["roll_mean_tbs_3"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

    # isi nilai awal (baris pertama tiap blok) dengan rata-rata blok tsb
    block_mean = df.groupby("blok")["tbs_ton"].transform("mean")
    df["lag_tbs_1"] = df["lag_tbs_1"].fillna(block_mean)
    df["roll_mean_tbs_3"] = df["roll_mean_tbs_3"].fillna(block_mean)

    # one-hot untuk divisi (dipakai baseline models; GNN pakai index embedding)
    divisi_dummies = pd.get_dummies(df["divisi"], prefix="div")
    df = pd.concat([df, divisi_dummies], axis=1)
    df.attrs["divisi_columns"] = list(divisi_dummies.columns)

    # kode integer divisi (untuk grouping graph & embedding opsional)
    df["divisi_code"] = df["divisi"].astype("category").cat.codes
    df["blok_code"] = df["blok"].astype("category").cat.codes

    return df


def time_based_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    """Split per-blok berdasarkan rel_time_index (menghindari leakage temporal)."""
    df = df.copy()
    frac = df["rel_time_index"] / (df["blok_n_obs"] - 1).clip(lower=1)

    split = np.where(
        frac <= train_frac, "train",
        np.where(frac <= train_frac + val_frac, "val", "test")
    )
    df["split"] = split
    return df


def assign_year_folds(df: pd.DataFrame, n_folds: int = 5, min_year: int = None, max_year: int = None):
    """Membagi data menjadi n_folds blok KRONOLOGIS berdasarkan `tahun_tanam`
    (dipakai sebagai proxy tahun observasi), dengan ukuran baris per fold
    dibuat seimbang (bukan sekadar jumlah tahun yang sama, karena jumlah
    baris per tahun pada dataset ini tidak merata).

    min_year / max_year: batasi rentang tahun yang dipakai untuk CV (baris
    di luar rentang ini DIBUANG dari df yang dikembalikan) -- berguna kalau
    Anda hanya ingin fold mengikuti periode tertentu (mis. 2019 ke atas,
    sesuai rentang pada naskah jurnal), bukan seluruh histori dataset.

    Mengembalikan:
      df       : (sudah difilter min_year/max_year bila diisi) dengan kolom
                 tambahan `cv_fold` (0..n_folds-1)
      fold_info: dict {fold_idx: {"years": [...], "label": "2019" / "2019-2021"}}
    """
    df = df.copy()
    if min_year is not None:
        df = df[df["tahun_tanam"] >= min_year]
    if max_year is not None:
        df = df[df["tahun_tanam"] <= max_year]
    df = df.reset_index(drop=True)

    year_counts = df.groupby("tahun_tanam").size().sort_index()
    years = year_counts.index.tolist()
    counts = year_counts.values
    total = counts.sum()

    if len(years) <= n_folds:
        # jumlah tahun yang tersedia <= jumlah fold -> satu tahun per fold
        # (persis seperti format tabel pada naskah jurnal: Fold 1=2019, dst)
        fold_years = {i: [y] for i, y in enumerate(years)}
    else:
        target_per_fold = total / n_folds
        fold_years = {i: [] for i in range(n_folds)}
        fold_idx, cum = 0, 0
        for y, c in zip(years, counts):
            if fold_idx < n_folds - 1 and cum > 0 and (cum + c) > target_per_fold * 1.15:
                fold_idx += 1
                cum = 0
            fold_years[fold_idx].append(y)
            cum += c

    year_to_fold = {y: f for f, ys in fold_years.items() for y in ys}
    df["cv_fold"] = df["tahun_tanam"].map(year_to_fold)

    fold_info = {}
    for f, ys in fold_years.items():
        if not ys:
            continue
        ys_sorted = sorted(ys)
        label = str(ys_sorted[0]) if len(ys_sorted) == 1 else f"{ys_sorted[0]}-{ys_sorted[-1]}"
        fold_info[f] = {"years": ys_sorted, "label": label}

    return df, fold_info


def apply_cv_fold_split(df: pd.DataFrame, fold_info, test_fold: int, val_frac_of_train=0.15):
    """Menyiapkan kolom `split` untuk satu iterasi cross-validation:
    - baris dengan cv_fold == test_fold  -> 'test'
    - sisanya displit train/val secara TIME-BASED per blok (menghindari
      leakage), memakai rel_time_index relatif terhadap subset non-test."""
    df = df.copy()
    is_test = df["cv_fold"] == test_fold
    train_pool = df.loc[~is_test].copy()

    train_pool["_rel"] = train_pool.groupby("blok").cumcount()
    train_pool["_n"] = train_pool.groupby("blok")["blok"].transform("count")
    frac = train_pool["_rel"] / (train_pool["_n"] - 1).clip(lower=1)
    train_pool["split"] = np.where(frac <= (1 - val_frac_of_train), "train", "val")

    df["split"] = "test"
    df.loc[train_pool.index, "split"] = train_pool["split"]
    return df


def assign_walkforward_folds(df: pd.DataFrame, n_folds: int = 5, min_year: int = None, max_year: int = None):
    """Menentukan kelompok TAHUN TEST untuk skema walk-forward/expanding
    window: setiap fold menguji satu (atau beberapa) tahun, dan dilatih
    HANYA dari data-data SEBELUM tahun test tsb (bukan dari fold lain
    yang datang belakangan) -- sesuai konteks forecasting yang sebenarnya
    dan konsisten dengan Tabel per-fold pada naskah jurnal (test period
    berjalan maju secara kronologis: 2019, 2020, 2021, ...).

    df TIDAK difilter di sini (beda dengan assign_year_folds) karena data
    tahun-tahun SEBELUM min_year tetap dibutuhkan sebagai training pool.
    Mengembalikan fold_info saja: {fold_idx: {"years": [...], "label": ...}}.
    """
    scope = df.copy()
    if min_year is not None:
        scope = scope[scope["tahun_tanam"] >= min_year]
    if max_year is not None:
        scope = scope[scope["tahun_tanam"] <= max_year]

    year_counts = scope.groupby("tahun_tanam").size().sort_index()
    years = year_counts.index.tolist()
    counts = year_counts.values
    total = counts.sum()

    if len(years) <= n_folds:
        fold_years = {i: [y] for i, y in enumerate(years)}
    else:
        target_per_fold = total / n_folds
        fold_years = {i: [] for i in range(n_folds)}
        fold_idx, cum = 0, 0
        for y, c in zip(years, counts):
            if fold_idx < n_folds - 1 and cum > 0 and (cum + c) > target_per_fold * 1.15:
                fold_idx += 1
                cum = 0
            fold_years[fold_idx].append(y)
            cum += c

    fold_info = {}
    for f, ys in fold_years.items():
        if not ys:
            continue
        ys_sorted = sorted(ys)
        label = str(ys_sorted[0]) if len(ys_sorted) == 1 else f"{ys_sorted[0]}-{ys_sorted[-1]}"
        fold_info[f] = {"years": ys_sorted, "label": label}

    return fold_info


def apply_walkforward_split(df_full: pd.DataFrame, fold_info, test_fold: int, val_frac_of_train=0.15):
    """Train HANYA dari baris dengan tahun_tanam < tahun test fold ini
    (expanding window, memakai seluruh histori sebelum periode test --
    termasuk tahun-tahun di bawah min_year bila ada). Baris dengan tahun
    SESUDAH periode test (belum 'terjadi' relatif ke fold ini) ditandai
    'unused' -> tidak dipakai baik untuk train, val, maupun test pada
    fold ini (menghindari kebocoran informasi masa depan)."""
    df = df_full.copy()
    test_years = fold_info[test_fold]["years"]
    min_test_year = min(test_years)

    is_test = df["tahun_tanam"].isin(test_years)
    is_train_pool = df["tahun_tanam"] < min_test_year

    train_pool = df.loc[is_train_pool].copy()
    train_pool["_rel"] = train_pool.groupby("blok").cumcount()
    train_pool["_n"] = train_pool.groupby("blok")["blok"].transform("count")
    frac = train_pool["_rel"] / (train_pool["_n"] - 1).clip(lower=1)
    train_pool["split"] = np.where(frac <= (1 - val_frac_of_train), "train", "val")

    df["split"] = "unused"
    df.loc[is_test, "split"] = "test"
    df.loc[train_pool.index, "split"] = train_pool["split"]
    return df


def get_feature_matrix(df: pd.DataFrame, use_divisi_onehot=True):
    """Mengembalikan (X, y) untuk model baseline (RF/SVR/XGBoost)."""
    cols = list(NUMERIC_FEATURES)
    if use_divisi_onehot:
        cols += df.attrs.get("divisi_columns", [])
    X = df[cols].astype(float).values
    y = df[TARGET].astype(float).values
    return X, y, cols


def load_and_prepare_raw(csv_path: str, sample_frac: float = 1.0, random_state: int = 42):
    """Sama seperti load_and_prepare() tapi TANPA feature engineering & split
    otomatis -- dipakai oleh cross_validation.py yang perlu mengatur split
    per-fold secara manual (assign_year_folds + apply_cv_fold_split)."""
    df = pd.read_csv(csv_path)

    if sample_frac < 1.0:
        blocks = df["blok"].unique()
        n_keep = max(1, int(len(blocks) * sample_frac))
        rng = np.random.default_rng(random_state)
        keep_blocks = rng.choice(blocks, size=n_keep, replace=False)
        df = df[df["blok"].isin(keep_blocks)].reset_index(drop=True)

    return df


def load_and_prepare(csv_path: str, sample_frac: float = 1.0, random_state: int = 42):
    df = pd.read_csv(csv_path)
    df = engineer_features(df)
    df = time_based_split(df)

    if sample_frac < 1.0:
        # sampling per-blok agar setiap blok tetap punya deret waktu utuh
        blocks = df["blok"].unique()
        n_keep = max(1, int(len(blocks) * sample_frac))
        rng = np.random.default_rng(random_state)
        keep_blocks = rng.choice(blocks, size=n_keep, replace=False)
        df = df[df["blok"].isin(keep_blocks)].reset_index(drop=True)
        # re-run agar rel_time_index & split konsisten pada subset
        df = df.sort_values(["blok", "tahun_tanam", "bulan"]).reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = load_and_prepare("data/dataset_raw.csv")
    print(df["split"].value_counts())
    print(df.head())
