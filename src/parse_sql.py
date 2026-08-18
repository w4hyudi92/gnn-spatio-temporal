"""
parse_sql.py
-------------
Mem-parsing dump SQL (`spasiotemporal.sql`, tabel `datasetsawit`) menjadi
file CSV mentah yang siap diproses lebih lanjut.

Dataset berisi observasi bulanan per blok kebun sawit dengan kolom:
    id, umur_pohon, blok, divisi, luas_ha, jumlah_pohon, tahun_tanam,
    tenaga_kerja_orang, suhu, curah_hujan, frekuensi_pemupukan_per_bulan,
    bulan, tbs_ton

Jalankan:
    python src/parse_sql.py --sql data/spasiotemporal.sql --out data/dataset_raw.csv
"""
import argparse
import re
import pandas as pd

COLUMNS = [
    "id", "umur_pohon", "blok", "divisi", "luas_ha", "jumlah_pohon",
    "tahun_tanam", "tenaga_kerja_orang", "suhu", "curah_hujan",
    "frekuensi_pemupukan_per_bulan", "bulan", "tbs_ton",
]

ROW_PATTERN = re.compile(
    r"\((\d+),(\d+),'([^']*)','([^']*)',([\d.]+),(\d+),(\d+),(\d+),(\d+),"
    r"(\d+),(\d+),(\d+),(NULL|[\d.]+)\)"
)


def parse_sql_dump(sql_path: str) -> pd.DataFrame:
    with open(sql_path, "r", encoding="latin1") as f:
        content = f.read()

    matches = ROW_PATTERN.findall(content)
    if not matches:
        raise ValueError("Tidak ada baris data yang berhasil di-parse dari file SQL.")

    df = pd.DataFrame(matches, columns=COLUMNS)

    int_cols = ["id", "umur_pohon", "jumlah_pohon", "tahun_tanam",
                "tenaga_kerja_orang", "suhu", "curah_hujan",
                "frekuensi_pemupukan_per_bulan", "bulan"]
    for c in int_cols:
        df[c] = df[c].astype(int)

    df["luas_ha"] = df["luas_ha"].astype(float)
    df["tbs_ton"] = pd.to_numeric(df["tbs_ton"], errors="coerce")

    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", default="data/spasiotemporal.sql")
    ap.add_argument("--out", default="data/dataset_raw.csv")
    args = ap.parse_args()

    df = parse_sql_dump(args.sql)
    df.to_csv(args.out, index=False)
    print(f"Selesai. {len(df):,} baris disimpan ke {args.out}")
