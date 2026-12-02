"""T3: Feature engineering untuk dataset order-level.

Input : data/processed/orders.parquet (output ETL T2)
Output: data/processed/features.parquet + fungsi build_preprocessor() untuk tiap model.

Prinsip anti-leakage
--------------------
Fitur riwayat (rata-rata hari realisasi & tingkat telat per Shipping Mode x Order Region) hanya
memakai pesanan lama yang LABEL-nya sudah diketahui saat pesanan baru dibuat.
Label pesanan lama baru diketahui setelah barang dikirim, yaitu
    available_at = tanggal(order) + days_for_shipping_real + 1 hari  (awal hari setelah tanggal kirim)
Jadi pesanan kemarin yang belum dikirim TIDAK ikut dihitung. Ini lebih ketat dari sekadar shift(1).

CLI:
    python -m src.features.build_features --input data/processed/orders.parquet \
        --output data/processed/features.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data import config as C

# ---------------------------------------------------------------- daftar fitur
HISTORY_KEYS = ["shipping_mode", "order_region"]
HISTORY_PRIOR_WEIGHT = 20  # smoothing: grup dengan riwayat sedikit ditarik ke rata-rata global

CATEGORICAL_FEATURES = [
    "shipping_mode", "order_region", "market", "payment_type", "customer_segment",
    "category_name", "department_name", "order_country",
]
NUMERIC_FEATURES = [
    "order_hour", "order_dayofweek", "order_month", "is_weekend", "is_afternoon",
    "same_day_afternoon",
    "total_order_items", "total_order_quantity", "total_order_value", "unique_category_count",
    "total_order_discount", "avg_discount_rate",
    "hist_mean_days_mode_region", "hist_late_rate_mode_region", "hist_count_mode_region",
]
# Disimpan di parquet tapi tidak dipakai default (alasan di laporan EDA)
EXCLUDED_BY_DEFAULT = {
    "customer_state": "lokasi customer, bukan tujuan kirim (proposal: berisiko)",
    "scheduled_days": "fungsi 1-ke-1 dari shipping_mode, redundan",
}
TARGET = C.OUT_TARGET
ID_COLS = [C.OUT_ID, C.OUT_DATE]


# ---------------------------------------------------------------- fitur waktu
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out[C.OUT_DATE]
    out["order_hour"] = d.dt.hour
    out["order_dayofweek"] = d.dt.dayofweek
    out["order_month"] = d.dt.month
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    out["is_afternoon"] = (d.dt.hour >= 12).astype(int)
    # interaksi eksplisit agar Linear Regression bisa menangkap aturan Same Day (jam >= 12 -> 1 hari)
    out["same_day_afternoon"] = ((out["shipping_mode"] == "Same Day") & (d.dt.hour >= 12)).astype(int)
    return out


# ---------------------------------------------------------------- fitur riwayat
def label_available_at(df: pd.DataFrame) -> pd.Series:
    """Waktu paling awal label (hari kirim) sebuah pesanan boleh dipakai."""
    return df[C.OUT_DATE].dt.normalize() + pd.to_timedelta(df[TARGET] + 1, unit="D")


def _history_stats(df: pd.DataFrame, keys: list[str], value_cols: list[str]) -> pd.DataFrame:
    """Untuk tiap pesanan: jumlah & total value_cols dari pesanan lain di grup yang sama
    yang labelnya sudah tersedia (available_at <= order_date pesanan ini).

    Implementasi O(n log n) per grup: kumulatif atas urutan available_at + searchsorted.
    """
    avail = label_available_at(df)
    res = pd.DataFrame(index=df.index, columns=["n", *value_cols], dtype="float64")
    groups = df.groupby(keys, sort=False).groups if keys else {None: df.index}
    for _, idx in groups.items():
        g_av = avail.loc[idx].to_numpy()
        order = np.argsort(g_av, kind="stable")
        av_sorted = g_av[order]
        vals = df.loc[idx, value_cols].to_numpy(dtype="float64")[order]
        cums = np.vstack([np.zeros((1, len(value_cols))), np.cumsum(vals, axis=0)])
        q = df.loc[idx, C.OUT_DATE].to_numpy()
        k = np.searchsorted(av_sorted, q, side="right")  # banyak label tersedia sampai waktu q
        res.loc[idx, "n"] = k
        res.loc[idx, value_cols] = cums[k]
    return res


def add_history_features(df: pd.DataFrame, keys: list[str] | None = None,
                         prior_weight: float = HISTORY_PRIOR_WEIGHT) -> pd.DataFrame:
    keys = keys or HISTORY_KEYS
    out = df.copy()
    out["_late"] = (out[TARGET] > out[C.OUT_SCHEDULED]).astype(float)
    vals = [TARGET, "_late"]

    glob = _history_stats(out, [], vals)          # prior global, juga hanya dari label yang tersedia
    grp = _history_stats(out, keys, vals)

    with np.errstate(invalid="ignore", divide="ignore"):
        g_mean = glob[TARGET] / glob["n"]
        g_late = glob["_late"] / glob["n"]
        m = prior_weight
        out["hist_mean_days_mode_region"] = (grp[TARGET] + m * g_mean) / (grp["n"] + m)
        out["hist_late_rate_mode_region"] = (grp["_late"] + m * g_late) / (grp["n"] + m)
    out["hist_count_mode_region"] = grp["n"].astype(int)
    # minggu pertama data: belum ada label sama sekali -> NaN, ditangani imputer di pipeline
    return out.drop(columns="_late")


# ---------------------------------------------------------------- orkestrasi
def build_features(orders: pd.DataFrame) -> pd.DataFrame:
    df = orders.sort_values([C.OUT_DATE, C.OUT_ID], kind="stable").reset_index(drop=True)
    df = add_time_features(df)
    df = add_history_features(df)
    keep = ID_COLS + [TARGET, C.OUT_SCHEDULED, "customer_state"] + CATEGORICAL_FEATURES + NUMERIC_FEATURES
    return df[keep]


def check_no_future_leakage(orders: pd.DataFrame, cutoffs: list[str] | None = None,
                            atol: float = 1e-9) -> dict:
    """Bukti tidak ada leakage: fitur pesanan sebelum cutoff harus identik walau
    (a) semua data sesudah cutoff dihapus, dan (b) target data sesudah cutoff diacak.
    """
    cutoffs = cutoffs or ["2015-06-01", "2016-03-15", "2017-01-01", "2017-10-01"]
    full = build_features(orders).set_index(C.OUT_ID)
    cols = ["hist_mean_days_mode_region", "hist_late_rate_mode_region", "hist_count_mode_region"]
    rng = np.random.default_rng(0)
    report = []
    for c in cutoffs:
        ts = pd.Timestamp(c)
        past_ids = orders.loc[orders[C.OUT_DATE] < ts, C.OUT_ID]
        # (a) masa depan dihapus
        trunc = build_features(orders[orders[C.OUT_DATE] < ts]).set_index(C.OUT_ID)
        # (b) target masa depan diacak (nilai 0..6)
        shuffled = orders.copy()
        fut = shuffled[C.OUT_DATE] >= ts
        shuffled.loc[fut, TARGET] = rng.integers(0, 7, fut.sum())
        shuf = build_features(shuffled).set_index(C.OUT_ID)

        a = full.loc[past_ids, cols]
        ok_trunc = np.allclose(a, trunc.loc[past_ids, cols], atol=atol, equal_nan=True)
        ok_shuf = np.allclose(a, shuf.loc[past_ids, cols], atol=atol, equal_nan=True)
        report.append({"cutoff": c, "n_past_orders": int(len(past_ids)),
                       "identical_when_future_removed": bool(ok_trunc),
                       "identical_when_future_target_shuffled": bool(ok_shuf)})
    pit = point_in_time_check(orders, full.reset_index())
    return {"passed": pit["passed"] and all(r["identical_when_future_removed"] and
                                            r["identical_when_future_target_shuffled"] for r in report),
            "checks": report, "point_in_time": pit}


def point_in_time_check(orders: pd.DataFrame, feats: pd.DataFrame, n_sample: int = 400,
                        seed: int = 1) -> dict:
    """Referensi brute-force: untuk sampel pesanan, hitung ulang rata-rata riwayat HANYA dari
    pesanan yang labelnya sudah diketahui saat itu, lalu bandingkan dengan fitur.

    Kontrol negatif: versi naif (semua pesanan dengan order_date lebih awal, seperti shift(1))
    dihitung juga untuk menunjukkan bahwa versi naif memakai label yang belum diketahui.
    """
    o = orders.copy()
    o["_avail"] = label_available_at(o)
    o["_late"] = (o[TARGET] > o[C.OUT_SCHEDULED]).astype(float)
    f = feats.set_index(C.OUT_ID)
    sample = o.sample(min(n_sample, len(o)), random_state=seed)
    max_err, naive_diff, used_unknown = 0.0, 0, 0
    m = HISTORY_PRIOR_WEIGHT
    for _, r in sample.iterrows():
        t = r[C.OUT_DATE]
        known = o[o["_avail"] <= t]
        if known.empty:
            continue
        gm, gl = known[TARGET].mean(), known["_late"].mean()
        grp = known[(known.shipping_mode == r.shipping_mode) & (known.order_region == r.order_region)]
        ref = (grp[TARGET].sum() + m * gm) / (len(grp) + m)
        max_err = max(max_err, abs(ref - f.loc[r[C.OUT_ID], "hist_mean_days_mode_region"]))
        # versi naif
        naive = o[(o[C.OUT_DATE] < t) & (o.shipping_mode == r.shipping_mode) & (o.order_region == r.order_region)]
        unknown = naive[naive["_avail"] > t]
        used_unknown += len(unknown) > 0
        naive_diff += len(naive) != len(grp)
    return {"n_checked": int(len(sample)), "max_abs_error_vs_reference": float(max_err),
            "passed": bool(max_err < 1e-9),
            "naive_shift_uses_unknown_labels_in_pct_of_orders": round(100 * used_unknown / len(sample), 1)}


# ---------------------------------------------------------------- preprocessing per model
def build_preprocessor(model_kind: str) -> ColumnTransformer:
    """model_kind: 'linear' | 'random_forest' | 'lightgbm'.

    - linear       : one-hot (kategori jarang < 1% digabung), imputasi median + StandardScaler.
    - random_forest: ordinal encoding (pohon tidak butuh one-hot / scaling), imputasi median.
    - lightgbm     : ordinal encoding; berikan indeks kategorikal ke LGBMRegressor via
                     categorical_feature=categorical_indices() agar diperlakukan sebagai kategori.
    """
    if model_kind == "linear":
        cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    elif model_kind in ("random_forest", "lightgbm"):
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                             encoded_missing_value=-1, dtype=np.float64)
        num = SimpleImputer(strategy="median")
    else:
        raise ValueError(f"model_kind tidak dikenal: {model_kind}")
    return ColumnTransformer([("cat", cat, CATEGORICAL_FEATURES), ("num", num, NUMERIC_FEATURES)],
                             remainder="drop", verbose_feature_names_out=False)


def categorical_indices() -> list[int]:
    """Indeks kolom kategorikal setelah build_preprocessor('lightgbm') (kategori diletakkan di depan)."""
    return list(range(len(CATEGORICAL_FEATURES)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Feature engineering order-level")
    p.add_argument("--input", default="data/processed/orders.parquet")
    p.add_argument("--output", default="data/processed/features.parquet")
    p.add_argument("--leakage-check", action="store_true", help="jalankan tes leakage dan simpan laporannya")
    a = p.parse_args(argv)
    orders = pd.read_parquet(a.input)
    feats = build_features(orders)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(a.output, index=False)
    summary = {"output": a.output, "n_rows": len(feats), "n_categorical": len(CATEGORICAL_FEATURES),
               "n_numeric": len(NUMERIC_FEATURES),
               "missing_history_rows": int(feats["hist_mean_days_mode_region"].isna().sum())}
    if a.leakage_check:
        summary["leakage_check"] = check_no_future_leakage(orders)
        Path(a.output).with_suffix(".leakage.json").write_text(json.dumps(summary["leakage_check"], indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("leakage_check", {"passed": True})["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
