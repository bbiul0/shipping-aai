"""T2: ETL DataCo item-level -> order-level + validasi Pandera + karantina.

CLI:
    python -m src.data.etl --input data/raw/DataCoSupplyChainDataset.csv \
        --processed data/processed --quarantine data/quarantine

Exit code: 0 = lulus & parquet ditulis, 2 = batch dikarantina.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config as C
from .schemas import ValidationResult, processed_schema, raw_schema, validate


# ---------------------------------------------------------------- extract
def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding=C.RAW_ENCODING)


# ---------------------------------------------------------------- transform
def aggregate_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Agregasi item -> pesanan. Hanya kolom yang tersedia saat order dibuat yang dibawa.

    - Kategorikal: nilai item pertama (urut Order Item Id).
    - Numerik: Total Order Items, Total Order Quantity, Total Order Value, Unique Category Count,
      Total Order Discount, Avg Discount Rate.
    - Kolom terlarang, PII, ID, konstan tidak pernah disalin ke output (whitelist, bukan blacklist).
    """
    df = raw[C.RAW_REQUIRED_COLUMNS].copy()
    df["_order_dt"] = pd.to_datetime(df[C.COL_ORDER_DATE], format=C.RAW_DATE_FORMAT, errors="raise")
    df = df.sort_values([C.COL_ORDER_ID, C.COL_ITEM_ID], kind="stable")

    agg = {
        C.OUT_DATE: ("_order_dt", "first"),
        C.OUT_TARGET: (C.COL_TARGET, "first"),
        C.OUT_SCHEDULED: (C.COL_SCHEDULED, "first"),
        **{out: (src, "first") for out, src in C.FIRST_ITEM_CATEGORICALS.items()},
        "total_order_items": (C.COL_ITEM_ID, "count"),
        "total_order_quantity": (C.COL_QTY, "sum"),
        "total_order_value": (C.COL_SALES, "sum"),
        "unique_category_count": (C.COL_CATEGORY, "nunique"),
        "total_order_discount": (C.COL_DISCOUNT, "sum"),
        "avg_discount_rate": (C.COL_DISCOUNT_RATE, "mean"),
    }
    out = df.groupby(C.COL_ORDER_ID, sort=True).agg(**agg).reset_index()
    out = out.rename(columns={C.COL_ORDER_ID: C.OUT_ID})

    out[C.OUT_DATE] = out[C.OUT_DATE].astype("datetime64[ns]")
    for c in [C.OUT_ID, C.OUT_TARGET, C.OUT_SCHEDULED, "total_order_items",
              "total_order_quantity", "unique_category_count"]:
        out[c] = out[c].astype("int64")
    out["total_order_value"] = out["total_order_value"].astype("float64").round(2)
    out["total_order_discount"] = out["total_order_discount"].astype("float64").round(2)
    out["avg_discount_rate"] = out["avg_discount_rate"].astype("float64").round(4)
    for c in C.FIRST_ITEM_CATEGORICALS:
        out[c] = out[c].astype("str")  # NaN tetap NaN di pandas >= 3 (dtype str)

    out = out.sort_values([C.OUT_DATE, C.OUT_ID], kind="stable").reset_index(drop=True)
    return out[C.PROCESSED_COLUMNS]


# ---------------------------------------------------------------- karantina
def quarantine_batch(src: str | Path, quarantine_dir: str | Path, results: list[ValidationResult]) -> Path:
    """Salin batch gagal ke folder karantina + file alasan (JSON). File asli tidak diubah."""
    src, qdir = Path(src), Path(quarantine_dir)
    qdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    dst = qdir / f"{stamp}__{src.name}"
    shutil.copy2(src, dst)
    reason = {
        "source": str(src), "quarantined_as": str(dst), "timestamp": stamp,
        "results": [r.to_dict() for r in results],
    }
    dst.with_suffix(dst.suffix + ".reason.json").write_text(json.dumps(reason, indent=2, ensure_ascii=False))
    return dst


# ---------------------------------------------------------------- orkestrasi
def run(input_path: str | Path, processed_dir: str | Path, quarantine_dir: str | Path,
        output_name: str = "orders.parquet") -> dict:
    """Extract -> validasi mentah -> transform -> validasi hasil -> load (atau karantina)."""
    input_path, processed_dir = Path(input_path), Path(processed_dir)
    results: list[ValidationResult] = []

    try:
        raw = load_raw(input_path)
    except Exception as exc:  # file rusak / encoding salah
        r = ValidationResult(stage="read", passed=False, n_rows=0, n_errors=1,
                             errors=[{"check": "read_csv", "failure_case": repr(exc)}])
        q = quarantine_batch(input_path, quarantine_dir, [r])
        return {"status": "quarantined", "stage": "read", "quarantine_path": str(q), "results": [r.to_dict()]}

    r_raw = validate(raw, raw_schema(), stage="raw")
    results.append(r_raw)
    if not r_raw.passed:
        q = quarantine_batch(input_path, quarantine_dir, results)
        return {"status": "quarantined", "stage": "raw", "quarantine_path": str(q),
                "results": [r.to_dict() for r in results]}

    orders = aggregate_orders(raw)
    r_proc = validate(orders, processed_schema(), stage="processed")
    results.append(r_proc)
    if not r_proc.passed:
        q = quarantine_batch(input_path, quarantine_dir, results)
        return {"status": "quarantined", "stage": "processed", "quarantine_path": str(q),
                "results": [r.to_dict() for r in results]}

    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / output_name
    orders.to_parquet(out_path, index=False)
    summary = {
        "status": "passed", "output": str(out_path),
        "n_raw_rows": len(raw), "n_orders": len(orders),
        "date_min": str(orders[C.OUT_DATE].min()), "date_max": str(orders[C.OUT_DATE].max()),
        "results": [r.to_dict() for r in results],
    }
    (processed_dir / (Path(output_name).stem + ".validation.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ETL DataCo -> order-level parquet")
    p.add_argument("--input", required=True)
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--quarantine", default="data/quarantine")
    p.add_argument("--output-name", default="orders.parquet")
    a = p.parse_args(argv)
    summary = run(a.input, a.processed, a.quarantine, a.output_name)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    if summary["status"] != "passed":
        for r in summary["results"]:
            if not r["passed"]:
                print(f"[{r['stage']}] {r['n_errors']} error, contoh: {r['errors'][:3]}", file=sys.stderr)
    return 0 if summary["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
