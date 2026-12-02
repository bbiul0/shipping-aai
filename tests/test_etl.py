import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.data import config as C
from src.data.etl import aggregate_orders, run
from src.data.schemas import processed_schema, raw_schema, validate


# ---------------------------------------------------------------- transform
def test_aggregate_one_row_per_order(raw_df):
    out = aggregate_orders(raw_df)
    assert len(out) == 3
    assert out[C.OUT_ID].is_unique
    assert list(out.columns) == C.PROCESSED_COLUMNS


def test_aggregate_values(raw_df):
    out = aggregate_orders(raw_df).set_index(C.OUT_ID)
    o10 = out.loc[10]
    assert o10.total_order_items == 3
    assert o10.total_order_quantity == 6
    assert o10.total_order_value == pytest.approx(100.5)
    assert o10.unique_category_count == 2
    assert o10.total_order_discount == pytest.approx(10.05)
    assert o10.avg_discount_rate == pytest.approx(0.1)
    assert o10.category_name == "Cleats"  # item pertama menurut Order Item Id (101), bukan baris pertama file
    assert o10[C.OUT_TARGET] == 5
    assert o10[C.OUT_DATE] == pd.Timestamp("2017-01-02 09:15")


def test_output_sorted_by_time(raw_df):
    out = aggregate_orders(raw_df)
    assert out[C.OUT_DATE].is_monotonic_increasing


def test_no_forbidden_pii_or_id_columns(raw_df):
    out = aggregate_orders(raw_df)
    banned = set(C.FORBIDDEN_COLUMNS) | {"Customer Email", "Customer Fname", "Customer Id"}
    assert not banned & set(out.columns)


# ---------------------------------------------------------------- validasi
def test_valid_batch_passes(raw_df):
    assert validate(raw_df, raw_schema(), "raw").passed
    assert validate(aggregate_orders(raw_df), processed_schema(), "processed").passed


def test_missing_required_column_fails(raw_df):
    res = validate(raw_df.drop(columns=[C.COL_MODE]), raw_schema(), "raw")
    assert not res.passed and res.n_errors >= 1


@pytest.mark.parametrize("bad", [-1, 7, 9])
def test_target_out_of_range_fails(raw_df, bad):
    raw_df.loc[3, C.COL_TARGET] = bad
    assert not validate(raw_df, raw_schema(), "raw").passed


def test_discount_rate_out_of_range_fails(raw_df):
    raw_df.loc[0, C.COL_DISCOUNT_RATE] = 1.5
    assert not validate(raw_df, raw_schema(), "raw").passed


def test_unknown_shipping_mode_fails(raw_df):
    raw_df[C.COL_MODE] = raw_df[C.COL_MODE].astype(object)
    raw_df.loc[3, C.COL_MODE] = "Drone"
    assert not validate(raw_df, raw_schema(), "raw").passed


def test_excessive_missing_fails(raw_df):
    raw_df.loc[raw_df[C.COL_ORDER_ID] == 10, "Customer State"] = None  # 3/6 = 50% > 1%
    res = validate(raw_df, raw_schema(), "raw")
    assert not res.passed
    assert any(e["column"] == "Customer State" and "missing_ratio" in e["check"] for e in res.errors)


def test_small_missing_within_threshold_passes(raw_df):
    big = pd.concat([raw_df.assign(**{C.COL_ORDER_ID: raw_df[C.COL_ORDER_ID] + 100 * k,
                                      C.COL_ITEM_ID: raw_df[C.COL_ITEM_ID] + 1000 * k}) for k in range(200)],
                    ignore_index=True)  # 1.200 baris
    big.loc[0, "Customer State"] = None  # 1/1200 < 1%
    assert validate(big, raw_schema(), "raw").passed


def test_inconsistent_order_level_values_fail(raw_df):
    raw_df.loc[0, C.COL_TARGET] = 3  # item lain di order 10 bernilai 5
    assert not validate(raw_df, raw_schema(), "raw").passed


def test_scheduled_mismatch_fails(raw_df):
    raw_df.loc[3, C.COL_SCHEDULED] = 4  # Same Day seharusnya 0
    assert not validate(raw_df, raw_schema(), "raw").passed


def test_duplicate_order_id_fails_processed(raw_df):
    out = aggregate_orders(raw_df)
    dup = pd.concat([out, out.iloc[[0]]], ignore_index=True)
    assert not validate(dup, processed_schema(), "processed").passed


def test_forbidden_column_fails_processed(raw_df):
    out = aggregate_orders(raw_df)
    out["Delivery Status"] = "Late delivery"
    assert not validate(out, processed_schema(), "processed").passed


# ---------------------------------------------------------------- end-to-end + karantina
def test_run_good_batch_writes_parquet(raw_csv, tmp_path):
    s = run(raw_csv, tmp_path / "processed", tmp_path / "quarantine")
    assert s["status"] == "passed"
    assert Path(s["output"]).exists()
    assert pd.read_parquet(s["output"]).shape[0] == 3
    assert not (tmp_path / "quarantine").exists()


def test_run_bad_batch_is_quarantined(raw_df, tmp_path):
    bad = tmp_path / "batch_bad.csv"
    raw_df.drop(columns=[C.COL_TARGET]).to_csv(bad, index=False, encoding=C.RAW_ENCODING)
    s = run(bad, tmp_path / "processed", tmp_path / "quarantine")
    assert s["status"] == "quarantined" and s["stage"] == "raw"
    q = Path(s["quarantine_path"])
    assert q.exists() and bad.exists()  # file asli tidak dihapus
    reason = json.loads(q.with_suffix(q.suffix + ".reason.json").read_text())
    assert reason["results"][0]["passed"] is False
    assert not (tmp_path / "processed" / "orders.parquet").exists()


def test_run_unreadable_file_is_quarantined(tmp_path):
    bad = tmp_path / "broken.csv"
    bad.write_bytes(b"")
    s = run(bad, tmp_path / "processed", tmp_path / "quarantine")
    assert s["status"] == "quarantined" and s["stage"] == "read"


# ---------------------------------------------------------------- smoke test data asli (opsional)
REAL = os.environ.get("DATACO_CSV")


@pytest.mark.skipif(not REAL, reason="set DATACO_CSV=path/ke/DataCoSupplyChainDataset.csv untuk menjalankan")
def test_real_dataset(tmp_path):
    s = run(REAL, tmp_path / "processed", tmp_path / "quarantine")
    assert s["status"] == "passed"
    assert s["n_raw_rows"] == 180519
    assert s["n_orders"] == 65752
