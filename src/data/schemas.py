"""Skema validasi Pandera untuk batch mentah (item-level) dan hasil ETL (order-level).

Pemakaian:
    result = validate(df, raw_schema(), stage="raw")
    if not result.passed: -> batch dikarantina (lihat etl.quarantine_batch)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

from . import config as C


# ---------------------------------------------------------------- helper checks
def max_missing(frac: float) -> pa.Check:
    # ignore_na=False wajib: default Pandera membuang NaN sebelum check, sehingga rasio missing selalu 0
    return pa.Check(lambda s: s.isna().mean() <= frac, element_wise=False, ignore_na=False,
                    error=f"missing_ratio > {frac:.0%}", name="max_missing")


def _parseable_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format=C.RAW_DATE_FORMAT, errors="coerce").notna() | s.isna()


def _no_forbidden(df: pd.DataFrame) -> bool:
    return not set(C.FORBIDDEN_COLUMNS) & set(df.columns)


def _order_level_consistent(df: pd.DataFrame) -> bool:
    """Target, mode, tanggal, region harus sama untuk semua item dalam satu Order Id."""
    cols = [C.COL_TARGET, C.COL_MODE, C.COL_ORDER_DATE, "Order Region"]
    return bool((df.groupby(C.COL_ORDER_ID)[cols].nunique(dropna=False) <= 1).all().all())


def _scheduled_matches_mode(df: pd.DataFrame, mode_col: str, sched_col: str) -> pd.Series:
    return df[mode_col].map(C.SCHEDULED_BY_MODE) == df[sched_col]


# ---------------------------------------------------------------- schema mentah
def raw_schema() -> pa.DataFrameSchema:
    """Batch CSV mentah. Kolom tambahan diizinkan (strict=False), kolom wajib harus ada."""
    feat = lambda **kw: pa.Column(str, nullable=True, checks=[max_missing(C.MAX_MISSING_FEATURE)], **kw)
    return pa.DataFrameSchema(
        {
            C.COL_ORDER_ID: pa.Column(int, nullable=False, checks=pa.Check.ge(1)),
            C.COL_ITEM_ID: pa.Column(int, nullable=False, unique=True),
            C.COL_ORDER_DATE: pa.Column(str, nullable=False,
                                        checks=pa.Check(_parseable_date, error="order date tidak bisa diparse")),
            C.COL_TARGET: pa.Column(int, nullable=False,
                                    checks=pa.Check.in_range(C.TARGET_MIN, C.TARGET_MAX)),
            C.COL_SCHEDULED: pa.Column(int, nullable=False, checks=pa.Check.isin(list(C.SCHEDULED_BY_MODE.values()))),
            C.COL_MODE: pa.Column(str, nullable=False, checks=pa.Check.isin(C.SHIPPING_MODES)),
            "Order Region": feat(),
            "Order Country": feat(),
            "Market": feat(),
            "Type": feat(),
            "Customer Segment": feat(),
            "Customer State": feat(),
            C.COL_CATEGORY: feat(),
            "Department Name": feat(),
            C.COL_QTY: pa.Column(int, nullable=False, checks=pa.Check.ge(1)),
            C.COL_SALES: pa.Column(float, nullable=False, checks=pa.Check.ge(0)),
            C.COL_DISCOUNT: pa.Column(float, nullable=False, checks=pa.Check.ge(0)),
            C.COL_DISCOUNT_RATE: pa.Column(float, nullable=False, checks=pa.Check.in_range(0, 1)),
        },
        checks=[
            pa.Check(_order_level_consistent, error="nilai level-pesanan berbeda antar item dalam satu Order Id"),
            pa.Check(lambda df: _scheduled_matches_mode(df, C.COL_MODE, C.COL_SCHEDULED),
                     error="Days for shipment (scheduled) tidak sesuai Shipping Mode"),
        ],
        strict=False,
        coerce=False,
        name="raw_batch",
    )


# ---------------------------------------------------------------- schema order-level
def processed_schema() -> pa.DataFrameSchema:
    """Output ETL. strict=True: hanya kolom yang disepakati, kolom terlarang otomatis ditolak."""
    cat = lambda **kw: pa.Column(str, nullable=True, checks=[max_missing(C.MAX_MISSING_FEATURE)], **kw)
    cols = {
        C.OUT_ID: pa.Column(int, nullable=False, unique=True, checks=pa.Check.ge(1)),
        C.OUT_DATE: pa.Column("datetime64[ns]", nullable=False, checks=[
            pa.Check.ge(pd.Timestamp(C.MIN_PLAUSIBLE_DATE)),
            pa.Check(lambda s: s <= pd.Timestamp.now() + pd.Timedelta(days=1), error="tanggal order di masa depan"),
        ]),
        C.OUT_TARGET: pa.Column(int, nullable=False, checks=pa.Check.in_range(C.TARGET_MIN, C.TARGET_MAX)),
        C.OUT_SCHEDULED: pa.Column(int, nullable=False),
        C.OUT_MODE: pa.Column(str, nullable=False, checks=pa.Check.isin(C.SHIPPING_MODES)),
        **{k: cat() for k in C.FIRST_ITEM_CATEGORICALS if k != C.OUT_MODE},
        "total_order_items": pa.Column(int, nullable=False, checks=pa.Check.ge(1)),
        "total_order_quantity": pa.Column(int, nullable=False, checks=pa.Check.ge(1)),
        "total_order_value": pa.Column(float, nullable=False, checks=pa.Check.ge(0)),
        "unique_category_count": pa.Column(int, nullable=False, checks=pa.Check.ge(1)),
        "total_order_discount": pa.Column(float, nullable=False, checks=pa.Check.ge(0)),
        "avg_discount_rate": pa.Column(float, nullable=False, checks=pa.Check.in_range(0, 1)),
    }
    return pa.DataFrameSchema(
        cols,
        checks=[
            pa.Check(_no_forbidden, error=f"kolom terlarang ditemukan: {C.FORBIDDEN_COLUMNS}"),
            pa.Check(lambda df: _scheduled_matches_mode(df, C.OUT_MODE, C.OUT_SCHEDULED),
                     error="scheduled_days tidak sesuai shipping_mode"),
            pa.Check(lambda df: df["unique_category_count"] <= df["total_order_items"],
                     error="unique_category_count > total_order_items"),
        ],
        strict=True,
        ordered=False,
        name="orders_processed",
    )


# ---------------------------------------------------------------- hasil validasi
@dataclass
class ValidationResult:
    stage: str
    passed: bool
    n_rows: int
    n_errors: int = 0
    errors: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def validate(df: pd.DataFrame, schema: pa.DataFrameSchema, stage: str, max_errors: int = 50) -> ValidationResult:
    """Validasi lazy (kumpulkan semua error), kembalikan status lulus/gagal tanpa melempar exception."""
    # kolom terlarang dicek eksplisit agar pesannya jelas walau schema strict juga menolaknya
    try:
        schema.validate(df, lazy=True)
        return ValidationResult(stage=stage, passed=True, n_rows=len(df))
    except SchemaErrors as exc:
        fc = exc.failure_cases
        errs = []
        for _, r in fc.head(max_errors).iterrows():
            errs.append({
                "schema_context": str(r.get("schema_context")),
                "column": None if pd.isna(r.get("column")) else str(r.get("column")),
                "check": str(r.get("check")),
                "failure_case": None if pd.isna(r.get("failure_case")) else str(r.get("failure_case")),
            })
        return ValidationResult(stage=stage, passed=False, n_rows=len(df), n_errors=len(fc), errors=errs)
    except SchemaError as exc:  # pragma: no cover - jaga-jaga untuk error non-lazy
        return ValidationResult(stage=stage, passed=False, n_rows=len(df), n_errors=1,
                                errors=[{"check": "schema", "failure_case": str(exc)}])
