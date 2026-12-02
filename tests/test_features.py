import numpy as np
import pandas as pd
import pytest

from src.data import config as C
from src.data.etl import aggregate_orders
from src.features.build_features import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_history_features, add_time_features,
    build_features, build_preprocessor, check_no_future_leakage, label_available_at,
)


def _orders(rows):
    """rows: (order_id, 'YYYY-MM-DD HH:MM', mode, region, target)."""
    df = pd.DataFrame(rows, columns=[C.OUT_ID, C.OUT_DATE, "shipping_mode", "order_region", C.OUT_TARGET])
    df[C.OUT_DATE] = pd.to_datetime(df[C.OUT_DATE])
    df[C.OUT_SCHEDULED] = df["shipping_mode"].map(C.SCHEDULED_BY_MODE)
    for c in ["market", "payment_type", "customer_segment", "customer_state", "category_name",
              "department_name", "order_country"]:
        df[c] = "x"
    for c in ["total_order_items", "total_order_quantity", "unique_category_count"]:
        df[c] = 1
    df["total_order_value"] = 10.0
    df["total_order_discount"] = 1.0
    df["avg_discount_rate"] = 0.1
    return df


# ---------------------------------------------------------------- waktu
def test_time_features():
    df = add_time_features(_orders([(1, "2017-01-07 13:30", "Same Day", "A", 1),   # Sabtu
                                    (2, "2017-01-09 09:00", "Same Day", "A", 0),   # Senin
                                    (3, "2017-01-09 15:00", "Standard Class", "A", 4)]))
    assert df.order_hour.tolist() == [13, 9, 15]
    assert df.is_weekend.tolist() == [1, 0, 0]
    assert df.is_afternoon.tolist() == [1, 0, 1]
    assert df.same_day_afternoon.tolist() == [1, 0, 0]


# ---------------------------------------------------------------- riwayat
def test_label_available_only_after_shipping():
    df = _orders([(1, "2017-01-01 10:00", "Standard Class", "A", 3)])
    # dikirim 4 Jan, label boleh dipakai mulai awal 5 Jan
    assert label_available_at(df).iloc[0] == pd.Timestamp("2017-01-05")


def test_history_ignores_orders_not_yet_shipped():
    df = _orders([
        (1, "2017-01-01 08:00", "Standard Class", "A", 2),  # tersedia 2017-01-04
        (2, "2017-01-02 08:00", "Standard Class", "A", 6),  # tersedia 2017-01-09
        (3, "2017-01-05 08:00", "Standard Class", "A", 4),  # hanya order 1 yang sudah diketahui
        (4, "2017-01-10 08:00", "Standard Class", "A", 4),  # order 1, 2, 3 sudah diketahui
    ])
    out = add_history_features(df, prior_weight=0).set_index(C.OUT_ID)
    assert np.isnan(out.loc[1, "hist_mean_days_mode_region"])
    assert out.loc[3, "hist_count_mode_region"] == 1
    assert out.loc[3, "hist_mean_days_mode_region"] == pytest.approx(2.0)
    assert out.loc[4, "hist_count_mode_region"] == 3
    assert out.loc[4, "hist_mean_days_mode_region"] == pytest.approx(4.0)
    # late = target > scheduled(4): hanya order 2
    assert out.loc[4, "hist_late_rate_mode_region"] == pytest.approx(1 / 3)


def test_history_is_per_group():
    df = _orders([
        (1, "2017-01-01 08:00", "Standard Class", "A", 2),
        (2, "2017-01-01 09:00", "Standard Class", "B", 6),
        (3, "2017-01-10 08:00", "Standard Class", "A", 4),
    ])
    out = add_history_features(df, prior_weight=0).set_index(C.OUT_ID)
    assert out.loc[3, "hist_count_mode_region"] == 1
    assert out.loc[3, "hist_mean_days_mode_region"] == pytest.approx(2.0)


def test_smoothing_pulls_small_groups_to_global():
    df = _orders([
        (1, "2017-01-01 08:00", "Standard Class", "A", 2),
        (2, "2017-01-01 09:00", "Standard Class", "B", 6),
        (3, "2017-01-10 08:00", "Standard Class", "A", 4),
    ])
    out = add_history_features(df, prior_weight=1).set_index(C.OUT_ID)
    # (2 + 1 * global 4) / (1 + 1) = 3
    assert out.loc[3, "hist_mean_days_mode_region"] == pytest.approx(3.0)


# ---------------------------------------------------------------- leakage
@pytest.fixture
def synthetic_orders():
    rng = np.random.default_rng(7)
    n = 600
    dates = pd.Timestamp("2016-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 365 * 24 * 60, n)), unit="min")
    modes = rng.choice(C.SHIPPING_MODES, n)
    return _orders([(i + 1, d, m, rng.choice(["A", "B", "C"]), int(rng.integers(0, 7)))
                    for i, (d, m) in enumerate(zip(dates.strftime("%Y-%m-%d %H:%M"), modes))])


def test_no_future_leakage(synthetic_orders):
    rep = check_no_future_leakage(synthetic_orders, cutoffs=["2016-04-01", "2016-09-01"])
    assert rep["passed"], rep
    assert rep["point_in_time"]["max_abs_error_vs_reference"] < 1e-9


def test_changing_future_target_does_not_change_past_features(synthetic_orders):
    base = build_features(synthetic_orders).set_index(C.OUT_ID)
    mod = synthetic_orders.copy()
    mod.loc[mod[C.OUT_DATE] >= "2016-07-01", C.OUT_TARGET] = 6
    after = build_features(mod).set_index(C.OUT_ID)
    past = synthetic_orders.loc[synthetic_orders[C.OUT_DATE] < "2016-07-01", C.OUT_ID]
    cols = ["hist_mean_days_mode_region", "hist_late_rate_mode_region"]
    pd.testing.assert_frame_equal(base.loc[past, cols], after.loc[past, cols])


# ---------------------------------------------------------------- preprocessing
@pytest.mark.parametrize("kind", ["linear", "random_forest", "lightgbm"])
def test_preprocessor_runs_and_handles_unseen_category(synthetic_orders, kind):
    f = build_features(synthetic_orders)
    X = f[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    pre = build_preprocessor(kind).fit(X)
    Xt = X.head(5).copy()
    Xt["order_region"] = "Region baru"
    out = pre.transform(Xt)
    assert out.shape[0] == 5 and not np.isnan(out).any()


def test_unknown_model_kind():
    with pytest.raises(ValueError):
        build_preprocessor("svm")


def test_features_from_etl_output(raw_df):
    f = build_features(aggregate_orders(raw_df))
    assert len(f) == 3
    assert set(CATEGORICAL_FEATURES + NUMERIC_FEATURES) <= set(f.columns)
    assert not set(C.FORBIDDEN_COLUMNS) & set(f.columns)
