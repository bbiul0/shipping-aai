import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import config as C  # noqa: E402


def _item(order_id, item_id, mode, target, date, cat="Cleats", qty=1, sales=10.0, region="Western Europe"):
    return {
        C.COL_ORDER_ID: order_id, C.COL_ITEM_ID: item_id, C.COL_ORDER_DATE: date,
        C.COL_TARGET: target, C.COL_SCHEDULED: C.SCHEDULED_BY_MODE[mode], C.COL_MODE: mode,
        "Order Region": region, "Order Country": "Francia", "Market": "Europe", "Type": "DEBIT",
        "Customer Segment": "Consumer", "Customer State": "PR", C.COL_CATEGORY: cat,
        "Department Name": "Apparel", C.COL_QTY: qty, C.COL_SALES: sales,
        C.COL_DISCOUNT: round(sales * 0.1, 2), C.COL_DISCOUNT_RATE: 0.1,
        # kolom terlarang & PII ada di data mentah, harus hilang setelah ETL
        "Delivery Status": "Late delivery", "shipping date (DateOrders)": "1/5/2017 10:00",
        "Late_delivery_risk": 1, "Order Status": "COMPLETE",
        "Customer Email": "XXXXXXXXX", "Customer Fname": "Ana", "Customer Id": 99,
    }


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """3 pesanan, 6 item. Order 10 punya 3 item (2 kategori), urutan item sengaja diacak."""
    rows = [
        _item(10, 102, "Standard Class", 5, "1/2/2017 9:15", cat="Fishing", qty=2, sales=50.0),
        _item(10, 101, "Standard Class", 5, "1/2/2017 9:15", cat="Cleats", qty=1, sales=20.0),
        _item(10, 103, "Standard Class", 5, "1/2/2017 9:15", cat="Cleats", qty=3, sales=30.5),
        _item(11, 104, "Same Day", 1, "1/3/2017 14:40", cat="Golf", qty=1, sales=99.99),
        _item(12, 105, "First Class", 2, "1/1/2017 8:00", cat="Cleats", qty=4, sales=12.0),
        _item(12, 106, "First Class", 2, "1/1/2017 8:00", cat="Cleats", qty=1, sales=8.0),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def raw_csv(tmp_path, raw_df) -> Path:
    p = tmp_path / "batch_ok.csv"
    raw_df.to_csv(p, index=False, encoding=C.RAW_ENCODING)
    return p
