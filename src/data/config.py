"""Konstanta bersama untuk ETL dan validasi (satu sumber kebenaran).

Keputusan kolom diambil dari hasil EDA (T1): lihat eda_column_table.csv.
"""

# ---- nama kolom mentah (CSV DataCo, encoding latin-1)
RAW_ENCODING = "latin-1"
RAW_DATE_FORMAT = "%m/%d/%Y %H:%M"

COL_ORDER_ID = "Order Id"
COL_ITEM_ID = "Order Item Id"
COL_ORDER_DATE = "order date (DateOrders)"
COL_TARGET = "Days for shipping (real)"
COL_SCHEDULED = "Days for shipment (scheduled)"
COL_MODE = "Shipping Mode"
COL_QTY = "Order Item Quantity"
COL_SALES = "Sales"
COL_CATEGORY = "Category Name"
COL_DISCOUNT = "Order Item Discount"
COL_DISCOUNT_RATE = "Order Item Discount Rate"

# Kolom mentah yang WAJIB ada agar ETL bisa jalan (selain itu boleh ada/tidak).
RAW_REQUIRED_COLUMNS = [
    COL_ORDER_ID, COL_ITEM_ID, COL_ORDER_DATE, COL_TARGET, COL_SCHEDULED, COL_MODE,
    "Order Region", "Order Country", "Market", "Type", "Customer Segment", "Customer State",
    COL_CATEGORY, "Department Name", COL_QTY, COL_SALES, COL_DISCOUNT, COL_DISCOUNT_RATE,
]

# Kolom terlarang: tidak boleh ada di data yang masuk ke training (leakage).
FORBIDDEN_COLUMNS = [
    "Delivery Status", "shipping date (DateOrders)", "Late_delivery_risk", "Order Status",
]

# ---- skema level pesanan (output ETL)
# (nama output, kolom sumber, cara agregasi)
SHIPPING_MODES = ["Same Day", "First Class", "Second Class", "Standard Class"]
SCHEDULED_BY_MODE = {"Same Day": 0, "First Class": 1, "Second Class": 2, "Standard Class": 4}

TARGET_MIN, TARGET_MAX = 0, 6

OUT_ID = "order_id"
OUT_DATE = "order_date"
OUT_TARGET = "days_for_shipping_real"
OUT_SCHEDULED = "scheduled_days"  # bukan fitur; hanya pembanding di API/laporan
OUT_MODE = "shipping_mode"

# kategorikal diambil dari item pertama (urut Order Item Id)
FIRST_ITEM_CATEGORICALS = {
    "shipping_mode": COL_MODE,
    "order_region": "Order Region",
    "order_country": "Order Country",
    "market": "Market",
    "payment_type": "Type",
    "customer_segment": "Customer Segment",
    "customer_state": "Customer State",
    "category_name": COL_CATEGORY,
    "department_name": "Department Name",
}

PROCESSED_COLUMNS = [
    OUT_ID, OUT_DATE, OUT_TARGET, OUT_SCHEDULED,
    *FIRST_ITEM_CATEGORICALS.keys(),
    "total_order_items", "total_order_quantity", "total_order_value", "unique_category_count",
    "total_order_discount", "avg_discount_rate",
]

# ---- ambang kualitas
MAX_MISSING_FEATURE = 0.01   # maks 1% nilai kosong untuk kolom fitur
MAX_MISSING_CRITICAL = 0.0   # id, tanggal, target, mode: tidak boleh kosong
MIN_PLAUSIBLE_DATE = "2000-01-01"
