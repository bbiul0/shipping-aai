# Bagian Data (Tiffany): T1 EDA, T2 ETL & Validasi, T3 Feature Engineering

## Struktur
```
scripts/eda.py              # T1: EDA, menghasilkan tabel kolom, uji sinyal, grafik
reports/eda/                # output EDA (CSV, JSON, figures/*.png)
src/data/config.py          # daftar kolom wajib, kolom terlarang, ambang kualitas
src/data/schemas.py         # skema Pandera raw (item-level) & processed (order-level)
src/data/etl.py             # ETL + karantina (CLI)
src/features/build_features.py  # T3: fitur waktu, fitur riwayat anti-leakage, preprocessor per model
tests/                      # pytest (33 test)
data/raw/                   # taruh DataCoSupplyChainDataset.csv di sini (tidak di-commit)
data/processed/             # orders.parquet, features.parquet = serah-terima ke Jason (ML)
data/quarantine/            # batch gagal + <file>.reason.json
```

## Menjalankan
```bash
pip install -r requirements.txt

# T1 EDA
python scripts/eda.py data/raw/DataCoSupplyChainDataset.csv reports/eda

# T2 ETL (exit 0 = lulus, 2 = dikarantina)
python -m src.data.etl --input data/raw/DataCoSupplyChainDataset.csv \
    --processed data/processed --quarantine data/quarantine

# T3 Feature engineering (+ tes leakage, exit 1 jika gagal)
python -m src.features.build_features --input data/processed/orders.parquet \
    --output data/processed/features.parquet --leakage-check

# Test (smoke test data asli aktif jika DATACO_CSV di-set)
DATACO_CSV=data/raw/DataCoSupplyChainDataset.csv pytest -v tests
```

## Kontrak output `data/processed/orders.parquet`
1 baris = 1 pesanan (65.752 baris), urut `order_date`.

| Kolom | Tipe | Catatan |
|---|---|---|
| order_id | int | unik |
| order_date | datetime | dasar split waktu & fitur jam/hari/bulan |
| days_for_shipping_real | int 0-6 | **target** |
| scheduled_days | int | turunan Shipping Mode; **bukan fitur**, hanya pembanding |
| shipping_mode, order_region, order_country, market, payment_type, customer_segment, customer_state, category_name, department_name | str | dari item pertama (urut Order Item Id) |
| total_order_items, total_order_quantity, unique_category_count | int | agregat |
| total_order_value | float | jumlah `Sales` |
| total_order_discount, avg_discount_rate | float | jumlah diskon, rata-rata rate diskon |

Kolom terlarang (Delivery Status, shipping date, Late_delivery_risk, Order Status) tidak pernah disalin: ETL memakai whitelist, dan skema processed `strict=True` menolak kolom di luar kontrak.

## Aturan validasi
- **Raw:** kolom wajib ada; target 0-6; Shipping Mode dalam 4 nilai; scheduled cocok dengan mode; Order Item Id unik; tanggal bisa diparse; quantity >= 1, sales >= 0; missing fitur <= 1%; nilai level-pesanan konsisten antar item.
- **Processed:** Order Id unik; tanggal tidak di masa depan; tidak ada kolom terlarang; unique_category_count <= total_order_items.
- Gagal di tahap mana pun -> salinan file ke `data/quarantine/` + `reason.json`, parquet tidak ditulis.

## T3: Pemakaian oleh ML Lead
```python
from sklearn.pipeline import Pipeline
from src.features.build_features import build_preprocessor, categorical_indices, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
f = pd.read_parquet("data/processed/features.parquet")   # sudah urut waktu
X, y = f[CATEGORICAL_FEATURES + NUMERIC_FEATURES], f[TARGET]
pipe = Pipeline([("prep", build_preprocessor("lightgbm")), ("model", LGBMRegressor())])
pipe.fit(X_train, y_train, model__categorical_feature=categorical_indices())
```
- `linear`: one-hot (kategori < 1% digabung) + imputasi + scaling. `random_forest`/`lightgbm`: ordinal encoding + imputasi.
- Fitur riwayat (`hist_*`) per Shipping Mode x Order Region hanya memakai pesanan yang **sudah dikirim** saat pesanan baru dibuat
  (`available_at = tanggal order + hari kirim + 1 hari`), dengan smoothing ke rata-rata global (bobot 20).
- 171 pesanan pertama (minggu pertama data) belum punya riwayat -> NaN, diisi imputer.
- Tidak dipakai default: `customer_state` (bukan lokasi tujuan), `scheduled_days` (redundan dengan mode).
