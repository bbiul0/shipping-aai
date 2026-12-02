"""T1: EDA DataCo Smart Supply Chain.

Jalankan: python3 -I eda.py <csv_path> <out_dir>
Output: figures/*.png, eda_column_table.csv, eda_results.json
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

CSV = Path(sys.argv[1])
OUT = Path(sys.argv[2])
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

T = "Days for shipping (real)"
S = "Days for shipment (scheduled)"
MODE = "Shipping Mode"
BLUE, ORANGE, TXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

res = {}

# ---------------------------------------------------------------- load
df = pd.read_csv(CSV, encoding="latin-1")
df["order_dt"] = pd.to_datetime(df["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
df["ship_dt"] = pd.to_datetime(df["shipping date (DateOrders)"], format="%m/%d/%Y %H:%M")

res["shape"] = list(df.shape)
res["n_orders"] = int(df["Order Id"].nunique())
res["n_dup_rows"] = int(df.duplicated().sum())
res["date_min"] = str(df.order_dt.min())
res["date_max"] = str(df.order_dt.max())
res["items_per_order"] = df.groupby("Order Id").size().describe().round(3).to_dict()

# ---------------------------------------------------------------- integritas
g = df.groupby("Order Id")
res["orders_multi_target"] = int((g[T].nunique() > 1).sum())
res["orders_multi_mode"] = int((g[MODE].nunique() > 1).sum())
res["orders_multi_orderdate"] = int((g["order_dt"].nunique() > 1).sum())
res["orders_multi_region"] = int((g["Order Region"].nunique() > 1).sum())
res["orders_multi_category"] = int((g["Category Name"].nunique() > 1).sum())
res["target_equals_calendar_day_diff"] = float(
    ((df.ship_dt.dt.normalize() - df.order_dt.dt.normalize()).dt.days == df[T]).mean())
res["late_risk_equals_real_gt_sched"] = float(((df[T] > df[S]).astype(int) == df["Late_delivery_risk"]).mean())

# scheduled = fungsi deterministik Shipping Mode
sched_map = df.groupby(MODE)[S].agg(["min", "max", "nunique"])
res["scheduled_per_mode"] = {k: int(v["min"]) for k, v in sched_map.iterrows()}
res["scheduled_deterministic"] = bool((sched_map["nunique"] == 1).all())

# ---------------------------------------------------------------- order-level frame
od = (df.sort_values("Order Item Id").groupby("Order Id").agg(
    order_dt=("order_dt", "first"), target=(T, "first"), scheduled=(S, "first"),
    mode=(MODE, "first"), region=("Order Region", "first"), market=("Market", "first"),
    country=("Order Country", "first"), type=("Type", "first"),
    segment=("Customer Segment", "first"), cust_state=("Customer State", "first"),
    category=("Category Name", "first"), department=("Department Name", "first"),
    total_items=("Order Item Id", "count"), total_qty=("Order Item Quantity", "sum"),
    total_value=("Sales", "sum"), n_cat=("Category Name", "nunique"),
).reset_index())
od["hour"] = od.order_dt.dt.hour
od["dow"] = od.order_dt.dt.dayofweek
od["month"] = od.order_dt.dt.month
od["year"] = od.order_dt.dt.year
od["is_weekend"] = (od.dow >= 5).astype(int)
res["n_order_level"] = len(od)

# ---------------------------------------------------------------- target
res["target_dist_items"] = df[T].value_counts().sort_index().to_dict()
res["target_dist_orders"] = od.target.value_counts().sort_index().to_dict()
res["target_mean_std"] = [float(od.target.mean()), float(od.target.std())]
res["mode_dist_orders"] = od["mode"].value_counts().to_dict()
per_mode = od.groupby("mode").target.agg(["count", "mean", "std", "min", "max"]).round(3)
res["target_per_mode"] = per_mode.reset_index().to_dict(orient="records")
res["target_values_per_mode"] = {m: sorted(map(int, s.unique())) for m, s in od.groupby("mode").target}
res["target_dist_per_mode"] = {m: s.value_counts().sort_index().to_dict() for m, s in od.groupby("mode").target}


def eta_sq(y, x):
    """Eta-squared dan versi adjusted (mengoreksi kardinalitas tinggi)."""
    d = pd.DataFrame({"y": y, "x": x})
    gm = d.y.mean()
    grp = d.groupby("x").y
    ssb = (grp.count() * (grp.mean() - gm) ** 2).sum()
    sst = ((d.y - gm) ** 2).sum()
    eta = ssb / sst if sst > 0 else 0.0
    k, n = d.x.nunique(), len(d)
    adj = 1 - (1 - eta) * (n - 1) / (n - k) if n > k else np.nan
    return float(eta), float(adj)


res["eta2_mode_all_orders"] = eta_sq(od.target, od["mode"])

# Same Day: aturan jam 12
sd = od[od["mode"] == "Same Day"]
res["same_day_rule"] = {
    "hour<12 -> target": sd[sd.hour < 12].target.value_counts().to_dict(),
    "hour>=12 -> target": sd[sd.hour >= 12].target.value_counts().to_dict(),
}

# ---------------------------------------------------------------- sinyal di luar mode
# Deterministik: First Class (selalu 2), Same Day (jam). Variasi tersisa: Standard + Second.
ss = od[od["mode"].isin(["Standard Class", "Second Class"])].copy()
res["n_std_second_orders"] = len(ss)
res["std_second_target_dist"] = ss.target.value_counts().sort_index().to_dict()
res["std_second_mean_std"] = [float(ss.target.mean()), float(ss.target.std())]
# uniform diskrit {2..6}: mean 4, std sqrt(2)=1.414
res["std_second_uniform_ref"] = {"mean": 4.0, "std": float(np.sqrt(2)), "mae_median_pred": 1.2}
res["std_second_mae_if_predict_median"] = float((ss.target - ss.target.median()).abs().mean())
res["eta2_mode_within_std_second"] = eta_sq(ss.target, ss["mode"])

rng = np.random.default_rng(42)
ss["noise_cat"] = rng.integers(0, 20, len(ss))  # referensi: fitur acak 20 level
cat_feats = ["noise_cat", "mode", "region", "market", "country", "type", "segment", "cust_state",
             "category", "department", "hour", "dow", "month", "year", "total_items", "total_qty", "n_cat"]
rows = []
for f in cat_feats:
    e, a = eta_sq(ss.target, ss[f])
    rows.append({"feature": f, "n_levels": int(ss[f].nunique()), "eta2": e, "eta2_adj": a})
# numerik kontinu -> kuantil 20 bin
ss["total_value_bin"] = pd.qcut(ss.total_value, 20, duplicates="drop").astype(str)
e, a = eta_sq(ss.target, ss.total_value_bin)
rows.append({"feature": "total_value (20 bin)", "n_levels": int(ss.total_value_bin.nunique()), "eta2": e, "eta2_adj": a})

# mutual information (kategori di-ordinal-encode, diskrit)
mi_feats = [r["feature"] for r in rows if r["feature"] not in ("total_value (20 bin)",)]
X = pd.DataFrame({f: ss[f].astype("category").cat.codes for f in mi_feats})
X["total_value"] = ss.total_value.values
mi = mutual_info_regression(X, ss.target.values, discrete_features=[c != "total_value" for c in X.columns],
                            random_state=42)
mi_map = dict(zip(X.columns, mi))
for r in rows:
    key = "total_value" if r["feature"].startswith("total_value") else r["feature"]
    r["mutual_info"] = float(mi_map[key])
sig = pd.DataFrame(rows).sort_values("eta2_adj", ascending=False).reset_index(drop=True)
sig.to_csv(OUT / "eda_signal_std_second.csv", index=False)
res["signal_std_second"] = sig.round(6).to_dict(orient="records")

# ---------------------------------------------------------------- baseline awal (pratinjau, bukan hasil Jason)
cut = pd.Timestamp("2017-01-01")
tr, te = od[od.order_dt < cut], od[od.order_dt >= cut]
med = tr.groupby("mode").target.median()
mea = tr.groupby("mode").target.mean()
res["preview_baseline"] = {
    "train_orders": len(tr), "test_orders": len(te), "cutoff": str(cut.date()),
    "mae_median_per_mode": float((te.target - te["mode"].map(med)).abs().mean()),
    "mae_mean_per_mode": float((te.target - te["mode"].map(mea)).abs().mean()),
    "mae_global_median": float((te.target - tr.target.median()).abs().mean()),
    "mae_scheduled_as_pred": float((te.target - te.scheduled).abs().mean()),
}
# MAE per mode di test (baseline median)
te2 = te.assign(err=(te.target - te["mode"].map(med)).abs())
res["preview_baseline"]["mae_per_mode"] = te2.groupby("mode").err.mean().round(4).to_dict()

# volume bulanan
monthly = od.groupby(od.order_dt.dt.to_period("M")).size()
res["monthly_orders"] = {str(k): int(v) for k, v in monthly.items()}
res["monthly_min_max"] = [str(monthly.idxmin()), int(monthly.min()), str(monthly.idxmax()), int(monthly.max())]

# ---------------------------------------------------------------- tabel kolom
def classify(c):
    leak = {
        "Delivery Status": "LEAKAGE: status hasil pengiriman, baru diketahui setelah barang tiba",
        "Late_delivery_risk": "LEAKAGE: = (real > scheduled), diturunkan langsung dari target",
        "shipping date (DateOrders)": "LEAKAGE: target = selisih hari (shipping date - order date)",
        "Order Status": "LEAKAGE: status berkembang setelah order (COMPLETE/CLOSED/CANCELED dst.)",
    }
    if c in leak:
        return "DIBUANG", leak[c]
    if c == T:
        return "TARGET", "Variabel yang diprediksi (0-6 hari)"
    if c == S:
        return "DIBUANG dari fitur", "Redundan: fungsi 1-ke-1 dari Shipping Mode (0/1/2/4). Disimpan hanya untuk pembanding di API"
    if c in ("Customer Email", "Customer Password"):
        return "DIBUANG", "PII, nilai termask & konstan ('XXXXXXXXX'); identik satu sama lain"
    if c in ("Customer Fname", "Customer Lname", "Customer Street"):
        return "DIBUANG", "PII (nama/alamat), kardinalitas tinggi, tidak punya makna prediktif"
    if c in ("Customer Id", "Order Customer Id", "Order Item Id", "Order Item Cardprod Id", "Product Card Id",
             "Category Id", "Product Category Id", "Department Id"):
        return "DIBUANG", "ID / duplikat ID; tidak generalisasi (kategori sudah diwakili kolom nama)"
    if c == "Order Id":
        return "KUNCI", "Kunci agregasi item -> pesanan; juga unit pemisah split train/test"
    if c in ("Product Status", "Product Description"):
        return "DIBUANG", "Konstan (Product Status = 0) / seluruhnya kosong (Product Description)"
    if c in ("Product Image", "Product Name"):
        return "DIBUANG", "Atribut level produk (118 nilai), URL/nama; kategori sudah mewakili"
    if c in ("Order Zipcode",):
        return "DIBUANG", "Missing 86%"
    if c == "Customer Country":
        return "DIBUANG", "Hanya 2 nilai (EE.UU./Puerto Rico); sudah tersirat di Customer State (PR)"
    if c in ("Customer Zipcode", "Latitude", "Longitude", "Customer City"):
        return "DIBUANG", "Lokasi customer sangat granular/high-cardinality; Customer State dipakai sebagai gantinya"
    if c in ("Order City", "Order State"):
        return "DIBUANG", "High-cardinality (3.597 / 1.089 nilai); Order Region & Order Country sudah mewakili"
    if c == "Order Item Discount":
        return "DIPAKAI (agregat)", "Dijumlah per pesanan -> Total Order Discount (kandidat di proposal)"
    if c == "Order Item Discount Rate":
        return "DIPAKAI (agregat)", "Dirata-rata per pesanan -> Avg Discount Rate (kandidat di proposal)"
    if c == "Customer State":
        return "DIPAKAI (berisiko)", "Lokasi customer, bukan tujuan kirim (proposal: berisiko). Disimpan di parquet, tidak dipakai di fitur default"
    if c in ("Benefit per order", "Sales per customer", "Order Item Profit Ratio", "Order Profit Per Order",
             "Order Item Product Price", "Product Price", "Order Item Total", "Sales"):
        if c == "Sales":
            return "DIPAKAI (agregat)", "Dijumlah per pesanan -> Total Order Value"
        return "DIBUANG", "Metrik finansial/profit; duplikat kolom lain atau tak berkaitan dengan logistik (uji sinyal: lemah)"
    if c == "Order Item Quantity":
        return "DIPAKAI (agregat)", "Dijumlah per pesanan -> Total Order Quantity; hitung baris -> Total Order Items"
    if c == "order date (DateOrders)":
        return "DIPAKAI (turunan)", "Diparse -> jam, hari dalam minggu, bulan, is_weekend; dasar split waktu"
    if c == MODE:
        return "DIPAKAI", "Sinyal terkuat; menentukan hampir seluruh variasi target"
    if c in ("Order Region", "Order Country", "Market", "Type", "Customer Segment", "Customer State",
             "Category Name", "Department Name"):
        extra = {"Category Name": " (item pertama per pesanan; plus Unique Category Count)",
                 "Order Country": " (164 nilai: pertimbangkan grouping jarang)"}.get(c, "")
        return "DIPAKAI (kandidat)", "Diketahui saat order" + extra
    return "DITINJAU", ""


dup_pairs = [("Benefit per order", "Order Profit Per Order"), ("Sales per customer", "Order Item Total"),
             ("Category Id", "Product Category Id"), ("Customer Email", "Customer Password"),
             ("Customer Id", "Order Customer Id"), ("Order Item Cardprod Id", "Product Card Id"),
             ("Order Item Product Price", "Product Price")]
res["duplicate_column_pairs"] = dup_pairs
for a, b in dup_pairs:
    assert df[a].equals(df[b]), (a, b)

raw_cols = [c for c in df.columns if c not in ("order_dt", "ship_dt")]
tab = pd.DataFrame({
    "kolom": raw_cols,
    "dtype": [str(df[c].dtype) for c in raw_cols],
    "missing": [int(df[c].isna().sum()) for c in raw_cols],
    "missing_pct": [round(df[c].isna().mean() * 100, 2) for c in raw_cols],
    "n_unik": [int(df[c].nunique()) for c in raw_cols],
})
cls = [classify(c) for c in raw_cols]
tab["keputusan"] = [c[0] for c in cls]
tab["alasan"] = [c[1] for c in cls]
assert not (tab.keputusan == "DITINJAU").any(), tab[tab.keputusan == "DITINJAU"]
tab.to_csv(OUT / "eda_column_table.csv", index=False, encoding="utf-8-sig")
res["column_decisions"] = tab.keputusan.value_counts().to_dict()

# ---------------------------------------------------------------- grafik
def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


# 1. distribusi target (level pesanan)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
vc = od.target.value_counts().sort_index()
ax.bar(vc.index, vc.values, color=BLUE, width=0.6)
for x, v in vc.items():
    ax.text(x, v + vc.max() * 0.015, f"{v:,}".replace(",", "."), ha="center", fontsize=8, color=TXT)
ax.set_xlabel("Days for shipping (real), hari")
ax.set_ylabel("Jumlah pesanan")
ax.set_title("Distribusi target (level pesanan, n=65.752)", loc="left", fontsize=11)
ax.grid(axis="x", visible=False)
savefig(fig, "01_distribusi_target.png")

# 2. target per shipping mode (small multiples)
modes = ["Same Day", "First Class", "Second Class", "Standard Class"]
fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), sharey=True)
for ax, m in zip(axes, modes):
    s = od[od["mode"] == m].target.value_counts(normalize=True).reindex(range(7), fill_value=0) * 100
    ax.bar(s.index, s.values, color=BLUE, width=0.65)
    ax.set_title(f"{m}\n(n={int((od['mode']==m).sum()):,})".replace(",", "."), fontsize=9, loc="left")
    ax.set_xticks(range(7))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("% pesanan dalam mode")
fig.supxlabel("Days for shipping (real), hari", fontsize=9, color=TXT)
savefig(fig, "02_target_per_mode.png")

# 3. Same Day: jam order vs target
fig, ax = plt.subplots(figsize=(6.4, 3.4))
h = sd.groupby("hour").target.mean()
ax.step(h.index, h.values, where="mid", color=BLUE, linewidth=2)
ax.scatter(h.index, h.values, s=24, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
ax.axvline(11.5, color=ORANGE, linewidth=1.2, linestyle="--")
ax.text(11.7, 0.5, "batas jam 12", color=TXT, fontsize=8, va="center")
ax.set_xlabel("Jam order")
ax.set_ylabel("Rata-rata hari kirim")
ax.set_ylim(-0.1, 1.15)
ax.set_title("Same Day: durasi ditentukan oleh jam order", loc="left", fontsize=11)
savefig(fig, "03_same_day_jam.png")

# 4. sinyal di luar mode: Standard + Second
top = sig[sig.feature != "total_value (20 bin)"].copy()
top = pd.concat([top, sig[sig.feature == "total_value (20 bin)"]]).sort_values("eta2_adj")
fig, ax = plt.subplots(figsize=(6.8, 5.0))
cols = [ORANGE if f == "noise_cat" else BLUE for f in top.feature]
ax.barh(top.feature, top.eta2_adj * 100, color=cols, height=0.6)
ax.axvline(0, color=MUTED, linewidth=0.8)
for i, (f, v) in enumerate(zip(top.feature, top.eta2_adj * 100)):
    ax.text(max(v, 0) + 0.005, i, f"{v:.3f}%", va="center", fontsize=7.5, color=TXT)
ax.set_xlabel("Adjusted eta-squared (% variasi target dijelaskan)")
ax.set_title("Mode Standard + Second: sinyal fitur selain mode\n(oranye = fitur acak sebagai pembanding)",
             loc="left", fontsize=10.5)
ax.grid(axis="y", visible=False)
savefig(fig, "04_sinyal_std_second.png")

# 5. volume pesanan bulanan
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = monthly.index.to_timestamp()
ax.plot(x, monthly.values, color=BLUE, linewidth=2)
ax.set_ylabel("Pesanan per bulan")
ax.set_title("Volume pesanan bulanan (2015-01 s/d 2018-01)", loc="left", fontsize=11)
ax.set_ylim(0, monthly.max() * 1.15)
savefig(fig, "05_volume_bulanan.png")

(OUT / "eda_results.json").write_text(json.dumps(res, indent=2, default=str, ensure_ascii=False))
print(json.dumps({k: res[k] for k in res if k not in ("monthly_orders", "column_decisions")},
                 indent=1, default=str, ensure_ascii=False)[:9000])
print(res["column_decisions"])
