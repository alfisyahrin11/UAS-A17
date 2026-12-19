"""A17 • transaksi Online Retail II menjadi panel pelanggan. Jalankan dari folder proyek."""

from pathlib import Path
import hashlib, json, sys, zipfile, urllib.request
import pandas as pd

out = Path("outputs")
out.mkdir(exist_ok=True)
path = Path(sys.argv[1] if len(sys.argv) > 1 else "online_retail_II.xlsx")
if not path.exists():
    urllib.request.urlretrieve(
        "https://www.kaggle.com/api/v1/datasets/download/adilhabib/online-retail-data-clustering",
        "retail.zip",
    )
    with zipfile.ZipFile("retail.zip") as z:
        path.write_bytes(z.read("online_retail_II.xlsx"))
sheets = pd.read_excel(
    path, sheet_name=None, engine="calamine", dtype={"StockCode": str, "Invoice": str}
)
raw = pd.concat(sheets.values(), ignore_index=True).rename(
    columns={"Customer ID": "CustomerID"}
)
del sheets
for k in ["StockCode", "Invoice"]:
    raw[k] = raw[k].astype(str).str.strip()
raw["CustomerID"] = raw.CustomerID.astype("Int64")
# ===== C1. PEMBERSIHAN TRANSAKSI (dengan jejak audit tiap langkah) =====
NON_PRODUCT = {
    "POST",
    "DOT",
    "M",
    "C2",
    "C3",
    "D",
    "S",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "CRUK",
    "B",
    "TEST001",
    "TEST002",
    "PADS",
}


def clean_transactions(df):
    steps = [("Data mentah", len(df))]
    d = df.drop_duplicates().copy()
    steps.append(("Hapus duplikat persis", len(d)))
    d = d.dropna(subset=["CustomerID", "InvoiceDate", "Quantity", "Price"])
    steps.append(("Hapus CustomerID/tanggal/qty/price kosong", len(d)))
    d["CustomerID"] = d["CustomerID"].astype("int64")
    d = d[~d["StockCode"].str.upper().isin(NON_PRODUCT)]
    steps.append(("Hapus StockCode non-produk", len(d)))
    is_cancel = d["Invoice"].str.upper().str.startswith("C")
    returns = d[is_cancel | (d["Quantity"] < 0)]
    returns = returns[returns["Price"] > 0].copy()
    sales = d[(~is_cancel) & (d["Quantity"] > 0) & (d["Price"] > 0)].copy()
    steps.append(("Sisa transaksi penjualan sah", len(sales)))
    sales["TotalPrice"] = sales["Quantity"] * sales["Price"]
    returns["ReturnValue"] = returns["Quantity"].abs() * returns["Price"]
    log = pd.DataFrame(steps, columns=["langkah", "baris"])
    log["dibuang"] = -log["baris"].diff().fillna(0).astype(int)
    return sales, returns, log


s, r, log = clean_transactions(raw)
print(log, len(r))
log.to_csv(out / "audit.csv", index=False)
manifest = dict(
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    raw=len(raw),
    sales=len(s),
    returns=len(r),
    seed=42,
    missing=raw.isna().sum().to_dict(),
    country=raw.Country.value_counts().head().to_dict(),
)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
del raw


def build(d, ret, name):
    g = d.groupby("CustomerID")
    snap = d.InvoiceDate.max() + pd.Timedelta(days=1)
    a = pd.DataFrame(
        dict(
            R=(snap - g.InvoiceDate.max()).dt.days,
            F=g.Invoice.nunique(),
            M=g.TotalPrice.sum(),
            U=g.StockCode.nunique(),
            T=(snap - g.InvoiceDate.min()).dt.days,
        )
    )
    a["B"] = a.M / a.F
    a["V"] = (
        ret.groupby("CustomerID").ReturnValue.sum().reindex(a.index, fill_value=0) / a.M
    ).clip(0, 1)
    a["Q"] = (
        d.TotalPrice.where(d.InvoiceDate.dt.month >= 10, 0).groupby(d.CustomerID).sum()
        / a.M
    )
    a.to_csv(out / (name + ".csv"))
    print(name, len(a), snap)


build(s, r, "customers")
cut = "2010-12-01"
for tag, early in [("early", True), ("late", False)]:
    build(s[(s.InvoiceDate < cut) == early], r[(r.InvoiceDate < cut) == early], tag)
