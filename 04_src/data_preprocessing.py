"""A17 • transaksi Online Retail II menjadi panel pelanggan. Jalankan dari folder proyek."""

from pathlib import Path
import hashlib, json, sys, zipfile, urllib.request
import pandas as pd

from feature_engineering import file, build, ROOT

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


def prepare():
    path = ROOT / "02_data/01_raw/online_retail_II.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(
            "https://www.kaggle.com/api/v1/datasets/download/adilhabib/online-retail-data-clustering",
            path.with_suffix(".zip"),
        )
        with zipfile.ZipFile(path.with_suffix(".zip")) as z:
            path.write_bytes(z.read("online_retail_II.xlsx"))
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
    ):
        raise ValueError("Checksum XLSX berbeda dari M1")
    sheets = pd.read_excel(
        path,
        sheet_name=None,
        engine="calamine",
        dtype={"StockCode": str, "Invoice": str},
    )
    raw = pd.concat(sheets.values(), ignore_index=True).rename(
        columns={"Customer ID": "CustomerID"}
    )
    del sheets
    for k in ["StockCode", "Invoice"]:
        raw[k] = raw[k].astype(str).str.strip()
    raw["CustomerID"] = raw.CustomerID.astype("Int64")
    s, r, log = clean_transactions(raw)
    print(log, len(r))
    log.to_csv(file("audit.csv"), index=False)
    manifest = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        raw=len(raw),
        sales=len(s),
        returns=len(r),
        seed=42,
        missing=raw.isna().sum().to_dict(),
        country=raw.Country.value_counts().head().to_dict(),
    )
    (file("manifest.json")).write_text(json.dumps(manifest, indent=2))
    del raw

    build(s, r, "customers")
    cut = "2010-12-01"
    for tag, early in [("early", True), ("late", False)]:
        build(s[(s.InvoiceDate < cut) == early], r[(r.InvoiceDate < cut) == early], tag)


if __name__ == "__main__":
    prepare()
