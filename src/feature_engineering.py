"""Jalur artefak dan pembentukan fitur per pelanggan."""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {
    "customers": "data/processed",
    "early": "data/processed",
    "late": "data/processed",
    "audit": "results/tables",
    "manifest": "results/tables",
    "stats": "results/tables",
    "spearman": "results/tables",
    "profile": "results/tables",
    "eta": "results/tables",
    "period": "results/tables",
    "transition": "results/tables",
    "diagnosis": "results/error_analysis",
    "posterior": "results/error_analysis",
    "segments5": "results/error_analysis",
    "stress": "results/error_analysis",
    "sweep": "results/error_analysis",
    "members": "results/evaluation",
    "final": "results/evaluation",
    "stability_final": "results/evaluation",
    "temporal": "results/evaluation",
    "grid": "experiments/hyperparameter_tuning",
    "folds": "experiments/hyperparameter_tuning",
    "choice": "experiments/model_comparison",
    "profil_k": "experiments/model_comparison",
    "alternatif": "experiments/candidate_models",
    "model": "models/final_model",
    "M2": "experiments/candidate_models",
    "lorenz": "results/figures",
    "robust": "results/figures",
    "shares": "results/figures",
    "M4_hard": "experiments/candidate_models",
    "M2_baseline": "experiments/baseline",
    "M4": "experiments/candidate_models",
    "M3_A": "experiments/feature_experiments",
    "M4_pairs": "experiments/candidate_models",
    "M2_pairs": "experiments/candidate_models",
    "features": "results/figures",
    "M3_pairs": "experiments/feature_experiments",
    "M2_acuan": "experiments/baseline",
    "M4_soft20": "experiments/candidate_models",
    "M3_D": "experiments/feature_experiments",
    "M2_bisect": "experiments/candidate_models",
    "boundary": "results/figures",
    "M3": "experiments/feature_experiments",
    "M3_B": "experiments/feature_experiments",
    "M4_soft16": "experiments/candidate_models",
    "tuning": "results/figures",
    "M3_C": "experiments/feature_experiments",
    "M3_E": "experiments/feature_experiments",
}


def file(name):
    folder = ROOT / FOLDERS[Path(name).stem]
    folder.mkdir(exist_ok=True, parents=True)
    return folder / name


def read_table(name):
    return pd.read_csv(file(name + ".csv"))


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
    a.to_csv(file(name + ".csv"))
    print(name, len(a), snap)


def raw(d, f="RFM"):
    a = d[list(f)].copy()
    for j in a:
        if j not in "VQ":
            a[j] = np.log1p(a[j])
    return a


def scale(d, f="RFM"):
    return StandardScaler().fit_transform(raw(d, f))
