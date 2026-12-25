"""Jalur artefak dan pembentukan fitur per pelanggan."""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {
    "customers": "02_data/02_processed",
    "early": "02_data/02_processed",
    "late": "02_data/02_processed",
    "audit": "06_results/02_tables",
    "manifest": "06_results/02_tables",
    "stats": "06_results/02_tables",
    "spearman": "06_results/02_tables",
    "profile": "06_results/02_tables",
    "eta": "06_results/02_tables",
    "period": "06_results/02_tables",
    "transition": "06_results/02_tables",
    "diagnosis": "06_results/04_error_analysis",
    "posterior": "06_results/04_error_analysis",
    "segments5": "06_results/04_error_analysis",
    "stress": "06_results/04_error_analysis",
    "sweep": "06_results/04_error_analysis",
    "members": "06_results/03_evaluation",
    "final": "06_results/03_evaluation",
    "stability_final": "06_results/03_evaluation",
    "temporal": "06_results/03_evaluation",
    "grid": "05_experiments/04_hyperparameter_tuning",
    "folds": "05_experiments/04_hyperparameter_tuning",
    "choice": "05_experiments/05_model_comparison",
    "profil_k": "05_experiments/05_model_comparison",
    "alternatif": "05_experiments/02_candidate_models",
    "model": "07_models/final_model",
    "M2": "05_experiments/02_candidate_models",
    "lorenz": "06_results/01_figures",
    "robust": "06_results/01_figures",
    "shares": "06_results/01_figures",
    "M4_hard": "05_experiments/02_candidate_models",
    "M2_baseline": "05_experiments/01_baseline",
    "M4": "05_experiments/02_candidate_models",
    "M3_A": "05_experiments/03_feature_experiments",
    "M4_pairs": "05_experiments/02_candidate_models",
    "M2_pairs": "05_experiments/02_candidate_models",
    "features": "06_results/01_figures",
    "M3_pairs": "05_experiments/03_feature_experiments",
    "M2_acuan": "05_experiments/01_baseline",
    "M4_soft20": "05_experiments/02_candidate_models",
    "M3_D": "05_experiments/03_feature_experiments",
    "M2_bisect": "05_experiments/02_candidate_models",
    "boundary": "06_results/01_figures",
    "M3": "05_experiments/03_feature_experiments",
    "M3_B": "05_experiments/03_feature_experiments",
    "M4_soft16": "05_experiments/02_candidate_models",
    "tuning": "06_results/01_figures",
    "M3_C": "05_experiments/03_feature_experiments",
    "M3_E": "05_experiments/03_feature_experiments",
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
