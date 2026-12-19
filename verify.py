from pathlib import Path
import pandas as pd, numpy as np, joblib


def read(n):
    return pd.read_csv(Path("outputs") / (n + ".csv"))


d = read("members")
assert len(d) == d.CustomerID.nunique() == 5852
assert d.split.value_counts().to_dict() == {"train": 4681, "holdout": 1171}
assert read("audit").baris.iloc[-1] == 776579
assert len(read("folds")) == 180 and len(read("grid")) == 36
assert read("grid").eligible.sum() == 34
assert len(read("stress")) == 120
assert read("profile").n.tolist() == [1112, 1455, 1240, 2045]
assert np.isclose(read("profile").share.sum(), 1)
assert np.allclose(read("final").sil, [0.365008, 0.375995], atol=0.00005)
assert read("transition").iloc[:, 1:].values.sum() == 2721
b = joblib.load("outputs/model.joblib")
assert (
    pd.Series(b["pipeline"].predict(d[b["features"]])).map(b["remap"]) == d.segment
).all()
print("A17 lulus pemeriksaan data, eksperimen, model dan segmen.")
