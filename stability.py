"""Konfirmasi kestabilan model final sesuai rancangan M1."""

import pandas as pd, numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import adjusted_rand_score as ari
from final import make, tr, m, cols, o

r = np.random.default_rng(42)
pairs = []
for h in range(10):
    a, b = [
        tr.iloc[r.choice(len(tr), int(0.8 * len(tr)), replace=False)] for _ in range(2)
    ]
    x = tr.loc[a.index.intersection(b.index), cols]
    pairs.append(["sample", h, len(x), ari(make(a).predict(x), make(b).predict(x))])
for h, (i, j) in enumerate(KFold(5, shuffle=True, random_state=42).split(tr)):
    x = tr.iloc[j][cols]
    pairs.append(["fold", h, len(x), ari(make(tr.iloc[i]).predict(x), m.predict(x))])
z = pd.DataFrame(pairs, columns=["test", "rep", "shared", "ari"])
z.to_csv(o / "stability_final.csv", index=False)
print(z.groupby("test").ari.agg(["mean", "std", "min"]))
