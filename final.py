"""M7. Evaluasi konfigurasi terpilih tanpa seleksi ulang pada holdout."""

from pathlib import Path
import pandas as pd, numpy as np, joblib
from sklearn.metrics import (
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score as ari,
)
from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

threadpool_limits(1)
o = Path("outputs")


def read(n):
    return pd.read_csv(o / (n + ".csv"), index_col=0)


d = read("customers")
tr, h = train_test_split(d, test_size=0.2, random_state=42)
# Aturan keputusan setelah menelaah validasi. Dalam 0,001 dari skor tertinggi, utamakan ARI antar-seed.
grid = pd.read_csv(o / "grid.csv")
ok = grid[grid.eligible]
g = ok[ok.sil >= ok.sil.max() - 0.001].sort_values("ari", ascending=False).iloc[0]
g.to_csv(o / "choice.csv")
assert g.eligible
cols = ["R", "F", "M"]


def make(t):
    cls = KMeans if g.model == "KM" else BisectingKMeans
    return make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        cls(
            n_clusters=int(g.k), n_init=int(g.n_init), init="k-means++", random_state=42
        ),
    ).fit(t[cols])


def remap(m, d):
    order = d.groupby(m.predict(d[cols])).M.median().sort_values(ascending=False).index
    return dict(zip(order, range(len(order))))


def assign(m, mp, t):
    return pd.Series(m.predict(t[cols]), index=t.index).map(mp)


m = make(tr)
mp = remap(m, tr)
y = assign(m, mp, d)
assert y.equals(assign(make(tr), mp, d))
joblib.dump(dict(pipeline=m, remap=mp, features=cols), o / "model.joblib")
assert y.equals(assign(joblib.load(o / "model.joblib")["pipeline"], mp, d))
rows = []
for n, t in [("train", tr), ("holdout", h)]:
    x = m[:-1].transform(t[cols])
    a = y.loc[t.index]
    s = silhouette_samples(x, a)
    rows.append(
        [
            n,
            len(t),
            s.mean(),
            davies_bouldin_score(x, a),
            calinski_harabasz_score(x, a),
            (s < 0).sum(),
        ]
    )
    d.loc[t.index, "split"] = n
    d.loc[t.index, "sil"] = s
pd.DataFrame(rows, columns=["split", "n", "sil", "db", "ch", "negative"]).to_csv(
    o / "final.csv", index=False
)
d["segment"] = y
d.to_csv(o / "members.csv")
p = d.groupby("segment")[["R", "F", "M", "U", "B", "T", "V", "Q"]].median()
p["n"] = y.value_counts()
p["share"] = d.groupby("segment").M.sum() / d.M.sum()
p["neg"] = d.sil.lt(0).groupby(y).sum()
p.to_csv(o / "profile.csv")


def eta(x):
    if x.name not in "VQ":
        x = np.log1p(x)
    return ((x.groupby(y).transform("mean") - x.mean()) ** 2).sum() / (
        (x - x.mean()) ** 2
    ).sum()


d[list("RFMUBVTQ")].apply(eta).to_csv(o / "eta.csv", header=["eta2"])
# Periode independen dari pembagian acak, pusat dan transformasi tetap dari awal
a, b = read("early"), read("late")
mm = make(a)
order = remap(mm, a)
i = a.index.intersection(b.index)
ya, yb = assign(mm, order, a), assign(mm, order, b)
pd.crosstab(ya.loc[i].rename("awal"), yb.loc[i].rename("akhir")).to_csv(
    o / "transition.csv"
)
pd.DataFrame({"early": ya.value_counts(), "late": yb.value_counts()}).to_csv(
    o / "period.csv"
)
print(len(i), ari(ya.loc[i], yb.loc[i]), (ya.loc[i] == yb.loc[i]).mean())
pd.DataFrame(
    [
        dict(
            shared=len(i),
            ari=ari(ya.loc[i], yb.loc[i]),
            same=(ya.loc[i] == yb.loc[i]).mean(),
            sil_late=silhouette_samples(mm[:-1].transform(b[cols]), yb).mean(),
        )
    ]
).to_csv(o / "temporal.csv", index=False)
