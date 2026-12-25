from sklearn.model_selection import KFold
from src.feature_engineering import file, raw, scale
from src.feature_selection import select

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


def read(n):
    return pd.read_csv(file(n + ".csv"), index_col=0)


def evaluate():
    d = read("customers")
    tr, h = train_test_split(d, test_size=0.2, random_state=42)
    # Aturan keputusan setelah menelaah validasi. Dalam 0,001 dari skor tertinggi, utamakan ARI antar-seed.
    grid = pd.read_csv(file("grid.csv"))
    ok = grid[grid.eligible]
    g = ok[ok.sil >= ok.sil.max() - 0.001].sort_values("ari", ascending=False).iloc[0]
    g.to_csv(file("choice.csv"))
    assert g.eligible
    cols = ["R", "F", "M"]

    def make(t):
        cls = KMeans if g.model == "KM" else BisectingKMeans
        return make_pipeline(
            FunctionTransformer(np.log1p),
            StandardScaler(),
            cls(
                n_clusters=int(g.k),
                n_init=int(g.n_init),
                init="k-means++",
                random_state=42,
            ),
        ).fit(t[cols])

    def remap(m, d):
        order = (
            d.groupby(m.predict(d[cols])).M.median().sort_values(ascending=False).index
        )
        return dict(zip(order, range(len(order))))

    def assign(m, mp, t):
        return pd.Series(m.predict(t[cols]), index=t.index).map(mp)

    m = make(tr)
    mp = remap(m, tr)
    y = assign(m, mp, d)
    assert y.equals(assign(make(tr), mp, d))
    joblib.dump(dict(pipeline=m, remap=mp, features=cols), file("model.joblib"))
    assert y.equals(assign(joblib.load(file("model.joblib"))["pipeline"], mp, d))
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
        file("final.csv"), index=False
    )
    d["segment"] = y
    d.to_csv(file("members.csv"))
    p = d.groupby("segment")[["R", "F", "M", "U", "B", "T", "V", "Q"]].median()
    p["n"] = y.value_counts()
    p["share"] = d.groupby("segment").M.sum() / d.M.sum()
    p["neg"] = d.sil.lt(0).groupby(y).sum()
    p.to_csv(file("profile.csv"))

    def eta(x):
        if x.name not in "VQ":
            x = np.log1p(x)
        return ((x.groupby(y).transform("mean") - x.mean()) ** 2).sum() / (
            (x - x.mean()) ** 2
        ).sum()

    d[list("RFMUBVTQ")].apply(eta).to_csv(file("eta.csv"), header=["eta2"])
    # Periode independen dari pembagian acak, pusat dan transformasi tetap dari awal
    a, b = read("early"), read("late")
    mm = make(a)
    order = remap(mm, a)
    i = a.index.intersection(b.index)
    ya, yb = assign(mm, order, a), assign(mm, order, b)
    pd.crosstab(ya.loc[i].rename("awal"), yb.loc[i].rename("akhir")).to_csv(
        file("transition.csv")
    )
    pd.DataFrame({"early": ya.value_counts(), "late": yb.value_counts()}).to_csv(
        file("period.csv")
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
    ).to_csv(file("temporal.csv"), index=False)

    r = np.random.default_rng(42)
    pairs = []
    for h in range(10):
        a, b = [
            tr.iloc[r.choice(len(tr), int(0.8 * len(tr)), replace=False)]
            for _ in range(2)
        ]
        x = tr.loc[a.index.intersection(b.index), cols]
        pairs.append(["sample", h, len(x), ari(make(a).predict(x), make(b).predict(x))])
    for h, (i, j) in enumerate(KFold(5, shuffle=True, random_state=42).split(tr)):
        x = tr.iloc[j][cols]
        pairs.append(
            ["fold", h, len(x), ari(make(tr.iloc[i]).predict(x), m.predict(x))]
        )
    z = pd.DataFrame(pairs, columns=["test", "rep", "shared", "ari"])
    z.to_csv(file("stability_final.csv"), index=False)
    print(z.groupby("test").ari.agg(["mean", "std", "min"]))


def verify():
    from pathlib import Path
    import pandas as pd, numpy as np, joblib

    def read(n):
        return pd.read_csv(file(n + ".csv"))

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
    b = joblib.load(file("model.joblib"))
    assert (
        pd.Series(b["pipeline"].predict(d[b["features"]])).map(b["remap"]) == d.segment
    ).all()

    g = read("grid")
    f = read("folds")
    a = read("stability_final").groupby("test").ari.mean()
    assert np.allclose(a.loc[["sample", "fold"]], [0.950384, 0.961134], atol=1e-6)
    assert np.allclose(read("final").db, [0.939132417, 0.929578216])
    assert read("final").negative.tolist() == [76, 29]
    assert np.isclose(read("temporal").ari.iloc[0], 0.105500638)
    assert len(read("alternatif")) == 13 and read("posterior").n.sum() == 4681
    assert read("profil_k").groupby("k").n.sum().to_dict() == {
        3: 4681,
        4: 4681,
        5: 4681,
    }
    keys = ["model", "k", "n_init"]
    assert f.groupby(keys).fold.nunique().eq(5).all()
    assert np.allclose(f.groupby(keys).sil.mean(), g.set_index(keys).sort_index().sil)
    valid = g[g.eligible]
    top = valid[valid.sil >= valid.sil.max() - 0.001].sort_values("ari").iloc[-1]
    assert (top.model, top.k, top.n_init) == ("KM", 4, 20)
    km = b["pipeline"].steps[-1][1]
    assert (km.n_clusters, km.n_init, km.random_state) == (4, 20, 42)
    assert np.isclose(
        read("stress").query("fraction==1 and sigma==0.25").ari.mean(), 0.936451429
    )
    print(
        "A17 lulus. Validasi konfigurasi, stabilitas, DB, grid dan analisis tambahan lulus."
    )

    import hashlib, json

    mapping = {
        str(i): (split, str(label))
        for i, split, label in zip(d.CustomerID, d.split, d.segment)
    }
    assert (
        hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
        == "161ab35fc9cc9af94a1a41ed2dd492d4df1bf8224c80230df0fc9945e1660cfa"
    )
    print("Semua ID, split dan segmen sesuai pengujian Colab 20 Desember 2026.")


if __name__ == "__main__":
    import sys

    if "--verify-only" not in sys.argv:
        evaluate()
    verify()
