"""Eksperimen latih, uji gangguan dan validasi silang."""

import os

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
import pandas as pd, numpy as np, joblib, time
from pathlib import Path
from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score as ari,
)
from sklearn.model_selection import train_test_split, KFold
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

threadpool_limits(1)


def load(n):
    return pd.read_csv(file(n + ".csv"), index_col=0)


def save(d, n):
    d.to_csv(file(n + ".csv"), index=False, float_format="%.9g")


from src.feature_engineering import file, raw, scale
from src.feature_selection import select


def fit(x, method="KM", k=4, arg=10, seed=42):
    if method == "FCM":
        # Minimasi jumlah u^m * jarak^2 dengan inisialisasi K-Means
        centers = fit(x, "KM", k, 10, seed).cluster_centers_
        for step in range(2000):
            w = np.maximum(cdist(x, centers), 1e-10) ** (-2 / (arg - 1))
            u = w / w.sum(1, keepdims=True)
            z = (u**arg).T
            new = z @ x / z.sum(1, keepdims=True)
            if abs(new - centers).max() < 1e-6:
                return u
            centers = new
        raise RuntimeError("FCM belum konvergen")
    cls = KMeans if method == "KM" else BisectingKMeans
    return cls(n_clusters=k, n_init=arg, init="k-means++", random_state=seed).fit(x)


def labels(x, *p):
    m = fit(x, *p)
    return m.argmax(1) if isinstance(m, np.ndarray) else m.labels_


def metrics(x, y, k):
    a = silhouette_samples(x, y)
    return dict(
        sil=a.mean(),
        db=davies_bouldin_score(x, y),
        ch=calinski_harabasz_score(x, y),
        neg=(a < 0).mean(),
        small=np.bincount(y, minlength=k).min() / len(y),
    )


def train_experiments():
    data = load("customers")
    tr, ho = train_test_split(data, test_size=0.2, random_state=42)
    assert len(tr) == 4681 and tr.index.intersection(ho.index).empty

    X = scale(tr)

    def study(name, cases):
        rows = []
        pairs = []
        for title, f, method, k, arg in cases:
            x = scale(tr, f)
            p = method, k, arg
            y = labels(x, *p)
            scores = []
            rng = np.random.default_rng(42)
            for rep in range(10):
                i, j = [
                    rng.choice(len(x), int(0.8 * len(x)), replace=False)
                    for _ in range(2)
                ]
                _, a, b = np.intersect1d(i, j, return_indices=True)
                v = ari(
                    labels(scale(tr.iloc[i], f), *p)[a],
                    labels(scale(tr.iloc[j], f), *p)[b],
                )
                scores.append(v)
                pairs.append([title, rep, v])
            row = dict(
                case=title,
                features=f,
                model=method,
                k=k,
                param=arg,
                **metrics(x, y, k),
                stable=np.mean(scores),
                sd=np.std(scores),
                vs4=ari(base, y),
                common=silhouette_samples(X, y).mean(),
            )
            rows.append(row)
            print(title, round(row["sil"], 4), round(row["stable"], 4))
            tr.assign(label=y).groupby("label").median().to_csv(
                file(name + "_" + title + ".csv")
            )
        save(pd.DataFrame(rows), name)
        save(pd.DataFrame(pairs, columns=["case", "rep", "ari"]), name + "_pairs")

    base = labels(X)
    # M2
    study(
        "M2",
        [
            ("baseline", "RFM", "KM", 3, 10),
            ("acuan", "RFM", "KM", 4, 10),
            ("bisect", "RFM", "BK", 4, 10),
        ],
    )
    # M3 | Seleksi greedy sesuai prioritas R,M,F,U,T,Q. Buang korelasi absolut >= .80
    tr.describe().T.assign(missing=tr.isna().sum(), skew=tr.skew()).to_csv(
        file("stats.csv")
    )
    corr = tr.corr(method="spearman")
    corr.to_csv(file("spearman.csv"))

    fs = select(tr, "RMF")
    fe = select(tr, "RMFUTQ")
    study(
        "M3",
        [
            (n, f, "KM", 4, 10)
            for n, f in zip("ABCDE", ["RFM", "RFMUTQ", fs, fe, "RFMUBV"])
        ],
    )
    # M4 | Eksperimen keanggotaan lunak
    study(
        "M4",
        [
            ("hard", "RFM", "KM", 4, 10),
            ("soft16", "RFM", "FCM", 4, 1.6),
            ("soft20", "RFM", "FCM", 4, 2.0),
        ],
    )
    U = fit(X, "FCM", 4, 2.0)
    # M5 | diagnosis
    s = silhouette_samples(X, base)
    df = tr.assign(
        label=base, sil=s, negative=s < 0, confidence=U.max(1), ambig=U.max(1) < 0.5
    )
    save(df.reset_index().sort_values("sil"), "diagnosis")
    df.groupby("label").agg(
        n=("M", "size"),
        R=("R", "median"),
        F=("F", "median"),
        M=("M", "median"),
        sil=("sil", "mean"),
        neg=("negative", "sum"),
        rate=("negative", "mean"),
        ambig=("ambig", "mean"),
    ).to_csv(file("segments5.csv"))
    rows = []
    for k in range(2, 9):
        y = labels(X, "KM", k, 10)
        rows.append(dict(k=k, **metrics(X, y, k), vs4=ari(y, base)))
    save(pd.DataFrame(rows), "sweep")
    rows = []
    for size in [0.25, 0.5, 0.75, 1.0]:
        for noise in [0, 0.1, 0.25]:
            for seed in range(10):
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(X), int(len(X) * size), replace=False)
                sc = StandardScaler().fit(raw(tr.iloc[idx]))
                xx = sc.transform(raw(tr.iloc[idx]))
                m = fit(xx + rng.normal(0, noise, xx.shape))
                rows.append(
                    [size, noise, seed, ari(base, m.predict(sc.transform(raw(tr))))]
                )
    save(pd.DataFrame(rows, columns=["fraction", "sigma", "seed", "ari"]), "stress")

    alternatives()


def alternatives():
    """Analisis eksploratif rencana UTS, hanya pada pelanggan latih."""
    from pathlib import Path
    import pandas as pd
    import numpy as np
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)

    d = pd.read_csv(file("customers.csv"), index_col=0)
    tr, _ = train_test_split(d, test_size=0.2, random_state=42)
    X = StandardScaler().fit_transform(np.log1p(tr[list("RFM")]))
    profiles = []
    for k in (3, 4, 5):
        y = KMeans(k, n_init=20, random_state=42).fit_predict(X)
        g = tr.groupby(y)
        profiles.append(
            g[list("RFM")]
            .median()
            .assign(k=k, n=g.size(), share=g.M.sum() / tr.M.sum())
            .sort_values("M", ascending=False)
        )
    pd.concat(profiles).to_csv(file("profil_k.csv"), index=False)
    rows = []

    def score(family, param, model):
        y = model.fit_predict(X)
        valid = y != -1
        k = len(set(y[valid]))
        s = silhouette_score(X[valid], y[valid]) if 1 < k < valid.sum() else np.nan
        rows.append(
            dict(model=family, parameter=param, k=k, coverage=valid.mean(), sil=s)
        )

    models = {}
    for cov in ["full", "diag", "tied", "spherical"]:
        models[cov] = GaussianMixture(4, covariance_type=cov, n_init=3, random_state=42)
        score("GMM", cov, models[cov])
        assert models[cov].converged_
    best = max(rows, key=lambda row: row["sil"])["parameter"]
    post = models[best].predict_proba(X).max(axis=1)
    neg = pd.read_csv(file("diagnosis.csv"), index_col=0).loc[tr.index, "negative"]
    pd.DataFrame(dict(negative=neg, posterior=post, below80=post < 0.8)).groupby(
        "negative"
    ).agg(
        n=("posterior", "size"),
        median=("posterior", "median"),
        below80=("below80", "mean"),
    ).to_csv(
        file("posterior.csv")
    )
    for link in ["ward", "average", "complete"]:
        score("Hierarchical", link, AgglomerativeClustering(n_clusters=4, linkage=link))
    for m in [6, 10]:
        dist = NearestNeighbors(n_neighbors=m).fit(X).kneighbors(X)[0][:, -1]
        for q in [0.85, 0.9, 0.95]:
            eps = float(np.quantile(dist, q))
            score(
                "DBSCAN", f"min={m} q={q} eps={eps:.6g}", DBSCAN(eps=eps, min_samples=m)
            )
    results = pd.DataFrame(rows)
    results.to_csv(file("alternatif.csv"), index=False)
    print(results)


def tune():
    data = load("customers")
    tr, ho = train_test_split(data, test_size=0.2, random_state=42)
    assert len(tr) == 4681 and tr.index.intersection(ho.index).empty

    # M6 | Grid manual. Cek stabilitas, ukuran, lalu urutkan rerata siluet validasi.
    folds = []
    for method in ["KM", "BK"]:
        for k in range(3, 9):
            for arg in [1, 10, 20]:
                for h, (i, j) in enumerate(
                    KFold(5, shuffle=True, random_state=42).split(tr)
                ):
                    sc = StandardScaler().fit(raw(tr.iloc[i]))
                    xt = sc.transform(raw(tr.iloc[i]))
                    xv = sc.transform(raw(tr.iloc[j]))
                    t = time.perf_counter()
                    m = fit(xt, method, k, arg)
                    dur = time.perf_counter() - t
                    y = m.predict(xv)
                    alt = fit(xt, method, k, arg, 43).predict(xv)
                    folds.append(
                        dict(
                            model=method,
                            k=k,
                            n_init=arg,
                            fold=h,
                            seconds=dur,
                            seedARI=ari(y, alt),
                            **metrics(xv, y, k),
                        )
                    )
    fd = pd.DataFrame(folds)
    save(fd, "folds")
    grid = (
        fd.groupby(["model", "k", "n_init"])
        .agg(
            sil=("sil", "mean"),
            sd=("sil", "std"),
            db=("db", "mean"),
            ch=("ch", "mean"),
            ari=("seedARI", "mean"),
            small=("small", "min"),
            neg=("neg", "mean"),
            sec=("seconds", "mean"),
        )
        .reset_index()
    )
    grid["eligible"] = (grid.ari >= 0.8) & (grid.small >= 0.01)
    grid = grid.sort_values(["eligible", "sil", "sd"], ascending=[False, False, True])
    save(grid, "grid")
    print(grid.head())


if __name__ == "__main__":
    train_experiments()
    tune()
