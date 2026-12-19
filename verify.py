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


g = read('grid')
f = read('folds')
a = read('stability_final').groupby('test').ari.mean()
assert np.allclose(a.loc[['sample','fold']], [0.950384,0.961134],atol=1e-6)
assert np.allclose(read('final').db,[0.939132417,0.929578216])
assert read('final').negative.tolist()==[76,29]
assert np.isclose(read('temporal').ari.iloc[0],0.105500638)
assert len(read('alternatif'))==13 and read('posterior').n.sum()==4681
assert read('profil_k').groupby('k').n.sum().to_dict()=={3:4681,4:4681,5:4681}
keys=['model','k','n_init']
assert f.groupby(keys).fold.nunique().eq(5).all()
assert np.allclose(f.groupby(keys).sil.mean(),g.set_index(keys).sort_index().sil)
valid=g[g.eligible]
top=valid[valid.sil>=valid.sil.max()-.001].sort_values('ari').iloc[-1]
assert (top.model,top.k,top.n_init)==('KM',4,20)
km=b['pipeline'].steps[-1][1]
assert (km.n_clusters,km.n_init,km.random_state)==(4,20,42)
assert np.isclose(read('stress').query("fraction==1 and sigma==0.25").ari.mean(),0.936451429)
print("A17 lulus. Validasi konfigurasi, stabilitas, DB, grid dan analisis tambahan lulus.")
