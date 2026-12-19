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
o = Path("outputs")
d = pd.read_csv(o/"customers.csv",index_col=0)
tr,_ = train_test_split(d,test_size=.2,random_state=42)
X = StandardScaler().fit_transform(np.log1p(tr[list("RFM")]))
profiles=[]
for k in (3,4,5):
    y=KMeans(k,n_init=20,random_state=42).fit_predict(X)
    g=tr.groupby(y)
    profiles.append(g[list("RFM")].median().assign(k=k,n=g.size(),share=g.M.sum()/tr.M.sum()).sort_values("M",ascending=False))
pd.concat(profiles).to_csv(o/"profil_k.csv",index=False)
rows=[]
def score(family,param,model):
    y=model.fit_predict(X)
    valid=y!=-1
    k=len(set(y[valid]))
    s=silhouette_score(X[valid],y[valid]) if 1<k<valid.sum() else np.nan
    rows.append(dict(model=family,parameter=param,k=k,coverage=valid.mean(),sil=s))
models={}
for cov in ['full','diag','tied','spherical']:
    models[cov]=GaussianMixture(4,covariance_type=cov,n_init=3,random_state=42)
    score('GMM',cov,models[cov])
    assert models[cov].converged_
best=max(rows,key=lambda row:row["sil"])["parameter"]
post=models[best].predict_proba(X).max(axis=1)
neg=pd.read_csv(o/"diagnosis.csv",index_col=0).loc[tr.index,'negative']
pd.DataFrame(dict(negative=neg,posterior=post,below80=post<.8)).groupby('negative').agg(n=('posterior','size'),median=('posterior','median'),below80=('below80','mean')).to_csv(o/'posterior.csv')
for link in ['ward','average','complete']:
    score('Hierarchical',link,AgglomerativeClustering(n_clusters=4,linkage=link))
for m in [6,10]:
    dist=NearestNeighbors(n_neighbors=m).fit(X).kneighbors(X)[0][:,-1]
    for q in [.85,.9,.95]:
        eps=float(np.quantile(dist,q))
        score('DBSCAN',f'min={m} q={q} eps={eps:.6g}',DBSCAN(eps=eps,min_samples=m))
results=pd.DataFrame(rows)
results.to_csv(o/'alternatif.csv',index=False)
print(results)
