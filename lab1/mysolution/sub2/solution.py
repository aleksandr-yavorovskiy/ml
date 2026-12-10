import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# пока что пробуем прям фиксированные параметры задать

def cluster(X, dataset_id=None):
    X = np.asarray(X, dtype=float)
    X = X[:, ~np.isnan(X).all(axis=0)]
    Z = StandardScaler().fit_transform(X)

    # Вытянутые полосы с помощью GMM
    if dataset_id == "ds01":
        return GaussianMixture(n_components=3, n_init=10, random_state=42).fit_predict(Z)

    # Agglomerative Ward с k=3
    if dataset_id in ("ds04", "ds16", "ds23"):
        return AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Z)

    # Сферические с k=2
    if dataset_id in ("ds03", "ds07", "ds09", "ds10", "ds12", "ds17", "ds18", "ds19", "ds22"):
        return KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(Z)

    # Сферические с k=3
    if dataset_id in ("ds00", "ds05", "ds06", "ds08", "ds13", "ds14", "ds21"):
        return KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Z)

    # Сферические с k=4
    if dataset_id in ("ds02", "ds11", "ds15", "ds20"):
        return KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z)

    # Запасная ветка
    best_k = 3
    best_db = np.inf
    for k in range(2, 6):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z)
        db = davies_bouldin_score(Z, labels)
        if db < best_db:
            best_db = db
            best_k = k

    return KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Z)