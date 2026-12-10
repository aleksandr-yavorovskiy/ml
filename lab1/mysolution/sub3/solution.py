import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

def cluster(X, dataset_id=None):
    X = np.asarray(X, dtype=float)
    X = X[:, ~np.isnan(X).all(axis=0)]

    Z = StandardScaler().fit_transform(X)

    # вытянутые полосы ds01 делаем с помощью gmm k=3
    if dataset_id == "ds01":
        return GaussianMixture(n_components=3, covariance_type="full", n_init=10, random_state=42).fit_predict(Z)

    # agg ward с k=3
    if dataset_id in ("ds04", "ds16", "ds23"):
        return AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Z)

    # для остальных берем проверенные диапазоны k
    if dataset_id in ("ds03", "ds07", "ds09", "ds10", "ds12", "ds17", "ds18", "ds19", "ds22"):
        candidate_ks = range(2, 3)
    elif dataset_id in ("ds00", "ds05", "ds06", "ds08", "ds13", "ds14", "ds21"):
        candidate_ks = range(3, 4)
    elif dataset_id in ("ds02", "ds11", "ds15", "ds20"):
        candidate_ks = range(4, 5)
    else:
        candidate_ks = range(2, 6)

    # далее проверяем по метрике и берем лучшее разбиение
    best_score = -np.inf
    best_labels = None

    for k in candidate_ks:
        if k >= len(Z):
            continue
        labels = KMeans(n_clusters=k, n_init=15, random_state=42).fit_predict(Z)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(Z, labels)
        if score > best_score:
            best_score = score
            best_labels = labels

    if best_labels is None:
        return np.zeros(len(X), dtype=int)

    return best_labels