import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.cluster.hierarchy import linkage

try:
    from tslearn.clustering import TimeSeriesKMeans, KShape
    from tslearn.preprocessing import TimeSeriesScalerMeanVariance
    from tslearn.metrics import cdist_dtw
    TSLEARN_AVAILABLE = True
except Exception:
    TSLEARN_AVAILABLE = False


def prepare_series(profile_df: pd.DataFrame, hh_cols: list, sample_size: int | None = None,
                    random_state: int = 42) -> tuple[np.ndarray, pd.Index]:
    df = profile_df.copy()
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state)
    X = df[hh_cols].values.astype(float)
    if TSLEARN_AVAILABLE:
        X_scaled = TimeSeriesScalerMeanVariance().fit_transform(X)
    else:
        mu = X.mean(axis=1, keepdims=True)
        sigma = X.std(axis=1, keepdims=True)
        sigma[sigma == 0] = 1.0
        X_scaled = ((X - mu) / sigma)[:, :, None]
    return X_scaled, df.index


def run_kmeans_dtw(X_scaled: np.ndarray, k: int, random_state: int = 42, max_iter: int = 10):
    if not TSLEARN_AVAILABLE:
        raise RuntimeError("tslearn n'est pas installe : K-means DTW indisponible.")
    model = TimeSeriesKMeans(n_clusters=k, metric="dtw", max_iter=max_iter,
                              random_state=random_state, n_jobs=-1)
    labels = model.fit_predict(X_scaled)
    return labels, model


def run_kshape(X_scaled: np.ndarray, k: int, random_state: int = 42, max_iter: int = 10):
    if not TSLEARN_AVAILABLE:
        raise RuntimeError("tslearn n'est pas installe : K-Shape indisponible.")
    model = KShape(n_clusters=k, max_iter=max_iter, random_state=random_state)
    labels = model.fit_predict(X_scaled)
    return labels, model


def dtw_distance_matrix(X_scaled: np.ndarray) -> np.ndarray:
    if not TSLEARN_AVAILABLE:
        raise RuntimeError("tslearn n'est pas installe : matrice DTW indisponible.")
    return cdist_dtw(X_scaled, n_jobs=-1)


def run_cah_on_distance_matrix(dist_matrix: np.ndarray, k: int, method: str = "average"):
    from sklearn.cluster import AgglomerativeClustering
    model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage=method)
    labels = model.fit_predict(dist_matrix)
    # linkage condense pour un eventuel dendrogramme
    from scipy.spatial.distance import squareform
    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method=method)
    return labels, Z


def silhouette_on_distance(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    if len(set(labels)) < 2:
        return np.nan
    return silhouette_score(dist_matrix, labels, metric="precomputed")


def compare_methods_ari(labels_dict: dict) -> pd.DataFrame:
    names = list(labels_dict.keys())
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for i in names:
        for j in names:
            mat.loc[i, j] = adjusted_rand_score(labels_dict[i], labels_dict[j])
    return mat