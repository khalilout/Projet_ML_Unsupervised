import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.metrics import adjusted_rand_score


def scan_k_range(X: np.ndarray, k_range=range(2, 8), random_state: int = 42) -> pd.DataFrame:
    """Balaye plusieurs K pour K-means : inertie (elbow), silhouette, Davies-Bouldin."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, labels),
            "davies_bouldin": davies_bouldin_score(X, labels),
        })
    return pd.DataFrame(rows)


def run_kmeans(X: np.ndarray, k: int, random_state: int = 42):
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(X)
    return labels, km


def run_cah(X: np.ndarray, k: int, linkage_method: str = "ward"):
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
    labels = model.fit_predict(X)
    Z = linkage(X, method=linkage_method)
    return labels, Z


def run_gmm(X: np.ndarray, k: int, random_state: int = 42):
    gmm = GaussianMixture(n_components=k, random_state=random_state, n_init=5)
    labels = gmm.fit_predict(X)
    return labels, gmm


def run_dbscan(X: np.ndarray, eps: float, min_samples: int):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return labels, model


def cluster_quality(X: np.ndarray, labels: np.ndarray) -> dict:
    valid = labels != -1
    if valid.sum() < 2 or len(set(labels[valid])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "n_noise": int((labels == -1).sum())}
    return {
        "silhouette": silhouette_score(X[valid], labels[valid]),
        "davies_bouldin": davies_bouldin_score(X[valid], labels[valid]),
        "n_noise": int((labels == -1).sum()),
    }


def pca_2d(X: np.ndarray):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    return coords, pca.explained_variance_ratio_


def cluster_profile_table(profile_df: pd.DataFrame, labels: np.ndarray, hh_cols: list) -> pd.DataFrame:
    """Portrait-robot: pour chaque cluster, effectif, conso moyenne jour/nuit, ratio, pic."""
    df = profile_df.copy()
    df["cluster"] = labels
    day_cols = hh_cols[14:40]   # ~ 07h-20h
    night_cols = hh_cols[0:14] + hh_cols[40:]  # ~ 20h-07h

    rows = []
    for c in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c]
        day_mean = sub[day_cols].mean(axis=1).mean()
        night_mean = sub[night_cols].mean(axis=1).mean()
        peak_idx = sub[hh_cols].mean(axis=0).idxmax()
        rows.append({
            "cluster": c,
            "n_foyers": len(sub),
            "part (%)": round(100 * len(sub) / len(df), 1),
            "conso_moy_jour": round(day_mean, 4),
            "conso_moy_nuit": round(night_mean, 4),
            "ratio_jour_nuit": round(day_mean / night_mean, 2) if night_mean else np.nan,
            "creneau_pic": peak_idx,
        })
    out = pd.DataFrame(rows)
    out["profil_nomme"] = out.apply(name_cluster, axis=1)
    return out


def stability_ari(labels_month1: np.ndarray, labels_month2: np.ndarray, common_ids_mask=None) -> float:
    """ARI entre les labels obtenus sur deux mois differents pour les foyers communs."""
    if common_ids_mask is not None:
        labels_month1 = labels_month1[common_ids_mask]
        labels_month2 = labels_month2[common_ids_mask]
    return adjusted_rand_score(labels_month1, labels_month2)


def name_cluster(row: pd.Series) -> str:
    """Nomme un cluster en langage metier a partir de son portrait-robot."""
    ratio = row["ratio_jour_nuit"]
    peak = row["creneau_pic"]
    try:
        peak_idx = int(str(peak).split("_")[1])
    except Exception:
        peak_idx = 38
    peak_hour = peak_idx // 2
    if ratio >= 1.8:
        return "Pointe du soir marquee" if peak_hour >= 17 else "Actif journee"
    elif ratio <= 1.3:
        return "Nocturne / continu"
    else:
        return "Profil mixte"



def compare_methods_ari(labels_dict: dict) -> pd.DataFrame:
    """Matrice d'accord (ARI) entre toutes les paires de methodes."""
    names = list(labels_dict.keys())
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for i in names:
        for j in names:
            mat.loc[i, j] = adjusted_rand_score(labels_dict[i], labels_dict[j])
    return mat