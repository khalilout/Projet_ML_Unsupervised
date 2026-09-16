import numpy as np
import pandas as pd
from scipy import stats


def chi2_cramers_v(cat_series: pd.Series, cluster_series: pd.Series):
    """Test du chi2 d'independance + taille d'effet (V de Cramer) entre
    une variable categorielle (ex: Acorn_category, stdorToU) et le cluster."""
    ct = pd.crosstab(cat_series, cluster_series)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    v = np.sqrt((chi2 / n) / (min(r - 1, k - 1) if min(r - 1, k - 1) > 0 else 1))
    return {"crosstab": ct, "chi2": chi2, "p_value": p, "dof": dof, "cramers_v": v, "n": n}


def anova_by_cluster(values: pd.Series, cluster_series: pd.Series):
    """ANOVA a un facteur : la variable numerique (ex: temp-conso corr) differe-t-elle
    significativement selon le cluster ?"""
    groups = [values[cluster_series == c].dropna() for c in sorted(cluster_series.unique())]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return {"f_stat": np.nan, "p_value": np.nan}
    f_stat, p = stats.f_oneway(*groups)
    return {"f_stat": f_stat, "p_value": p}


def interpret_cramers_v(v: float) -> str:
    if v < 0.10:
        return "negligeable"
    elif v < 0.20:
        return "faible"
    elif v < 0.30:
        return "modere"
    else:
        return "fort"


def interpret_p(p: float, alpha: float = 0.05) -> str:
    if np.isnan(p):
        return "non calculable"
    return "significatif" if p < alpha else "non significatif"