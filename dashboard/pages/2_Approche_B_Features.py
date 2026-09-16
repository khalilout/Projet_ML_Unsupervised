import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram

from utils.data_loader import (
    dataset_status, load_households, load_weather, load_holidays,
    load_hhblock_month, filter_complete_households, household_daily_profile,
    zscore_rows, HH_COLS,
)
from utils.clustering_b import (
    scan_k_range, run_kmeans, run_cah, run_gmm, run_dbscan,
    cluster_quality, pca_2d, cluster_profile_table, stability_ari,
    compare_methods_ari,
)
from utils.stats_utils import chi2_cramers_v, interpret_cramers_v, interpret_p

st.set_page_config(page_title="Approche B - Features", page_icon="🔷", layout="wide")
st.title("🔷 Approche B — Clustering sur vecteurs de features (48 valeurs)")
st.caption(
    "Chaque foyer est resume par sa journee moyenne de janvier 2013 : 48 valeurs "
    "(une par creneau de 30 min). Chaque foyer devient un point dans un espace a 48 dimensions."
)

data_dir = st.session_state.get("data_dir", "data")
status = dataset_status(data_dir)
if not status["ready"]:
    st.error("Donnees non trouvees. Retourne a l'accueil pour verifier le dossier de donnees.")
    st.stop()

# ---------------------------------------------------------------- Parametres
st.sidebar.header("Parametres")
year = st.sidebar.number_input("Annee", min_value=2011, max_value=2014, value=2013)
month = st.sidebar.slider("Mois d'analyse", 1, 12, 1)
max_blocks = st.sidebar.slider("Nb de blocks a charger", 5, 112, 112)
min_completion = st.sidebar.slider("Taux de remplissage minimum par foyer", 0.5, 1.0, 1.0, 0.05)

households = load_households(data_dir)
weather = load_weather(data_dir)
holidays = load_holidays(data_dir)

df_raw = load_hhblock_month(data_dir, year, month, max_blocks=max_blocks)
if df_raw is None or df_raw.empty:
    st.warning("Aucune donnee pour cette periode.")
    st.stop()

df = filter_complete_households(df_raw, min_completion=min_completion)
present_hh_cols = [c for c in HH_COLS if c in df.columns]
profile = household_daily_profile(df)
st.info(f"**{len(profile)} foyers** retenus (remplissage >= {min_completion:.0%}) pour {year}-{month:02d}.")

# ---------------------------------------------------------------- Choix de la normalisation
st.header("0. Standardisation : forme vs volume")
st.markdown("""
Deux choix sont possibles pour comparer les foyers, et **le resultat change selon le choix** :
- **Z-score par colonne** (standardiser chaque creneau horaire a travers tous les foyers) :
  garde une notion de volume relatif entre foyers.
- **Z-score par ligne** (normaliser chaque foyer independamment) : **ne garde que la FORME**
  de la courbe, indifferente au volume total consomme. C'est le choix retenu ici, car l'objectif
  est de regrouper des *habitudes de vie* (quand on consomme), pas des *niveaux* de consommation.
""")
norm_choice = st.radio("Normalisation utilisee pour le clustering", ["Z-score par ligne (forme)", "Z-score par colonne (volume relatif)"], index=0)

if norm_choice.startswith("Z-score par ligne"):
    X = zscore_rows(profile[present_hh_cols].values)
else:
    raw = profile[present_hh_cols].values
    mu = raw.mean(axis=0, keepdims=True)
    sigma = raw.std(axis=0, keepdims=True)
    sigma[sigma == 0] = 1.0
    X = (raw - mu) / sigma

# ---------------------------------------------------------------- Choix du nb de clusters
st.header("1. Choix du nombre de clusters K")
st.caption("Trois criteres sont compares : le coude (inertie), la silhouette (separation), et Davies-Bouldin (compacite/separation, plus bas = mieux).")
k_min, k_max = st.slider("Plage de K a tester", 2, 10, (2, 7))
scan_df = scan_k_range(X, k_range=range(k_min, k_max + 1))

col1, col2, col3 = st.columns(3)
with col1:
    fig_elbow = px.line(scan_df, x="k", y="inertia", markers=True, title="Methode du coude (inertie)")
    st.plotly_chart(fig_elbow, width='stretch')
with col2:
    fig_sil = px.line(scan_df, x="k", y="silhouette", markers=True, title="Silhouette (plus haut = mieux)")
    st.plotly_chart(fig_sil, width='stretch')
with col3:
    fig_db = px.line(scan_df, x="k", y="davies_bouldin", markers=True, title="Davies-Bouldin (plus bas = mieux)")
    st.plotly_chart(fig_db, width='stretch')

best_k_sil = int(scan_df.loc[scan_df["silhouette"].idxmax(), "k"])
best_k_db = int(scan_df.loc[scan_df["davies_bouldin"].idxmin(), "k"])
c1, c2 = st.columns(2)
c1.success(f"K maximisant la silhouette : **K = {best_k_sil}**")
c2.info(f"K minimisant Davies-Bouldin : **K = {best_k_db}**")
if best_k_sil != best_k_db:
    st.warning(
        f"⚠️ Les deux criteres divergent (silhouette -> {best_k_sil}, Davies-Bouldin -> {best_k_db}). "
        "C'est un signal a discuter : privilegier le K qui donne aussi les courbes moyennes les plus "
        "lisibles et interpretables (section 3)."
    )

k = st.slider("K retenu pour la suite de l'analyse", k_min, k_max, best_k_sil)

# ---------------------------------------------------------------- Comparaison des methodes
st.header("2. Comparaison des methodes de clustering")
method = st.radio("Methode a executer", ["K-means", "CAH (Ward)", "GMM", "DBSCAN"], horizontal=True)

if method == "K-means":
    labels, model = run_kmeans(X, k)
elif method == "CAH (Ward)":
    labels, Z = run_cah(X, k)
elif method == "GMM":
    labels, model = run_gmm(X, k)
else:
    eps = st.slider("eps (DBSCAN)", 0.5, 10.0, 3.0, 0.1)
    min_samples = st.slider("min_samples (DBSCAN)", 2, 50, 10)
    labels, model = run_dbscan(X, eps, min_samples)
    st.caption("DBSCAN isole les foyers atypiques dans un cluster de 'bruit' (label -1), plutot que de les forcer dans un groupe.")

q = cluster_quality(X, labels)
c1, c2, c3 = st.columns(3)
c1.metric("Silhouette", f"{q['silhouette']:.3f}" if not np.isnan(q["silhouette"]) else "N/A")
c2.metric("Davies-Bouldin", f"{q['davies_bouldin']:.3f}" if not np.isnan(q["davies_bouldin"]) else "N/A")
c3.metric("Points de bruit (DBSCAN)", q["n_noise"])

# Visualisation PCA
coords, var_ratio = pca_2d(X)
pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
pca_df["cluster"] = labels.astype(str)
fig_pca = px.scatter(pca_df, x="PC1", y="PC2", color="cluster",
                      title=f"Projection ACP des clusters ({method}) — variance expliquee {var_ratio.sum():.0%}")
st.plotly_chart(fig_pca, width='stretch')
st.caption(
    "Des clusters bien separes sur cette projection ACP (peu de chevauchement) sont un premier "
    "indice de qualite — a confirmer avec la silhouette et la lisibilite des courbes moyennes ci-dessous."
)

if method == "CAH (Ward)":
    with st.expander("Voir le dendrogramme"):
        import matplotlib.pyplot as plt
        fig_dendro, ax = plt.subplots(figsize=(10, 4))
        dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=True)
        ax.set_title("Dendrogramme CAH (Ward) - vue tronquee")
        st.pyplot(fig_dendro)

# ---------------------------------------------------------------- Portrait-robot
st.header("2bis. Convergence entre methodes (critere de robustesse)")
st.caption("Si K-means, CAH et GMM aboutissent a des partitions similaires (ARI eleve), la typologie est robuste.")
labels_km_c, _ = run_kmeans(X, k)
labels_cah_c, _ = run_cah(X, k)
labels_gmm_c, _ = run_gmm(X, k)
ari_conv = compare_methods_ari({"K-means": labels_km_c, "CAH (Ward)": labels_cah_c, "GMM": labels_gmm_c})
st.dataframe(ari_conv.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0, vmax=1), width='stretch')
n_m = len(ari_conv)
mean_ari = (ari_conv.values.sum() - n_m) / (n_m * n_m - n_m)
if mean_ari > 0.5:
    st.success(f"ARI moyen inter-methodes = {mean_ari:.3f} -> bonne convergence, typologie robuste.")
else:
    st.warning(f"ARI moyen inter-methodes = {mean_ari:.3f} -> convergence faible, typologie a interpreter avec prudence.")

st.divider()
portrait = cluster_profile_table(profile, labels, present_hh_cols)
st.dataframe(portrait, width='stretch')
st.caption(
    "Deux clusters aux courbes et volumes quasi identiques devraient etre fusionnes : "
    "verifie que chaque ligne raconte une histoire distincte (volume, heure de pointe, ratio jour/nuit)."
)

st.subheader("Courbes de charge moyennes par cluster (+ dispersion)")
prof_with_cluster = profile.copy()
prof_with_cluster["cluster"] = labels
half_hours = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)][:len(present_hh_cols)]

fig_curves = go.Figure()
for c in sorted(prof_with_cluster["cluster"].unique()):
    sub = prof_with_cluster[prof_with_cluster["cluster"] == c][present_hh_cols]
    mean_c = sub.mean(axis=0).values
    std_c = sub.std(axis=0).values
    fig_curves.add_trace(go.Scatter(x=half_hours, y=mean_c, mode="lines", name=f"Cluster {c} (n={len(sub)})"))
    fig_curves.add_trace(go.Scatter(
        x=half_hours + half_hours[::-1],
        y=list(mean_c + std_c) + list((mean_c - std_c)[::-1]),
        fill="toself", fillcolor="rgba(0,0,0,0.06)", line=dict(color="rgba(0,0,0,0)"),
        showlegend=False, hoverinfo="skip"
    ))
fig_curves.update_layout(xaxis_title="Heure", yaxis_title="kWh",
                          xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
st.plotly_chart(fig_curves, width='stretch')

# ---------------------------------------------------------------- Croisements ACORN / tarif
st.header("4. Lien avec le profil socio-economique (ACORN) et le tarif")
if households is not None:
    info_sub = households.drop_duplicates(subset="LCLid").set_index("LCLid").reindex(profile.index)
    info_sub["cluster"] = labels

    acorn_col_name = next((c for c in ["Acorn_grouped", "Acorn_category"] if c in info_sub.columns), "Acorn_grouped")
    for col_name, label_name in [(acorn_col_name, "Categorie ACORN"), ("stdorToU", "Type de tarif (dToU vs standard)")]:
        if col_name in info_sub.columns:
            valid = info_sub[[col_name, "cluster"]].dropna()
            valid = valid[valid["cluster"] != -1]
            if valid[col_name].nunique() > 1 and valid["cluster"].nunique() > 1:
                res = chi2_cramers_v(valid[col_name], valid["cluster"])
                st.subheader(label_name)
                ct_pct = res["crosstab"].div(res["crosstab"].sum(axis=1), axis=0) * 100
                st.dataframe(ct_pct.round(1).astype(str) + " %", width='stretch')
                with st.expander("Voir les effectifs bruts"):
                    st.dataframe(res["crosstab"], width='stretch')
                cc1, cc2, cc3 = st.columns(3)
                cc1.metric("p-value (chi2)", f"{res['p_value']:.4f}")
                cc2.metric("V de Cramer", f"{res['cramers_v']:.3f}")
                cc3.metric("Interpretation", f"{interpret_p(res['p_value'])} / {interpret_cramers_v(res['cramers_v'])}")
            else:
                st.info(f"Pas assez de variabilite pour tester {label_name}.")
        else:
            st.info(f"Colonne {col_name} absente de informations_households.csv")

    if "stdorToU" in info_sub.columns:
        st.caption(
            "Si les foyers au tarif dToU (heures creuses dynamiques) etaient significativement plus "
            "presents dans un cluster 'nocturne', ce serait la preuve que le signal prix modifie "
            "les comportements. Un p-value non significatif indique l'absence d'un tel effet ici."
        )
else:
    st.info("Fichier households non trouve : croisements ACORN/tarif indisponibles.")

# ---------------------------------------------------------------- Stabilite temporelle
st.header("5. Stabilite temporelle (Adjusted Rand Index)")
st.caption("Compare le clustering du mois selectionne a celui d'un second mois, sur les foyers communs.")
compare_month = st.selectbox("Mois de comparaison", [m for m in range(1, 13) if m != month], index=0)
if st.button("Lancer le test de stabilite"):
    df_raw2 = load_hhblock_month(data_dir, year, compare_month, max_blocks=max_blocks)
    if df_raw2 is None or df_raw2.empty:
        st.warning("Pas de donnees pour le mois de comparaison.")
    else:
        df2 = filter_complete_households(df_raw2, min_completion=min_completion)
        profile2 = household_daily_profile(df2)
        common_ids = profile.index.intersection(profile2.index)
        if len(common_ids) < 20:
            st.warning(f"Trop peu de foyers communs entre les deux mois ({len(common_ids)}).")
        else:
            X2 = zscore_rows(profile2.loc[common_ids][present_hh_cols].values)
            X1_common = zscore_rows(profile.loc[common_ids][present_hh_cols].values)
            labels1, _ = run_kmeans(X1_common, k)
            labels2, _ = run_kmeans(X2, k)
            ari = stability_ari(labels1, labels2)
            st.metric(f"ARI entre {year}-{month:02d} et {year}-{compare_month:02d}", f"{ari:.3f}",
                      help="Un ARI proche de 1 indique une typologie tres stable dans le temps. "
                           "Un ARI proche de 0 indique un clustering instable, peu fiable.")

# ---------------------------------------------------------------- Conclusion metier
st.header("6. Conclusion — que recommander a un fournisseur d'electricite ?")
st.info("""
Une fois les 4 criteres de robustesse verifies ci-dessus (separation, distinction des moyennes,
stabilite temporelle, convergence inter-methodes), les profils obtenus peuvent guider :
- des **offres tarifaires ciblees** sur le comportement reel plutot que le seul statut ACORN,
- des **actions de flexibilite/effacement** ciblees sur les clusters a forte pointe,
- une **priorisation des foyers "chauffage electrique"** (identifies en EDA) pour des programmes
  d'efficacite energetique cibles.
""")