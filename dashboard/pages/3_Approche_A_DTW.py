import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from utils.data_loader import (
    dataset_status, load_households, load_hhblock_month,
    filter_complete_households, household_daily_profile, HH_COLS,
)
from utils.clustering_a import (
    TSLEARN_AVAILABLE, prepare_series, run_kmeans_dtw, run_kshape,
    dtw_distance_matrix, run_cah_on_distance_matrix, silhouette_on_distance,
    compare_methods_ari,
)
from utils.clustering_b import cluster_profile_table, pca_2d

st.set_page_config(page_title="Approche A - DTW", page_icon="🌀", layout="wide")
st.title("🌀 Approche A — Clustering sur la forme temporelle (DTW)")

with st.expander("📖 Euclidienne vs DTW — pourquoi ca change tout", expanded=False):
    st.markdown("""
- **Distance euclidienne** : compare les courbes **point a point**, au meme instant. Rigide :
  deux foyers avec exactement la meme forme de pic mais decale de 30 minutes (l'un dine a 19h,
  l'autre a 19h30) seront consideres comme tres differents, alors que leur *comportement* est identique.
- **DTW (Dynamic Time Warping)** : autorise des **decalages temporels** en "etirant" ou
  "compressant" localement l'axe du temps pour aligner les points qui se ressemblent, meme
  s'ils ne tombent pas exactement au meme creneau. Deux foyers qui dinent a 19h et 20h30
  auront une distance DTW faible car le *pic* est reconnu, meme decale.
- **Consequence pratique** : le DTW est plus couteux a calculer (recherche du meilleur
  alignement) mais capture mieux des habitudes de vie qui varient legerement en horaire
  d'un foyer a l'autre — exactement le type de variabilite attendu ici (heure de repas,
  heure de coucher...).
""")

st.caption(
    "Le calcul DTW est quadratique (O(n²)) : on travaille donc sur un **echantillon** de foyers, "
    "ce qui est legitime a condition de le justifier (voir parametre 'taille de l'echantillon' ci-contre)."
)

if not TSLEARN_AVAILABLE:
    st.warning(
        "⚠️ La librairie **tslearn** n'est pas disponible dans cet environnement. "
        "Cette page necessite `pip install tslearn` pour fonctionner "
        "(K-means DTW, CAH sur matrice DTW, K-Shape). "
        "Les autres pages du dashboard restent utilisables normalement."
    )
    st.stop()

data_dir = st.session_state.get("data_dir", "data")
status = dataset_status(data_dir)
if not status["ready"]:
    st.error("Donnees non trouvees. Retourne a l'accueil pour verifier le dossier de donnees.")
    st.stop()

# ---------------------------------------------------------------- Parametres
st.sidebar.header("Parametres")
year = st.sidebar.number_input("Annee", min_value=2011, max_value=2014, value=2013)
month = st.sidebar.slider("Mois d'analyse", 1, 12, 1)
max_blocks = st.sidebar.slider("Nb de blocks a charger", 5, 112, 30,
                                help="Reduit par defaut car le calcul DTW est couteux.")
sample_size = st.sidebar.slider("Taille de l'echantillon de foyers (DTW)", 50, 1000, 300, 50,
                                 help="Le calcul de la matrice DTW est en O(n^2) : garder un echantillon raisonnable (ex: 500-1000, cf. consigne du projet).")

households = load_households(data_dir)
df_raw = load_hhblock_month(data_dir, year, month, max_blocks=max_blocks)
if df_raw is None or df_raw.empty:
    st.warning("Aucune donnee pour cette periode.")
    st.stop()

df = filter_complete_households(df_raw, min_completion=1.0)
present_hh_cols = [c for c in HH_COLS if c in df.columns]
n_days_expected = df["day"].dt.days_in_month.iloc[0] if len(df) else 0
st.caption(
    f"Verification : {len(df['LCLid'].unique())} foyers possedent bien leurs "
    f"{n_days_expected} x {len(present_hh_cols)} = {n_days_expected * len(present_hh_cols)} mesures "
    f"attendues sur le mois (foyers incomplets deja exclus)."
)

profile = household_daily_profile(df)
st.info(f"{len(profile)} foyers complets disponibles pour {year}-{month:02d}.")

X_scaled, kept_index = prepare_series(profile, present_hh_cols, sample_size=sample_size)
st.success(f"Echantillon utilise pour le DTW : **{len(kept_index)} foyers** (sur {len(profile)} disponibles).")

k = st.slider("Nombre de clusters K", 2, 6, 2)

# ---------------------------------------------------------------- Calcul des 3 methodes
st.header("1. Comparaison des 3 methodes bases sur la forme")
run = st.button("Lancer le clustering (K-means DTW + CAH DTW + K-Shape)", type="primary")

if run:
    with st.spinner("Calcul de la matrice de distances DTW (peut prendre du temps)..."):
        dist_matrix = dtw_distance_matrix(X_scaled)

    with st.spinner("K-means DTW..."):
        labels_km, _ = run_kmeans_dtw(X_scaled, k)
    with st.spinner("CAH sur matrice DTW..."):
        labels_cah, Z = run_cah_on_distance_matrix(dist_matrix, k)
    with st.spinner("K-Shape..."):
        labels_ks, _ = run_kshape(X_scaled, k)

    st.session_state["approcheA_results"] = {
        "labels_km": labels_km, "labels_cah": labels_cah, "labels_ks": labels_ks,
        "dist_matrix": dist_matrix, "kept_index": kept_index, "k": k,
    }

if "approcheA_results" in st.session_state:
    res = st.session_state["approcheA_results"]
    labels_km, labels_cah, labels_ks = res["labels_km"], res["labels_cah"], res["labels_ks"]
    dist_matrix, kept_index = res["dist_matrix"], res["kept_index"]

    sil_km = silhouette_on_distance(dist_matrix, labels_km)
    sil_cah = silhouette_on_distance(dist_matrix, labels_cah)
    sil_ks = silhouette_on_distance(dist_matrix, labels_ks)

    quality_df = pd.DataFrame({
        "Methode": ["K-means DTW", "CAH DTW", "K-Shape"],
        "Silhouette (distance DTW)": [sil_km, sil_cah, sil_ks],
    })
    st.dataframe(quality_df, width='stretch')

    st.subheader("Accord entre methodes (Adjusted Rand Index)")
    ari_matrix = compare_methods_ari({"K-means DTW": labels_km, "CAH DTW": labels_cah, "K-Shape": labels_ks})
    st.dataframe(ari_matrix.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                 width='stretch')
    st.caption(
        "Un ARI proche de 0 entre methodes indique une faible convergence : les 3 algorithmes "
        "ne 'voient' pas exactement les memes groupes, meme si le K retenu est identique. "
        "C'est l'un des 4 criteres de robustesse d'une typologie (cf. page Synthese)."
    )

    # ------------------------------------------------------------ Detail par methode
    st.header("2. Detail par methode")
    method_choice = st.radio("Methode a explorer", ["K-means DTW", "CAH DTW", "K-Shape"], horizontal=True)
    labels_map = {"K-means DTW": labels_km, "CAH DTW": labels_cah, "K-Shape": labels_ks}
    labels = labels_map[method_choice]

    profile_sample = profile.loc[kept_index]
    portrait = cluster_profile_table(profile_sample, labels, present_hh_cols)
    st.dataframe(portrait, width='stretch')

    half_hours = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)][:len(present_hh_cols)]
    prof_c = profile_sample.copy()
    prof_c["cluster"] = labels
    mean_curves = prof_c.groupby("cluster")[present_hh_cols].mean().T
    mean_curves.index = half_hours
    mean_curves.columns = [f"Cluster {c}" for c in mean_curves.columns]
    fig_curves = px.line(mean_curves, labels={"index": "Heure", "value": "kWh (z-score)", "variable": "Cluster"},
                          title=f"Courbes moyennes par cluster — {method_choice}")
    fig_curves.update_layout(xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
    st.plotly_chart(fig_curves, width='stretch')

    X_flat = X_scaled.reshape(X_scaled.shape[0], -1)
    coords, var_ratio = pca_2d(X_flat)
    pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    pca_df["cluster"] = labels.astype(str)
    fig_pca = px.scatter(pca_df, x="PC1", y="PC2", color="cluster",
                          title=f"Projection ACP ({method_choice}) — variance expliquee {var_ratio.sum():.0%}")
    st.plotly_chart(fig_pca, width='stretch')

    # ------------------------------------------------------------ Lien ACORN
    if households is not None:
        st.header("3. Lien avec le profil ACORN")
        from utils.stats_utils import chi2_cramers_v, interpret_cramers_v, interpret_p
        info_sub = households.drop_duplicates(subset="LCLid").set_index("LCLid").reindex(kept_index)
        info_sub["cluster"] = labels
        acorn_col_name = next((c for c in ["Acorn_grouped", "Acorn_category"] if c in info_sub.columns), None)
        if acorn_col_name:
            valid = info_sub[[acorn_col_name, "cluster"]].dropna()
            if valid[acorn_col_name].nunique() > 1 and valid["cluster"].nunique() > 1:
                try:
                    r = chi2_cramers_v(valid[acorn_col_name], valid["cluster"])
                    st.dataframe(r["crosstab"], width='stretch')
                    c1, c2 = st.columns(2)
                    c1.metric("p-value", f"{r['p_value']:.4f} ({interpret_p(r['p_value'])})")
                    c2.metric("V de Cramer", f"{r['cramers_v']:.3f} ({interpret_cramers_v(r['cramers_v'])})")
                except ValueError as e:
                    st.warning(
                        f"Test du chi2 non calculable sur cet echantillon ({e}). "
                        "Cela arrive frequemment avec un petit echantillon : certaines categories "
                        "ACORN n'ont aucun representant dans un cluster. Essaie d'augmenter la "
                        "taille de l'echantillon (parametre dans la barre laterale)."
                    )
            else:
                st.info("Pas assez de variabilite (categories ACORN ou clusters) pour tester l'association sur cet echantillon.")
        else:
            st.info("Colonne Acorn_grouped/Acorn_category absente de informations_households.csv")
st.header("4. Stabilite temporelle (ARI, K-means DTW)")
st.caption("Recalcule le clustering sur un second mois, pour les foyers communs a l'echantillon.")
compare_month_a = st.selectbox("Mois de comparaison", [m for m in range(1, 13) if m != month], index=0, key="compare_month_a")
if st.button("Tester la stabilite"):
    df_raw2 = load_hhblock_month(data_dir, year, compare_month_a, max_blocks=max_blocks)
    if df_raw2 is None or df_raw2.empty:
        st.warning("Pas de donnees pour le mois de comparaison.")
    else:
        df2 = filter_complete_households(df_raw2, min_completion=1.0)
        profile2 = household_daily_profile(df2)
        common_ids = kept_index.intersection(profile2.index)
        if len(common_ids) < 20:
            st.warning(f"Trop peu de foyers communs entre les deux mois ({len(common_ids)}).")
        else:
            X1_common, _ = prepare_series(profile.loc[common_ids], present_hh_cols, sample_size=None)
            X2_common, _ = prepare_series(profile2.loc[common_ids], present_hh_cols, sample_size=None)
            labels1, _ = run_kmeans_dtw(X1_common, k, max_iter=10)
            labels2, _ = run_kmeans_dtw(X2_common, k, max_iter=10)
            from sklearn.metrics import adjusted_rand_score
            ari = adjusted_rand_score(labels1, labels2)
            st.metric(f"ARI entre {year}-{month:02d} et {year}-{compare_month_a:02d}", f"{ari:.3f}",
                      help="Proche de 1 = typologie stable dans le temps.")

if "approcheA_results" not in st.session_state:
    st.info("Configure les parametres puis clique sur le bouton pour lancer le clustering DTW.")