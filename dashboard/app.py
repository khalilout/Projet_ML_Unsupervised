import streamlit as st
from utils.data_loader import dataset_status


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


st.set_page_config(
    page_title="London Smart Meters - Clustering",
    page_icon="⚡",
    layout="wide",
)

if "data_dir" not in st.session_state:
    st.session_state["data_dir"] = "../data"

st.sidebar.title("⚡ Smart Meters Clustering")
st.session_state["data_dir"] = st.sidebar.text_input(
    "Dossier des donnees",
    value=st.session_state["data_dir"],
    help="Chemin vers le dossier contenant hhblock_dataset/, informations_households.csv, "
         "weather_daily_darksky.csv, uk_bank_holidays.csv",
)
st.sidebar.caption("Place ici le dossier telecharge depuis Kaggle (ou un lien monte depuis Drive).")

status = dataset_status(st.session_state["data_dir"])

st.title("⚡ Typologie des foyers londoniens par leur courbe de charge")
st.caption("Projet ML non-supervise — London Smart Meters (Kaggle) — Approche A (DTW) vs Approche B (features)")

st.markdown("""
Ce tableau de bord reproduit et rend explorable l'ensemble du projet de clustering
non-supervise mene sur les donnees de compteurs intelligents de Londres :

- **EDA** : volumetrie, distributions, courbe de charge moyenne, effets saison / calendrier / meteo
- **Approche B (features)** : clustering sur les 48 valeurs moyennes normalisees (K-means, CAH, GMM, DBSCAN)
- **Approche A (DTW)** : clustering sur la forme temporelle brute avec distance DTW (K-means DTW, CAH, K-Shape)
- **Synthese comparative** : convergence entre les deux approches, robustesse, lien avec le profil socio-economique (ACORN) et le type de tarif
""")

st.divider()

col1, col2, col3, col4 = st.columns(4)

def status_badge(ok: bool) -> str:
    return "✅ trouve" if ok else "⚠️ manquant"

with col1:
    st.metric("Blocs hhblock (demi-heure)", status["hhblock"]["n_files"] if status["hhblock"]["found"] else 0)
    st.caption(status_badge(status["hhblock"]["found"]))
with col2:
    st.metric("Fichier households", "1" if status["households"]["found"] else 0)
    st.caption(status_badge(status["households"]["found"]))
with col3:
    st.metric("Fichier meteo", "1" if status["weather"]["found"] else 0)
    st.caption(status_badge(status["weather"]["found"]))
with col4:
    st.metric("Jours feries UK", "1" if status["holidays"]["found"] else 0)
    st.caption(status_badge(status["holidays"]["found"]))

st.divider()

if status["ready"]:
    st.success(
        "Donnees minimales detectees (hhblock + households). "
        "Utilise le menu a gauche pour naviguer entre les pages d'analyse."
    )
else:
    st.warning(
        "Aucune donnee complete detectee pour l'instant.\n\n"
        "**Structure attendue** dans le dossier indique ci-dessus :\n"
        "```\n"
        "data/\n"
        " ├─ hhblock_dataset/hhblock_dataset/block_0.csv ... block_109.csv\n"
        " ├─ informations_households.csv\n"
        " ├─ weather_daily_darksky.csv\n"
        " └─ uk_bank_holidays.csv\n"
        "```\n"
        "Une fois le dossier place (ou le lien Drive monte), rafraichis la page : "
        "les pages EDA / Approche A / Approche B s'activeront automatiquement."
    )

with st.expander("📄 A propos du projet"):
    st.markdown("""
**Code source complet (notebooks EDA, Approche A, Approche B)** : [github.com/khalilout/Projet_ML_Unsupervised](https://github.com/khalilout/Projet_ML_Unsupervised)

**Source des donnees** : [London Smart Meters — Kaggle](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)

**Question metier** : peut-on regrouper les foyers en typologies distinctes a partir de la seule
*forme* de leur courbe de consommation electrique (independamment du volume consomme) ?

**Principaux resultats du projet original** :
- Une typologie **binaire** robuste emerge dans les deux approches : profil *"jour actif"*
  (pic marque en journee/soiree) vs profil *"nocturne / continu"* (consommation plus etalee).
- Cette typologie est **stable dans le temps** (ARI ~0.57-0.63 entre deux mois distincts).
- Elle est **peu liee** au profil socio-economique (ACORN) et **pas liee** au type de tarif (dToU vs standard) :
  la forme de consommation semble davantage relever d'habitudes de vie que de la categorie socio-economique.
""")