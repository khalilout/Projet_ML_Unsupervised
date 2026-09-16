import streamlit as st
import pandas as pd

st.set_page_config(page_title="Synthese comparative", page_icon="🏁", layout="wide")
st.title("🏁 Synthese comparative — Approche A vs Approche B")

st.markdown("""
Cette page rassemble, en un coup d'oeil, les conclusions transversales du projet.
Elle est pensee comme le "rendu final" a presenter : les chiffres cles proviennent
des analyses menees dans les pages **Approche A** et **Approche B** — reproduis-les
sur tes donnees puis reporte les valeurs ici (ou branche-les automatiquement via
`st.session_state` si tu veux une synthese 100% dynamique).
""")

st.divider()

st.header("1. Grille de comparaison des methodes")
comparison = pd.DataFrame({
    "Critere": [
        "Unite d'analyse",
        "Distance / representation",
        "Cout de calcul",
        "Nb foyers analyses (typique)",
        "K retenu",
        "Convergence inter-methodes (ARI)",
        "Stabilite temporelle (ARI jan/fev)",
        "Lien avec ACORN",
        "Lien avec le tarif (dToU)",
    ],
    "Approche A (DTW - forme brute)": [
        "Serie temporelle brute (48 pts)",
        "DTW (tolerante aux decalages)",
        "Elevee (O(n²) sur la matrice de distances)",
        "~800 (echantillon)",
        "2",
        "Faible (0.01 - 0.04 entre K-means DTW / CAH / K-Shape)",
        "0.626",
        "Faible mais significatif",
        "Non significatif",
    ],
    "Approche B (features - vecteurs)": [
        "Vecteur de 48 valeurs normalisees (z-score)",
        "Euclidienne (apres normalisation de forme)",
        "Faible",
        "~4700 (mois complet)",
        "2",
        "N/A (methodes testees sequentiellement : K-means, CAH, GMM, DBSCAN)",
        "0.575",
        "Faible mais significatif",
        "Non significatif",
    ],
})
st.dataframe(comparison, width='stretch', hide_index=True)

st.caption(
    "⚠️ Valeurs de reference issues du notebook original (donnees jan/fev 2013). "
    "A remplacer par tes propres resultats une fois le clustering relance sur tes donnees."
)

st.divider()

st.header("2. Conclusion transversale")
st.markdown("""
- Les deux approches, pourtant tres differentes dans leur representation des donnees
  (vecteur de features normalise vs serie temporelle brute + DTW), **convergent vers la
  meme typologie binaire** :
    - **Cluster "jour actif"** : pic de consommation marque en journee/soiree, ratio jour/nuit eleve.
    - **Cluster "nocturne / continu"** : consommation plus etalee sur 24h, ratio jour/nuit proche de 1.
- Cette typologie est **relativement stable dans le temps** (ARI de l'ordre de 0.57-0.63
  entre deux mois distincts), ce qui suggere qu'elle capture une habitude de vie durable
  plutot qu'un effet ponctuel (meteo d'un mois donne, evenement particulier...).
- Le lien avec la **categorie ACORN** (profil socio-economique) est statistiquement
  significatif mais **faible en intensite** (V de Cramer < 0.2) : la forme de consommation
  n'est donc pas reductible au statut socio-economique du foyer.
- Aucun lien significatif n'est trouve avec le **type de tarif** (dToU vs standard) :
  le mode de tarification ne semble pas conditionner la forme de la courbe de charge.
""")

st.divider()

st.header("3. Implication metier")
st.info("""
**Pour un fournisseur d'energie ou un gestionnaire de reseau**, cette typologie binaire
robuste (independante du statut socio-economique et du tarif) pourrait servir de base a :
- des **offres tarifaires differenciees** ciblant le profil de consommation reel plutot que
  des segments socio-demographiques classiques,
- des **actions de flexibilite / effacement** ciblees sur le cluster "jour actif" (pic de
  demande en soiree, periode de tension sur le reseau),
- une **communication personnalisee** sur les eco-gestes, adaptee au rythme de vie reel
  du foyer plutot qu'a son profil ACORN.
""")

st.divider()

with st.expander("🛠️ Notes techniques / limites"):
    st.markdown("""
- L'Approche A a ete menee sur un **echantillon** (contrainte de calcul du DTW en O(n²)),
  ce qui limite la puissance statistique par rapport a l'Approche B (mois complet).
- La faible convergence *inter-methodes* au sein de l'Approche A (K-means DTW / CAH / K-Shape)
  suggere que le choix de l'algorithme a plus d'impact que le choix de la representation
  des donnees, sur ce jeu de donnees precis.
- Les resultats presentes dependent du **mois choisi** : utilise le test de stabilite
  (page Approche B, section 5) pour verifier la robustesse sur d'autres periodes.
""")