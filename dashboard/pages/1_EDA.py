import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    dataset_status, load_households, load_weather, load_holidays,
    load_hhblock_month, filter_complete_households, household_daily_profile,
    add_calendar_features, HH_COLS,
    monthly_availability_summary, household_completion_for_month,
    household_weather_correlation, flag_weather_sensitive,
)

st.set_page_config(page_title="EDA - Smart Meters", page_icon="📊", layout="wide")
st.title("📊 Analyse exploratoire (EDA)")

data_dir = st.session_state.get("data_dir", "data")
status = dataset_status(data_dir)

if not status["ready"]:
    st.error("Donnees non trouvees. Retourne a l'accueil pour verifier le dossier de donnees.")
    st.stop()

households = load_households(data_dir)
weather = load_weather(data_dir)
holidays = load_holidays(data_dir)

# ==================================================================
# 0. CHOIX DE LA PERIODE D'ETUDE
# ==================================================================
st.header("0. Volumetrie et choix de la periode d'etude")
st.caption(
    "Le dataset couvre novembre 2011 a fevrier 2014. Avant de choisir un mois pour le clustering, "
    "on verifie quel mois maximise le nombre de foyers avec des donnees completes."
)

with st.expander("🔎 Scanner la disponibilite des donnees mois par mois (peut prendre du temps)"):
    scan_blocks = st.slider("Nb de blocks a utiliser pour ce scan (reduire = plus rapide)", 5, 112, 20, key="scan_blocks")
    default_periods = [(2011, m) for m in range(11, 13)] + \
                       [(2012, m) for m in range(1, 13)] + \
                       [(2013, m) for m in range(1, 13)] + \
                       [(2014, m) for m in range(1, 3)]
    if st.button("Lancer le scan de disponibilite"):
        summary = monthly_availability_summary(data_dir, tuple(default_periods), min_completion=1.0, max_blocks=scan_blocks)
        st.session_state["availability_summary"] = summary

    if "availability_summary" in st.session_state:
        summary = st.session_state["availability_summary"]
        fig_avail = px.bar(summary, x="periode", y="n_foyers_complets",
                            title="Nombre de foyers avec donnees completes, par mois")
        st.plotly_chart(fig_avail, width='stretch')
        st.dataframe(summary, width='stretch', hide_index=True)
        st.caption(
            "Le mois retenu pour les approches A et B doit maximiser `n_foyers_complets` "
            "tout en restant un mois calendaire plein (pas de trou de collecte)."
        )

st.sidebar.header("Parametres EDA")
year = st.sidebar.number_input("Annee", min_value=2011, max_value=2014, value=2013)
month = st.sidebar.slider("Mois", 1, 12, 1)
max_blocks = st.sidebar.slider(
    "Nb de blocks a charger (debug/rapidite)", min_value=5, max_value=112, value=112,
    help="Reduire pour tester rapidement sur un echantillon de foyers avant de charger tout le dataset."
)

df = load_hhblock_month(data_dir, year, month, max_blocks=max_blocks)
if df is None or df.empty:
    st.warning("Aucune donnee pour cette periode. Essaie un autre mois/annee.")
    st.stop()

df = add_calendar_features(df, holidays)
present_hh_cols = [c for c in HH_COLS if c in df.columns]

# ==================================================================
# 1. QUALITE DES DONNEES SUR LE MOIS SELECTIONNE
# ==================================================================
st.header("1. Qualite des donnees — mois selectionne")
completion = household_completion_for_month(df)
n_households = df["LCLid"].nunique()
n_days = df["day"].dt.date.nunique()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Foyers observes", f"{n_households:,}")
c2.metric("Jours couverts", n_days)
c3.metric("Lignes (foyer x jour)", f"{len(df):,}")
c4.metric("Foyers a 100% complets", f"{(completion >= 1.0).sum():,} ({(completion>=1.0).mean():.0%})")

fig_completion = px.histogram(completion, nbins=40, labels={"value": "Taux de remplissage"})
fig_completion.update_layout(showlegend=False, xaxis_title="Taux de remplissage sur le mois", yaxis_title="Nombre de foyers")
st.plotly_chart(fig_completion, width='stretch')
st.caption(
    "Cette distribution justifie le seuil de completude choisi pour filtrer les foyers "
    "avant le clustering (Approches A et B) : on exclut les foyers trop incomplets plutot "
    "que d'imputer des valeurs qui fausseraient la forme de leur courbe."
)

st.divider()

# ==================================================================
# 2. DISTRIBUTIONS ET VALEURS ABERRANTES
# ==================================================================
st.header("2. Distributions et valeurs aberrantes")
col1, col2 = st.columns(2)

daily_total = df[present_hh_cols].sum(axis=1)
halfhourly_values = df[present_hh_cols].values.flatten()
halfhourly_values = halfhourly_values[~np.isnan(halfhourly_values)]

with col1:
    st.subheader("Consommation quotidienne")
    fig_h1 = px.histogram(daily_total, nbins=60, labels={"value": "kWh / jour"})
    fig_h1.update_layout(showlegend=False)
    st.plotly_chart(fig_h1, width='stretch')
    fig_b1 = px.box(daily_total, points=False, labels={"value": "kWh / jour"})
    st.plotly_chart(fig_b1, width='stretch')

with col2:
    st.subheader("Consommation demi-horaire")
    sample_vals = np.random.choice(halfhourly_values, size=min(200_000, len(halfhourly_values)), replace=False)
    fig_h2 = px.histogram(sample_vals, nbins=60, labels={"value": "kWh / creneau"})
    fig_h2.update_layout(showlegend=False)
    st.plotly_chart(fig_h2, width='stretch')
    fig_b2 = px.box(sample_vals, points=False, labels={"value": "kWh / creneau"})
    st.plotly_chart(fig_b2, width='stretch')

q1, q99 = daily_total.quantile([0.01, 0.99])
n_extreme = ((daily_total < q1) | (daily_total > q99)).sum()
c1, c2, c3 = st.columns(3)
c1.metric("Mediane (quotidien)", f"{daily_total.median():.2f} kWh")
c2.metric("P99 (quotidien)", f"{daily_total.quantile(0.99):.2f} kWh")
c3.metric("Obs. hors [P1, P99]", f"{n_extreme} ({n_extreme/len(daily_total):.1%})")
st.caption(
    "Distribution fortement asymetrique a droite. **Choix retenu : ne pas exclure ces valeurs extremes**, "
    "car elles correspondent a des foyers reellement plus consommateurs (gros equipements, chauffage "
    "electrique, familles nombreuses) et non a des erreurs de capteur. Elles seront neutralisees "
    "naturellement par la normalisation z-score appliquee avant clustering (on compare des formes, pas des volumes)."
)

st.divider()

# ==================================================================
# 3. COURBES DE CHARGE MOYENNES
# ==================================================================
st.header("3. Courbes de charge moyennes")
half_hours = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)][:len(present_hh_cols)]

mean_curve = df[present_hh_cols].mean(axis=0)
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=half_hours, y=mean_curve.values, mode="lines", fill="tozeroy", name="Moyenne"))
fig2.update_layout(title="Courbe de charge moyenne globale",
                    xaxis_title="Heure", yaxis_title="kWh (moyenne par creneau)",
                    xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
st.plotly_chart(fig2, width='stretch')
peak_slot = mean_curve.idxmax()
st.caption(f"Pic de consommation moyen sur le creneau **{peak_slot}** — profil typique avec double pointe matin/soir.")

st.subheader("Par jour de la semaine")
weekday_labels = {0: "Lundi", 1: "Mardi", 2: "Mercredi", 3: "Jeudi", 4: "Vendredi", 5: "Samedi", 6: "Dimanche"}
df["weekday_label"] = df["weekday"].map(weekday_labels)
curve_by_weekday = df.groupby("weekday_label")[present_hh_cols].mean().reindex(list(weekday_labels.values())).T
curve_by_weekday.index = half_hours
fig3b = px.line(curve_by_weekday, labels={"index": "Heure", "value": "kWh", "variable": "Jour"})
fig3b.update_layout(xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
st.plotly_chart(fig3b, width='stretch')

st.subheader("Comparaison entre plusieurs mois (effet saison)")
compare_months = st.multiselect("Mois a comparer (meme annee)", list(range(1, 13)),
                                 default=sorted(set([1, month, 7])))
if len(compare_months) >= 2:
    curves = {}
    for m in compare_months:
        dfm = load_hhblock_month(data_dir, year, m, max_blocks=max_blocks)
        if dfm is not None and not dfm.empty:
            cols_m = [c for c in HH_COLS if c in dfm.columns]
            curves[f"{year}-{m:02d}"] = dfm[cols_m].mean(axis=0).values
    if curves:
        max_len = max(len(v) for v in curves.values())
        comp_df = pd.DataFrame(curves, index=half_hours[:max_len])
        fig_season = px.line(comp_df, labels={"index": "Heure", "value": "kWh", "variable": "Mois"},
                              title="Courbe moyenne par mois")
        fig_season.update_layout(xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
        st.plotly_chart(fig_season, width='stretch')
        st.caption("Effet saison attendu : plateau plus haut et plus long en hiver, plus bas en ete.")

st.divider()

# ==================================================================
# 4. EFFET METEO + FOYERS "CHAUFFAGE ELECTRIQUE"
# ==================================================================
st.header("4. Effet meteo et foyers a conso anti-correlee a la temperature")
if weather is not None:
    daily_conso = df.assign(total=df[present_hh_cols].sum(axis=1)).groupby(df["day"].dt.date)["total"].mean()
    daily_conso.index = pd.to_datetime(daily_conso.index)
    w = weather.set_index("date")
    temp_col = "temperatureMax" if "temperatureMax" in w.columns else w.select_dtypes("number").columns[0]
    merged_w = pd.DataFrame({"conso": daily_conso}).join(w[[temp_col]], how="inner")

    if len(merged_w) > 2:
        corr_global = merged_w["conso"].corr(merged_w[temp_col])
        fig4 = px.scatter(merged_w, x=temp_col, y="conso", trendline="ols",
                           labels={temp_col: "Temperature max (°C)", "conso": "Conso moyenne du parc (kWh/jour)"},
                           title="Consommation moyenne du parc vs temperature")
        st.plotly_chart(fig4, width='stretch')
        st.metric("Correlation globale temperature / consommation", f"{corr_global:.2f}")

        st.subheader("Foyers individuellement sensibles a la temperature")
        st.caption(
            "On calcule, pour CHAQUE foyer, la correlation entre sa consommation quotidienne et la "
            "temperature du jour. Une correlation fortement negative = la conso augmente quand il fait "
            "froid = signature d'un chauffage electrique. Ces foyers peuvent constituer, a eux seuls, "
            "un profil de consommation distinct dans le clustering."
        )
        threshold = st.slider("Seuil de correlation pour flaguer un foyer 'chauffage electrique'", -0.9, 0.0, -0.3, 0.05)
        corr_df = household_weather_correlation(df, weather)
        flagged = flag_weather_sensitive(corr_df, threshold=threshold)

        fig5 = px.histogram(flagged, x="temp_corr", nbins=50, color="chauffage_electrique_probable",
                             labels={"temp_corr": "Correlation conso / temperature (par foyer)"})
        fig5.add_vline(x=threshold, line_dash="dash", line_color="red")
        st.plotly_chart(fig5, width='stretch')

        n_flagged = flagged["chauffage_electrique_probable"].sum()
        st.metric("Foyers probablement chauffage electrique", f"{n_flagged} ({n_flagged/len(flagged):.1%})")

        if n_flagged > 0:
            flagged_ids = flagged.loc[flagged["chauffage_electrique_probable"], "LCLid"]
            profile_flagged = household_daily_profile(df[df["LCLid"].isin(flagged_ids)])
            profile_others = household_daily_profile(df[~df["LCLid"].isin(flagged_ids)])
            comp = pd.DataFrame({
                "Chauffage electrique probable": profile_flagged[present_hh_cols].mean(),
                "Autres foyers": profile_others[present_hh_cols].mean(),
            })
            comp.index = half_hours
            fig6 = px.line(comp, labels={"index": "Heure", "value": "kWh", "variable": "Groupe"},
                            title="Courbe moyenne : foyers chauffage electrique vs autres")
            fig6.update_layout(xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
            st.plotly_chart(fig6, width='stretch')
    else:
        st.info("Pas assez de jours communs entre meteo et consommation sur cette periode pour un calcul fiable.")
else:
    st.info("Fichier meteo non trouve : cette section sera activee une fois `weather_daily_darksky.csv` disponible.")

st.divider()

# ==================================================================
# 5. EFFET CALENDRIER
# ==================================================================
st.header("5. Effet calendrier : semaine / week-end / jour ferie")
curve_by_daytype = df.groupby("day_type")[present_hh_cols].mean().T
curve_by_daytype.index = half_hours
fig7 = px.line(curve_by_daytype, labels={"index": "Heure", "value": "kWh", "variable": "Type de jour"})
fig7.update_layout(xaxis=dict(tickmode="array", tickvals=half_hours[::4]))
st.plotly_chart(fig7, width='stretch')

st.divider()

# ==================================================================
# 6. PREMIER REGARD ACORN
# ==================================================================
st.header("6. Premier regard : la consommation differe-t-elle deja par ACORN ?")
if households is not None:
    acorn_col = next((c for c in ["Acorn_grouped", "Acorn_category"] if c in households.columns), None)
    if acorn_col:
        hh_ids = df["LCLid"].unique()
        sub_info = households[households["LCLid"].isin(hh_ids)][["LCLid", acorn_col]]
        daily_by_hh = df.assign(total=df[present_hh_cols].sum(axis=1)).groupby("LCLid")["total"].mean().rename("conso_moy_jour")
        merged_acorn = sub_info.merge(daily_by_hh, on="LCLid", how="inner")

        fig8 = px.box(merged_acorn, x=acorn_col, y="conso_moy_jour",
                      labels={acorn_col: "Categorie ACORN", "conso_moy_jour": "Conso moyenne quotidienne (kWh)"},
                      title="Consommation quotidienne moyenne par categorie ACORN")
        st.plotly_chart(fig8, width='stretch')

        summary_acorn = merged_acorn.groupby(acorn_col)["conso_moy_jour"].agg(["mean", "median", "count"])
        st.dataframe(summary_acorn, width='stretch')

        from scipy import stats as scipy_stats
        groups = [g["conso_moy_jour"].values for _, g in merged_acorn.groupby(acorn_col) if len(g) > 1]
        if len(groups) >= 2:
            f_stat, p_val = scipy_stats.f_oneway(*groups)
            st.metric("ANOVA (differences entre categories ACORN)", f"F={f_stat:.2f}, p={p_val:.4f}")
            st.caption(
                "p < 0.05 indique une difference statistiquement significative de consommation moyenne "
                "entre categories ACORN — mais cela ne dit rien sur la FORME de la courbe, ce que le "
                "clustering (Approches A et B) va explorer plus finement."
            )
    else:
        st.info("Colonne Acorn_category non trouvee dans informations_households.csv")
else:
    st.info("Fichier households non trouve.")