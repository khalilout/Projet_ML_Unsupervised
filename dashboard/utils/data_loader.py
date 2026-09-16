import os
import glob
import numpy as np
import pandas as pd
import streamlit as st

HH_COLS = [f"hh_{i}" for i in range(48)]


def _find(data_dir, patterns):
    """Cherche le premier fichier correspondant a l'une des patterns (glob)."""
    for p in patterns:
        matches = sorted(glob.glob(os.path.join(data_dir, p)))
        if matches:
            return matches
    return []


def dataset_status(data_dir: str) -> dict:
    """Renvoie un etat des lieux des fichiers trouves, pour affichage dans l'UI."""
    status = {}
    hh_files = _find(data_dir, [
        "hhblock_dataset/hhblock_dataset/block_*.csv",
        "hhblock_dataset/block_*.csv",
        "**/block_*.csv",
    ])
    status["hhblock"] = {"found": len(hh_files) > 0, "n_files": len(hh_files), "paths": hh_files}

    info_files = _find(data_dir, ["informations_households.csv", "**/informations_households.csv"])
    status["households"] = {"found": len(info_files) > 0, "path": info_files[0] if info_files else None}

    weather_files = _find(data_dir, ["weather_daily_darksky.csv", "**/weather_daily_darksky.csv"])
    status["weather"] = {"found": len(weather_files) > 0, "path": weather_files[0] if weather_files else None}

    holiday_files = _find(data_dir, ["uk_bank_holidays.csv", "**/uk_bank_holidays.csv"])
    status["holidays"] = {"found": len(holiday_files) > 0, "path": holiday_files[0] if holiday_files else None}

    status["ready"] = status["hhblock"]["found"] and status["households"]["found"]
    return status


@st.cache_data(show_spinner=False)
def load_households(data_dir: str) -> pd.DataFrame | None:
    files = _find(data_dir, ["informations_households.csv", "**/informations_households.csv"])
    if not files:
        return None
    df = pd.read_csv(files[0])
    return df


@st.cache_data(show_spinner=False)
def load_weather(data_dir: str) -> pd.DataFrame | None:
    files = _find(data_dir, ["weather_daily_darksky.csv", "**/weather_daily_darksky.csv"])
    if not files:
        return None
    df = pd.read_csv(files[0])
    time_col = "time" if "time" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[time_col]).dt.date
    df["date"] = pd.to_datetime(df["date"])
    # Le fichier meteo peut contenir plusieurs lignes pour la meme date (doublons de collecte) :
    # on agrege par moyenne pour garantir une date = une ligne.
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df.groupby("date", as_index=False)[numeric_cols].mean()
    return df


@st.cache_data(show_spinner=False)
def load_holidays(data_dir: str) -> pd.DataFrame | None:
    files = _find(data_dir, ["uk_bank_holidays.csv", "**/uk_bank_holidays.csv"])
    if not files:
        return None
    df = pd.read_csv(files[0])
    date_col = [c for c in df.columns if "holiday" in c.lower() or "date" in c.lower()]
    date_col = date_col[0] if date_col else df.columns[0]
    df["date"] = pd.to_datetime(df[date_col])
    return df


@st.cache_data(show_spinner="Chargement des blocs hh (demi-heure)...")
def load_hhblock_month(data_dir: str, year: int, month: int, max_blocks: int | None = None) -> pd.DataFrame | None:
    """
    Charge uniquement les lignes du mois demande, en parcourant les fichiers
    block_*.csv un par un (pour ne pas saturer la memoire avec les ~3.5M lignes
    totales du dataset complet).
    """
    files = _find(data_dir, [
        "hhblock_dataset/hhblock_dataset/block_*.csv",
        "hhblock_dataset/block_*.csv",
        "**/block_*.csv",
    ])
    if not files:
        return None
    if max_blocks:
        files = files[:max_blocks]

    frames = []
    for f in files:
        try:
            chunk = pd.read_csv(f)
        except Exception:
            continue
        if "day" not in chunk.columns:
            continue
        chunk["day"] = pd.to_datetime(chunk["day"])
        mask = (chunk["day"].dt.year == year) & (chunk["day"].dt.month == month)
        sub = chunk.loc[mask]
        if len(sub):
            frames.append(sub)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    present_hh_cols = [c for c in HH_COLS if c in df.columns]
    df[present_hh_cols] = df[present_hh_cols].apply(pd.to_numeric, errors="coerce")
    return df


def filter_complete_households(df: pd.DataFrame, min_completion: float = 1.0) -> pd.DataFrame:
    """Ne garde que les foyers dont le taux de remplissage des 48 creneaux est suffisant,
    et sans jour manquant sur le mois."""
    present_hh_cols = [c for c in HH_COLS if c in df.columns]
    df = df.copy()
    df["completion"] = df[present_hh_cols].notna().mean(axis=1)
    df = df[df["completion"] >= min_completion]
    n_days = df["day"].dt.day.nunique() if len(df) else 0
    counts = df.groupby("LCLid")["day"].nunique()
    good_ids = counts[counts == n_days].index
    return df[df["LCLid"].isin(good_ids)].drop(columns=["completion"])


def household_daily_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Moyenne, par foyer, de la courbe de charge sur toutes les journees du mois
    -> une ligne = un foyer, 48 colonnes = les demi-heures moyennes."""
    present_hh_cols = [c for c in HH_COLS if c in df.columns]
    prof = df.groupby("LCLid")[present_hh_cols].mean()
    return prof


def zscore_rows(mat: np.ndarray) -> np.ndarray:
    """Normalisation z-score ligne par ligne (forme de la courbe, pas le volume)."""
    mu = mat.mean(axis=1, keepdims=True)
    sigma = mat.std(axis=1, keepdims=True)
    sigma[sigma == 0] = 1.0
    return (mat - mu) / sigma


def add_calendar_features(df: pd.DataFrame, holidays: pd.DataFrame | None) -> pd.DataFrame:
    df = df.copy()
    df["weekday"] = df["day"].dt.dayofweek
    df["is_weekend"] = df["weekday"].isin([5, 6])
    if holidays is not None:
        hol_dates = set(holidays["date"].dt.date)
        df["is_holiday"] = df["day"].dt.date.isin(hol_dates)
    else:
        df["is_holiday"] = False
    df["day_type"] = np.select(
        [df["is_holiday"], df["is_weekend"]],
        ["Ferie", "Week-end"],
        default="Semaine",
    )
    return df


# ------------------------------------------------------------------------
# Qualite des donnees / choix de la periode d'etude
# ------------------------------------------------------------------------

@st.cache_data(show_spinner="Analyse de la disponibilite des donnees par mois...")
def monthly_availability_summary(data_dir: str, year_month_list: tuple, min_completion: float = 1.0,
                                  max_blocks: int | None = None) -> pd.DataFrame:
    """
    Pour chaque (annee, mois) de la liste, calcule :
    - le nombre total de foyers observes,
    - le nombre de foyers "complets" (>= min_completion de remplissage sur le mois),
    - le taux de remplissage moyen.
    Sert a justifier le choix du mois d'etude (ex: janvier 2013).
    """
    rows = []
    for (y, m) in year_month_list:
        df = load_hhblock_month(data_dir, y, m, max_blocks=max_blocks)
        if df is None or df.empty:
            rows.append({"annee": y, "mois": m, "periode": f"{y}-{m:02d}",
                         "n_foyers": 0, "n_foyers_complets": 0, "remplissage_moyen": np.nan})
            continue
        present = [c for c in HH_COLS if c in df.columns]
        n_days = df["day"].dt.days_in_month.iloc[0]
        expected = n_days * len(present)
        g = df.groupby("LCLid")[present].apply(lambda x: x.notna().sum().sum()) / expected
        g = g.clip(upper=1.0)
        rows.append({
            "annee": y, "mois": m, "periode": f"{y}-{m:02d}",
            "n_foyers": int(g.shape[0]),
            "n_foyers_complets": int((g >= min_completion).sum()),
            "remplissage_moyen": float(g.mean()),
        })
    return pd.DataFrame(rows)


def household_completion_for_month(df: pd.DataFrame) -> pd.Series:
    """Taux de remplissage (0-1) par foyer, pour un mois deja charge."""
    present = [c for c in HH_COLS if c in df.columns]
    n_days = df["day"].dt.days_in_month.iloc[0] if len(df) else 30
    expected = n_days * len(present)
    g = df.groupby("LCLid")[present].apply(lambda x: x.notna().sum().sum()) / expected
    return g.clip(upper=1.0).rename("completion")


# ------------------------------------------------------------------------
# Effet meteo / foyers "chauffage electrique"
# ------------------------------------------------------------------------

def household_weather_correlation(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in HH_COLS if c in df.columns]
    daily = df.assign(total=df[present].sum(axis=1))
    pivot = daily.pivot_table(index="day", columns="LCLid", values="total", aggfunc="mean")

    w = weather.drop_duplicates(subset="date").set_index("date")
    temp_col = "temperatureMax" if "temperatureMax" in w.columns else w.select_dtypes("number").columns[0]
    temp_series = w[temp_col].reindex(pivot.index)

    corrs = pivot.corrwith(temp_series)
    out = corrs.rename("temp_corr").reset_index().rename(columns={"index": "LCLid"})
    return out.dropna()


def flag_weather_sensitive(corr_df: pd.DataFrame, threshold: float = -0.3) -> pd.DataFrame:
    """Marque les foyers dont conso et temperature sont anti-correlees au-dela du seuil."""
    out = corr_df.copy()
    out["chauffage_electrique_probable"] = out["temp_corr"] <= threshold
    return out