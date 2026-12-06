"""Table de modélisation : une ligne par demi-heure (UTC), cible = consommation France (MW).

Règle d'information : la prévision du jour J est émise la veille à 10 h (heure de Paris), comme la prévision J-1 de RTE.
Seules des valeurs connues à ce moment-là entrent dans les variables : consommation de J-2 et J-7 à la même heure,
calendrier, température (observée pour l'entraînement, prévue la veille pour l'évaluation honnête).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
VARIABLES = ["demi_heure", "jour_semaine", "jour_annee_sin", "jour_annee_cos", "ferie", "pont", "veille_ferie",
             "lendemain_ferie", "zones_vacances", "changement_heure", "temp", "temp_lisse_1j", "temp_lisse_3j",
             "chauffage", "clim", "conso_j2", "conso_j7", "conso_j7_jour", "conso_j14",
             # le même jour la semaine d'avant : le modèle prévoit l'évolution par rapport à J-7
             "temp_lisse_1j_j7", "temp_lisse_3j_j7", "dtemp_j7", "ferie_j7", "pont_j7", "zones_vacances_j7",
             "veille_ferie_j7", "lendemain_ferie_j7"]
COVID = ("2020-03-15", "2020-06-30")  # confinement : exclu de l'entraînement, comportement non reproductible


def table(temp="temp_obs", r=None, m=None, cal=None):
    """temp : 'temp_obs' (observée) ou 'temp_prevue' (prévue la veille, depuis 2022).
    r, m, cal : tables RTE / météo / calendrier (par défaut lues dans data/ ; l'API passe les siennes)."""
    r = pd.read_parquet(DATA / "rte.parquet") if r is None else r
    m = pd.read_parquet(DATA / "meteo.parquet") if m is None else m
    cal = pd.read_parquet(DATA / "calendrier.parquet") if cal is None else cal

    d = r.set_index("ts")[["conso", "rte_j1"]]
    # température horaire -> demi-heure par interpolation ; lissages exponentiels = inertie thermique des bâtiments
    t = m.set_index("ts")[temp].resample("30min").interpolate(limit=2)
    d = d.join(t.rename("temp"), how="left")
    d["temp_lisse_1j"] = d["temp"].ewm(halflife="12h", times=d.index).mean()
    d["temp_lisse_3j"] = d["temp"].ewm(halflife="36h", times=d.index).mean()
    d["chauffage"] = (15 - d["temp_lisse_1j"]).clip(lower=0)
    d["clim"] = (d["temp"] - 22).clip(lower=0)

    # retards par horodatage (et non par ligne : les nuits de changement d'heure ont des trous)
    c = d["conso"]
    d["conso_j2"] = c.reindex(d.index - pd.Timedelta(days=2)).to_numpy()
    d["conso_j7"] = c.reindex(d.index - pd.Timedelta(days=7)).to_numpy()
    d["conso_j14"] = c.reindex(d.index - pd.Timedelta(days=14)).to_numpy()

    loc = d.index.tz_convert("Europe/Paris")
    d["jour"] = loc.normalize().tz_localize(None)
    d["demi_heure"] = loc.hour * 2 + loc.minute // 30
    d["jour_semaine"] = loc.dayofweek
    doy = loc.dayofyear
    d["jour_annee_sin"], d["jour_annee_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    moy_j7 = d.groupby("jour")["conso"].mean()
    d["conso_j7_jour"] = d["jour"].map(moy_j7.shift(7, freq="D"))  # niveau moyen du même jour la semaine d'avant

    cal = cal.set_index("jour")
    for col in ["ferie", "pont", "zones_vacances", "changement_heure"]:
        d[col] = d["jour"].map(cal[col]).astype(int)
    d["veille_ferie"] = d["jour"].map(cal["ferie"].shift(-1, fill_value=False)).astype(int)
    d["lendemain_ferie"] = d["jour"].map(cal["ferie"].shift(1, fill_value=False)).astype(int)
    d["covid"] = (d["jour"] >= COVID[0]) & (d["jour"] <= COVID[1])
    for col in ["temp_lisse_1j", "temp_lisse_3j", "ferie", "pont", "zones_vacances", "veille_ferie", "lendemain_ferie"]:
        d[col + "_j7"] = d[col].reindex(d.index - pd.Timedelta(days=7)).to_numpy()
    d["dtemp_j7"] = d["temp_lisse_1j"] - d["temp_lisse_1j_j7"]
    return d


# Cible : rapport à la consommation moyenne du même jour la semaine d'avant. Un modèle à arbres n'extrapole pas
# une baisse durable (sobriété 2022-2023) : sur le niveau brut, il surestimait de +2,5 % en janvier 2025.
def cible(d):
    return d["conso"] / d["conso_j7_jour"]


def en_mw(prevision_rapport, d):
    return prevision_rapport * d["conso_j7_jour"].to_numpy()


def apprentissage(d):
    """Lignes utilisables pour apprendre : depuis 2015, hors confinement, cible et variables clés présentes."""
    return d[(d.index >= "2015-01-15") & ~d["covid"] & d["conso"].notna()].dropna(
        subset=["conso_j7", "conso_j14", "conso_j7_jour", "temp", "temp_lisse_1j_j7"])
