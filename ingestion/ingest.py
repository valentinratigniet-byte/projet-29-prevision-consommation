"""Ingestion : consommation et prévisions RTE (ODRÉ), température France (Open-Meteo), calendrier.

Usage :
  python ingestion/ingest.py rte        # data/brut/rte_*.csv -> data/rte.parquet (pas de 30 min, UTC)
  python ingestion/ingest.py meteo      # data/brut/meteo_*.json -> data/meteo.parquet (observée + prévue la veille)
  python ingestion/ingest.py calendrier # data/calendrier.parquet (fériés, ponts, vacances, changements d'heure)
  python ingestion/ingest.py tout

Les fichiers bruts sont gardés en cache : une source n'est jamais retéléchargée si son fichier existe
(quota Open-Meteo : 10 000 appels par jour, une requête de 2 semaines = 1 appel).
"""
import io
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import holidays
import pandas as pd
import requests

ICI = Path(__file__).resolve().parent.parent
BRUT = ICI / "data" / "brut"
DATA = ICI / "data"
BRUT.mkdir(parents=True, exist_ok=True)

ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{}/exports/csv"
DEBUT_METEO, DEBUT_PREVUE = "2015-01-01", "2022-01-01"

# Grandes villes et poids ~ population de leur aire d'attraction (INSEE 2020, en millions, arrondie) :
# approximation de la « température France » pondérée qu'utilise RTE.
VILLES = {
    "paris": (48.85, 2.35, 13.0), "lyon": (45.76, 4.84, 2.3), "marseille": (43.30, 5.37, 1.9),
    "lille": (50.63, 3.06, 1.5), "toulouse": (43.60, 1.44, 1.5), "bordeaux": (44.84, -0.58, 1.4),
    "nantes": (47.22, -1.55, 1.0), "nice": (43.70, 7.27, 1.0), "strasbourg": (48.58, 7.75, 0.85),
    "montpellier": (43.61, 3.88, 0.8),
}


def telecharger(url, fichier, params=None):
    if fichier.exists():
        return fichier
    r = requests.get(url, params=params, timeout=600)
    r.raise_for_status()
    fichier.write_bytes(r.content)
    return fichier


def rte():
    """Consolidé (2012 -> fin août 2026) + temps réel (depuis le 01/09/2026). Le temps réel est toujours retéléchargé."""
    sel = {"select": "date_heure,consommation,prevision_j1,prevision_j", "timezone": "UTC"}
    f_def = telecharger(ODRE.format("eco2mix-national-cons-def"), BRUT / "rte_def.csv", sel)
    f_tr = BRUT / "rte_tr.csv"
    f_tr.unlink(missing_ok=True)
    telecharger(ODRE.format("eco2mix-national-tr"), f_tr, sel)
    d = pd.concat([pd.read_csv(f, sep=";") for f in (f_def, f_tr)])
    d["ts"] = pd.to_datetime(d["date_heure"], utc=True)
    d = d.drop(columns="date_heure").sort_values("ts")
    d = d[d["ts"].dt.minute.isin([0, 30])]                       # le consolidé n'a la consommation qu'aux demi-heures
    d = d.drop_duplicates("ts", keep="last")                     # recouvrement éventuel consolidé / temps réel
    d = d.rename(columns={"consommation": "conso", "prevision_j1": "rte_j1", "prevision_j": "rte_j"})
    d.to_parquet(DATA / "rte.parquet", index=False)
    return d


def _open_meteo(url, ville, lat, lon, debut, fin, variable, prefixe):
    f = BRUT / f"{prefixe}_{ville}_{debut}_{fin}.json"
    if not f.exists():
        r = requests.get(url, timeout=300, params={
            "latitude": lat, "longitude": lon, "start_date": debut, "end_date": fin,
            "hourly": variable, "timezone": "UTC"})
        r.raise_for_status()
        f.write_text(r.text, encoding="utf-8")
        time.sleep(40)  # une requête longue compte pour des centaines d'appels : rester sous la limite par minute
    h = json.loads(f.read_text(encoding="utf-8"))["hourly"]
    return pd.Series(h[variable], index=pd.to_datetime(h["time"], utc=True), name=ville, dtype="float")


def meteo(fin=None):
    """Température horaire pondérée : observée (archive ERA5, depuis 2015) et prévue la veille (previous runs, depuis 2022)."""
    fin = fin or (date.today() - timedelta(days=7)).isoformat()  # l'archive a ~5 jours de retard
    poids = pd.Series({v: p for v, (_, _, p) in VILLES.items()})
    obs, prev = {}, {}
    for v, (lat, lon, _) in VILLES.items():
        obs[v] = _open_meteo("https://archive-api.open-meteo.com/v1/archive", v, lat, lon, DEBUT_METEO, fin,
                             "temperature_2m", "obs")
        prev[v] = _open_meteo("https://previous-runs-api.open-meteo.com/v1/forecast", v, lat, lon, DEBUT_PREVUE, fin,
                              "temperature_2m_previous_day1", "prevue")
    pond = lambda d: (pd.DataFrame(d)[poids.index] * poids).sum(axis=1, min_count=len(poids)) / poids.sum()
    m = pd.DataFrame({"temp_obs": pond(obs), "temp_prevue_brute": pond(prev)})
    m.index.name = "ts"
    m["temp_prevue"] = m["temp_prevue_brute"] - biais_glissant(m)
    m.reset_index().to_parquet(DATA / "meteo.parquet", index=False)
    return m


def biais_glissant(m, jours=60, delai=7):
    """Biais de la prévision (prévue - observée) par heure UTC, moyenne des `jours` derniers jours connus.
    L'observée (ERA5) arrive avec quelques jours de retard : seuls les jours vieux d'au moins `delai` jours comptent.
    La prévision Open-Meteo est ~0,8 °C plus chaude que la réanalyse ERA5, surtout la nuit : sans correction,
    un modèle appris sur l'observée sous-estimerait le chauffage."""
    e = (m["temp_prevue_brute"] - m["temp_obs"]).rename("e").to_frame()
    e["jour"], e["heure"] = e.index.normalize(), e.index.hour
    t = e.pivot_table(index="jour", columns="heure", values="e")
    t = t.reindex(pd.date_range(t.index.min(), m.index.max().normalize(), freq="D", tz="UTC"))
    b = t.rolling(jours, min_periods=20).mean().shift(delai).ffill()
    return pd.Series(b.stack().to_numpy(), index=b.stack().index.map(lambda x: x[0] + pd.Timedelta(hours=int(x[1])))).reindex(m.index)


def calendrier(debut="2012-01-01", fin="2027-12-31"):
    """Un jour par ligne, en heure de Paris : férié, pont, vacances scolaires (nombre de zones), changement d'heure."""
    jours = pd.DataFrame({"jour": pd.date_range(debut, fin, freq="D")})
    fr = holidays.France(years=range(2012, 2028))
    jours["ferie"] = jours["jour"].dt.date.map(lambda j: j in fr)
    dow = jours["jour"].dt.dayofweek
    # pont : lundi avant un mardi férié, vendredi après un jeudi férié
    jours["pont"] = ((dow == 0) & jours["ferie"].shift(-1, fill_value=False)) | ((dow == 4) & jours["ferie"].shift(1, fill_value=False))
    f = telecharger("https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/fr-en-calendrier-scolaire/exports/csv",
                    BRUT / "vacances.csv", {"select": "description,start_date,end_date,zones,population",
                                            "where": "population in ('-', 'Élèves') and zones in ('Zone A', 'Zone B', 'Zone C')"})
    v = pd.read_csv(f, sep=";")
    v["debut"] = pd.to_datetime(v["start_date"], utc=True).dt.tz_convert("Europe/Paris").dt.normalize().dt.tz_localize(None)
    v["fin"] = pd.to_datetime(v["end_date"], utc=True).dt.tz_convert("Europe/Paris").dt.normalize().dt.tz_localize(None)
    v = v.drop_duplicates(["zones", "debut", "fin"])
    jours["zones_vacances"] = 0
    for _, r in v.iterrows():  # ~ 300 périodes : une boucle suffit
        # la date de début est le dernier jour de classe (fin des cours le soir) : vacances à partir du lendemain
        jours.loc[(jours["jour"] > r["debut"]) & (jours["jour"] < r["fin"]), "zones_vacances"] += 1
    jours["zones_vacances"] = jours["zones_vacances"].clip(upper=3)
    heure = pd.Series(pd.date_range(debut, pd.Timestamp(fin) + pd.Timedelta(days=1), freq="h", tz="Europe/Paris", inclusive="left"))
    decalage = heure.dt.tz_localize(None).groupby(heure.dt.date).size()
    jours["changement_heure"] = jours["jour"].dt.date.map(decalage).ne(24)
    return jours


if __name__ == "__main__":
    quoi = sys.argv[1] if len(sys.argv) > 1 else "tout"
    for nom, f in (("rte", rte), ("meteo", meteo), ("calendrier", calendrier)):
        if quoi in (nom, "tout"):
            r = f()
            if nom == "calendrier":  # calendrier() ne fait que calculer (les tests l'appellent sur une période courte)
                r.to_parquet(DATA / "calendrier.parquet", index=False)
            print(nom, len(r), "lignes")
