"""Tâche quotidienne (cron du VPS, 8 h UTC, soit 9 h en hiver et 10 h en été) : prévision de la consommation France du lendemain.

Mêmes variables que le backtest (modele/features.py). Sources du jour :
- consommation et prévision J-1 de RTE : ODRÉ eco2mix-national-tr (3 dernières semaines) ;
- température : prévision Open-Meteo des 10 mêmes villes, mêmes poids, corrigée du biais glissant (~120 appels par jour).
Écrit sorties/AAAA-MM-JJ.json, et complète les 14 derniers fichiers avec le réalisé dès qu'il est publié.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import pandas as pd
import requests

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "modele"))
sys.path.insert(0, str(RACINE / "ingestion"))
from features import VARIABLES, en_mw, table  # noqa: E402
from ingest import VILLES, biais_glissant  # noqa: E402

SORTIES = RACINE / "sorties"
PARIS = ZoneInfo("Europe/Paris")


def conso_recente():
    debut = (datetime.now(PARIS) - timedelta(days=21)).strftime("%Y-%m-%d")
    r = requests.get("https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-tr/exports/json",
                     params={"select": "date_heure,consommation,prevision_j1", "where": f"date_heure >= '{debut}'",
                             "timezone": "UTC"}, timeout=120)
    r.raise_for_status()
    d = pd.DataFrame(r.json())
    d["ts"] = pd.to_datetime(d["date_heure"], utc=True)
    d = d[d["ts"].dt.minute.isin([0, 30])].rename(columns={"consommation": "conso", "prevision_j1": "rte_j1"})
    return d[["ts", "conso", "rte_j1"]].drop_duplicates("ts").sort_values("ts")


def _serie(url, lat, lon, variable, **params):
    h = requests.get(url, timeout=60, params={"latitude": lat, "longitude": lon, "hourly": variable, "timezone": "UTC",
                                             **params}).json()["hourly"]
    return pd.Series(h[variable], index=pd.to_datetime(h["time"], utc=True), dtype="float")


def temperature_prevue():
    """Température pondérée prévue la veille, corrigée du biais glissant exactement comme dans le backtest
    (ingest.biais_glissant) : il faut pour cela l'observé et les prévisions passées des 75 derniers jours."""
    auj = datetime.now(PARIS).date()
    debut, fin_obs = (auj - timedelta(days=75)).isoformat(), (auj - timedelta(days=6)).isoformat()
    poids = pd.Series({v: p for v, (_, _, p) in VILLES.items()})
    obs, brute = {}, {}
    for v, (lat, lon, _) in VILLES.items():
        obs[v] = _serie("https://archive-api.open-meteo.com/v1/archive", lat, lon, "temperature_2m",
                        start_date=debut, end_date=fin_obs)
        passe = _serie("https://previous-runs-api.open-meteo.com/v1/forecast", lat, lon, "temperature_2m_previous_day1",
                       start_date=debut, end_date=auj.isoformat()).dropna()
        futur = _serie("https://api.open-meteo.com/v1/forecast", lat, lon, "temperature_2m", forecast_days=3)
        brute[v] = pd.concat([passe, futur[futur.index > passe.index.max()]])  # calcul du jour = prévision de la veille pour demain
    pond = lambda d: (pd.DataFrame(d)[poids.index] * poids).sum(axis=1, min_count=len(poids)) / poids.sum()
    m = pd.DataFrame({"temp_obs": pond(obs), "temp_prevue_brute": pond(brute)}).sort_index()
    m.index.name = "ts"
    m["temp_prevue"] = m["temp_prevue_brute"] - biais_glissant(m)
    return m.reset_index()


def main():
    demain = (datetime.now(PARIS) + timedelta(days=1)).date()
    r = conso_recente()
    # grille complète des demi-heures jusqu'à la fin de demain (les lignes futures n'ont pas de consommation)
    fin = pd.Timestamp(demain + timedelta(days=1)).tz_localize(PARIS).tz_convert("UTC")
    grille = pd.DataFrame({"ts": pd.date_range(r["ts"].min(), fin, freq="30min", inclusive="left")})
    r = grille.merge(r, on="ts", how="left")
    d = table("temp_prevue", r=r, m=temperature_prevue(), cal=pd.read_parquet(RACINE / "data" / "calendrier.parquet"))
    x = d[d["jour"] == pd.Timestamp(demain)]
    modele = lgb.Booster(model_file=str(RACINE / "api" / "modele.txt"))
    x = x.assign(prevision=en_mw(modele.predict(x[VARIABLES]), x))
    SORTIES.mkdir(exist_ok=True)
    sortie = {
        "jour": demain.isoformat(), "emise_le": datetime.now(PARIS).isoformat(timespec="minutes"),
        "demi_heures": [{"heure": i.tz_convert(PARIS).strftime("%H:%M"), "ts_utc": i.isoformat(),
                         "prevision_mw": round(float(p)), "rte_j1_mw": None if pd.isna(rj) else int(rj), "realise_mw": None}
                        for i, p, rj in zip(x.index, x["prevision"], x["rte_j1"])],
    }
    (SORTIES / f"{demain}.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")

    # réalisé des jours passés (publié en temps réel par RTE)
    reel = r.set_index("ts")
    for f in sorted(SORTIES.glob("*.json"))[-15:]:
        j = json.loads(f.read_text(encoding="utf-8"))
        for dh in j["demi_heures"]:
            ts = pd.Timestamp(dh["ts_utc"])
            if ts in reel.index:
                c, rj = reel.at[ts, "conso"], reel.at[ts, "rte_j1"]
                dh["realise_mw"] = None if pd.isna(c) else int(c)
                dh["rte_j1_mw"] = dh["rte_j1_mw"] if pd.isna(rj) else int(rj)
        f.write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    print("prévision", demain, f"{len(x)} demi-heures, pointe {x['prevision'].max():.0f} MW")


if __name__ == "__main__":
    main()
