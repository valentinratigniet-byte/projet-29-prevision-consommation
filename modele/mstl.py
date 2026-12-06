"""Référence statistique MSTL (saisons jour + semaine), ajustée chaque jour sur les 8 dernières semaines, origine J-1 9 h 30.

Script à part du backtest : il ne charge que la série de consommation et écrit un fichier par mois
(data/mstl/AAAA-MM.parquet). Interrompu, il reprend au premier mois manquant. modele/scores.py l'intègre s'il existe.
Usage : python modele/mstl.py
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI / "modele"))
from backtest import DEBUT_EVAL  # noqa: E402

SORTIE = ICI / "data" / "mstl"


def main():
    warnings.filterwarnings("ignore")
    SORTIE.mkdir(exist_ok=True)
    r = pd.read_parquet(ICI / "data" / "rte.parquet", columns=["ts", "conso"]).dropna().set_index("ts")
    serie = r["conso"].asfreq("30min").interpolate(limit=4)  # les trous d'une heure du passage à l'heure d'hiver
    fin = serie.index.max().tz_convert("Europe/Paris").normalize().tz_localize(None) - pd.Timedelta(days=1)
    for m in pd.date_range(DEBUT_EVAL, fin, freq="MS"):
        f = SORTIE / f"{m:%Y-%m}.parquet"
        jours = pd.date_range(m, min(m + pd.offsets.MonthEnd(0), fin), freq="D")
        if f.exists() and pd.read_parquet(f)["jour"].nunique() == len(jours):
            continue
        sorties = []
        for j in jours:
            origine = (j - pd.Timedelta(days=1) + pd.Timedelta(hours=9, minutes=30)).tz_localize("Europe/Paris")
            hist = serie[(serie.index <= origine) & (serie.index > origine - pd.Timedelta(weeks=8))]
            df = pd.DataFrame({"unique_id": "fr", "ds": hist.index.tz_localize(None), "y": hist.to_numpy()})
            p = StatsForecast(models=[MSTL(season_length=[48, 336])], freq="30min").forecast(df=df, h=84)
            idx = pd.DatetimeIndex(p["ds"]).tz_localize("UTC")
            garde = idx.tz_convert("Europe/Paris").normalize().tz_localize(None) == j
            sorties.append(pd.DataFrame({"ts": idx[garde], "jour": j, "prevision": p["MSTL"].to_numpy()[garde]}))
        pd.concat(sorties).to_parquet(f, index=False)
        print("mstl", f"{m:%Y-%m}", len(jours), "jours", flush=True)


if __name__ == "__main__":
    main()
