"""Backtest glissant J-1 sur mars 2024 -> aujourd'hui : naïf, LightGBM (2 variantes météo), RTE J-1 (MSTL : modele/mstl.py).

LightGBM est réentraîné au début de chaque mois sur tout l'historique connu (température observée),
puis prévoit chaque jour du mois avec la température observée (borne optimiste)
et avec la température prévue la veille (condition réelle, comparable à RTE).
Sorties : data/predictions.parquet, puis modele/scores.py (resultats/scores.csv, runs MLflow).
Usage : python modele/backtest.py
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import VARIABLES, apprentissage, cible, en_mw, table  # noqa: E402

ICI = Path(__file__).resolve().parent.parent
DEBUT_EVAL = pd.Timestamp("2024-03-01")  # la température prévue corrigée existe depuis le 14/02/2024
PARAMS = dict(objective="l1", n_estimators=900, learning_rate=0.04, num_leaves=63, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def lightgbm(obs, prevue):
    fin = obs.loc[obs["conso"].notna(), "jour"].max()
    mois = pd.date_range(DEBUT_EVAL, fin, freq="MS")
    sorties, modele = [], None
    base = apprentissage(obs)
    for m in mois:
        app = base[base["jour"] < m - pd.Timedelta(days=1)]  # connu la veille du 1er du mois à 10 h (approx. : jusqu'à J-2 inclus)
        modele = lgb.LGBMRegressor(**PARAMS).fit(app[VARIABLES], cible(app))
        fin_mois = m + pd.offsets.MonthBegin(1)
        for nom, src in (("lgbm_temp_observee", obs), ("lgbm_temp_prevue", prevue)):
            x = src[(src["jour"] >= m) & (src["jour"] < fin_mois)]
            sorties.append(pd.DataFrame({"modele": nom, "prevision": en_mw(modele.predict(x[VARIABLES]), x)}, index=x.index))
        print("mois", m.strftime("%Y-%m"), "entraîné sur", len(app), "demi-heures")
    return pd.concat(sorties), modele


def main():
    warnings.filterwarnings("ignore")
    obs, prevue = table("temp_obs"), table("temp_prevue")
    lg, modele = lightgbm(obs, prevue)
    ev = obs[(obs["jour"] >= DEBUT_EVAL) & obs["conso"].notna()]
    refs = [pd.DataFrame({"modele": "naif_j7", "prevision": ev["conso_j7"]}),
            pd.DataFrame({"modele": "rte_j1", "prevision": ev["rte_j1"]}), lg]
    p = pd.concat(refs)
    p = p.join(ev[["conso", "jour", "temp"]], how="inner").dropna(subset=["prevision"])
    p.index.name = "ts"
    # comparaison sur les mêmes demi-heures pour tous les modèles
    communs = p.groupby(level="ts")["modele"].nunique()
    p = p[p.index.isin(communs[communs == communs.max()].index)]
    p.reset_index().to_parquet(ICI / "data" / "predictions.parquet", index=False)

    import scores as calcul_scores  # tableau par période + MLflow
    calcul_scores.main()

if __name__ == "__main__":
    main()
