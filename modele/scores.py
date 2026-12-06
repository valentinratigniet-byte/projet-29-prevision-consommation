"""Scores du backtest (data/predictions.parquet), par période, avec des références « recalées », + runs MLflow.

Piège de périmètre : la consommation CONSOLIDÉE (ODRÉ, jusqu'au 31/08/2026) est révisée après coup ; la prévision J-1
de RTE vise la consommation du temps réel. Sur les données consolidées, RTE paraît biaisé d'environ -2 % depuis 2023
(contre -0,5 % avant 2022) ; sur le temps réel (depuis le 01/09/2026), son biais est d'environ +0,4 %.
D'où deux périodes, et une variante « recalée » de chaque prévision : multipliée par (1 - biais du mois précédent),
une correction que tout utilisateur de la prévision peut faire avec l'information disponible.
Sortie : resultats/scores.csv
"""
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metriques import scores  # noqa: E402

ICI = Path(__file__).resolve().parent.parent
BASCULE = pd.Timestamp("2026-09-01")  # début des données temps réel
PERIODES = {"consolidé (avr. 2024 → août 2026)": lambda j: (j >= "2024-04-01") & (j < BASCULE),
            "temps réel (sept. → nov. 2026)": lambda j: j >= BASCULE}


def recaler(w, col):
    m = w["jour"].dt.to_period("M")
    biais = w.groupby(m).apply(lambda d: (d[col] - d["conso"]).sum() / d["conso"].sum())
    return w[col] * (1 - m.map(biais.shift(1)))


def main():
    p = pd.read_parquet(ICI / "data" / "predictions.parquet")
    # seulement les jours entièrement couverts par la météo (l'archive Open-Meteo a quelques jours de retard)
    m = pd.read_parquet(ICI / "data" / "meteo.parquet").dropna(subset=["temp_prevue"])
    fin_meteo = m["ts"].max().tz_convert("Europe/Paris").normalize().tz_localize(None) - pd.Timedelta(days=1)
    p = p[p["jour"] <= fin_meteo]
    p.to_parquet(ICI / "data" / "predictions.parquet", index=False)  # l'analyse et le reporting lisent la même période
    w = p.pivot_table(index=["ts", "jour"], columns="modele", values="prevision").join(
        p.drop_duplicates("ts").set_index(["ts", "jour"])[["conso"]]).reset_index()
    fichiers = sorted((ICI / "data" / "mstl").glob("*.parquet"))
    if fichiers:  # référence MSTL (modele/mstl.py), comparée sur les seules demi-heures qu'elle couvre
        ms = pd.concat(pd.read_parquet(f) for f in fichiers)
        w = w.merge(ms[["ts", "prevision"]].rename(columns={"prevision": "mstl"}), on="ts", how="inner")
    for col in ("rte_j1", "lgbm_temp_prevue"):
        w[col + "_recale"] = recaler(w, col)
    modeles = [c for c in w.columns if c not in ("ts", "jour", "conso")]
    long = w.melt(id_vars=["ts", "jour", "conso"], value_vars=modeles, var_name="modele", value_name="prevision").dropna()
    tabs = []
    for nom, filtre in PERIODES.items():
        t = long[filtre(long["jour"])].groupby("modele").apply(scores).sort_values("wape_%")
        tabs.append(t.assign(periode=nom).reset_index().set_index(["periode", "modele"]))
    tab = pd.concat(tabs)
    (ICI / "resultats").mkdir(exist_ok=True)
    num = tab.select_dtypes("number").columns
    tab[num] = tab[num].astype(float).round(3)
    tab.to_csv(ICI / "resultats" / "scores.csv")
    print(tab[["wape_%", "mape_%", "biais_%", "rmse_mw", "pire_jour"]].to_string())

    mlflow.set_tracking_uri(f"sqlite:///{(ICI / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("prevision-conso-j1")
    for (periode, modele), ligne in tab.iterrows():
        with mlflow.start_run(run_name=f"{modele} | {periode}"):
            mlflow.log_params({"modele": modele, "periode": periode, "pire_jour": ligne["pire_jour"]})
            mlflow.log_metrics({k.replace("%", "pct"): float(v) for k, v in ligne.items() if k != "pire_jour"})


if __name__ == "__main__":
    main()
