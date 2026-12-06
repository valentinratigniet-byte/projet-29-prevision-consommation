"""Où se trompent les prévisions ? Erreurs par type de jour, et les 20 pires jours expliqués.

Sorties : resultats/erreurs_par_type.csv, resultats/pires_jours.csv
"""
import sys
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI / "modele"))
from metriques import scores  # noqa: E402

MODELES = ["lgbm_temp_prevue", "rte_j1"]


def type_de_jour(cal):
    t = pd.Series("ordinaire", index=cal.index)
    t[cal["zones_vacances"] > 0] = "vacances scolaires"
    t[cal["changement_heure"]] = "changement d'heure"
    t[cal["veille_ferie"] | cal["lendemain_ferie"]] = "veille / lendemain de férié"
    t[cal["pont"]] = "pont"
    t[cal["ferie"]] = "férié"
    return t


def main():
    p = pd.read_parquet(ICI / "data" / "predictions.parquet")
    cal = pd.read_parquet(ICI / "data" / "calendrier.parquet").set_index("jour")
    cal["veille_ferie"] = cal["ferie"].shift(-1, fill_value=False)
    cal["lendemain_ferie"] = cal["ferie"].shift(1, fill_value=False)
    p["type_jour"] = p["jour"].map(type_de_jour(cal))

    # température : écart entre prévue la veille et observée (moyenne du jour) = erreur de la prévision météo
    t = {m: p[p["modele"] == f"lgbm_temp_{m}"].set_index("ts") for m in ("prevue", "observee")}
    temps = pd.read_parquet(ICI / "data" / "meteo.parquet").set_index("ts")
    temps["jour"] = temps.index.tz_convert("Europe/Paris").normalize().tz_localize(None)
    tj = temps.groupby("jour")[["temp_obs", "temp_prevue"]].mean()
    tj["erreur_meteo_c"] = tj["temp_prevue"] - tj["temp_obs"]
    tj["dtemp_j7_c"] = tj["temp_obs"] - tj["temp_obs"].shift(7, freq="D")  # le modèle prévoit l'évolution depuis J-7

    par_type = (p[p["modele"].isin(MODELES)].groupby(["type_jour", "modele"]).apply(scores)
                [["wape_%", "biais_%", "demi_heures"]].unstack("modele"))
    par_type.columns = [f"{a} {b}" for a, b in par_type.columns]
    par_type["jours"] = (par_type["demi_heures lgbm_temp_prevue"] / 48).round().astype(int)
    par_type = par_type.drop(columns=[c for c in par_type if c.startswith("demi_heures")]).sort_values("wape_% lgbm_temp_prevue")

    j = p[p["modele"].isin(MODELES + ["lgbm_temp_observee"])].assign(e=lambda x: (x["prevision"] - x["conso"]))
    jour = j.groupby(["jour", "modele"]).agg(e_abs=("e", lambda s: s.abs().sum()), e=("e", "sum"), c=("conso", "sum")).reset_index()
    jour["wape_%"], jour["biais_%"] = 100 * jour["e_abs"] / jour["c"], 100 * jour["e"] / jour["c"]
    w = jour.pivot(index="jour", columns="modele", values=["wape_%", "biais_%"])
    w.columns = [f"{a} {b}" for a, b in w.columns]
    pires = w.sort_values("wape_% lgbm_temp_prevue", ascending=False).head(20)
    pires = pires.join(tj[["temp_obs", "erreur_meteo_c", "dtemp_j7_c"]]).join(p.groupby("jour")["type_jour"].first())
    j7 = (cal["ferie"] | cal["pont"]).shift(7, freq="D")
    pires["j7_ferie_ou_pont"] = pires.index.map(j7).fillna(False).astype(bool)

    def cause(r):
        c = []
        if r["type_jour"] != "ordinaire":
            c.append(r["type_jour"])
        if abs(r["erreur_meteo_c"]) >= 1.5:
            c.append(f"météo mal prévue ({r['erreur_meteo_c']:+.1f} °C)")
        if r["wape_% lgbm_temp_observee"] < 0.6 * r["wape_% lgbm_temp_prevue"]:
            c.append("l'erreur disparaît avec la température observée")
        if abs(r["dtemp_j7_c"]) >= 4:
            c.append(f"retournement de température ({r['dtemp_j7_c']:+.1f} °C en une semaine)")
        if r["j7_ferie_ou_pont"]:
            c.append("la semaine de référence (J-7) était fériée ou un pont")
        if r["temp_obs"] <= 2:
            c.append(f"froid ({r['temp_obs']:.1f} °C)")
        if abs(r["biais_% lgbm_temp_prevue"]) > 0.8 * r["wape_% lgbm_temp_prevue"]:
            c.append(("sur" if r["biais_% lgbm_temp_prevue"] > 0 else "sous") + "-estimation tout le jour")
        return " ; ".join(c) or "non expliqué par le calendrier ni la météo"

    pires["explication"] = pires.apply(cause, axis=1)
    (ICI / "resultats").mkdir(exist_ok=True)
    par_type.round(2).to_csv(ICI / "resultats" / "erreurs_par_type.csv")
    pires.round(2).to_csv(ICI / "resultats" / "pires_jours.csv")
    print(par_type.round(2).to_string())
    print(pires[["wape_% lgbm_temp_prevue", "wape_% rte_j1", "type_jour", "explication"]].round(2).to_string())


if __name__ == "__main__":
    main()
