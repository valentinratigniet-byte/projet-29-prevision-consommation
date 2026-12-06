"""Mesures d'écart prévu / réalisé (convention contrôle de gestion : écart = prévu - réalisé)."""
import pandas as pd


def scores(g: pd.DataFrame) -> pd.Series:
    """g : colonnes 'prevision' et 'conso' (MW), index demi-heures, colonne 'jour'."""
    e = g["prevision"] - g["conso"]
    jour = g.assign(e=e.abs()).groupby("jour").agg(e=("e", "sum"), c=("conso", "sum"))
    pire = (jour["e"] / jour["c"]).idxmax()
    return pd.Series({
        "wape_%": 100 * e.abs().sum() / g["conso"].sum(),        # erreur absolue pondérée par le volume
        "mape_%": 100 * (e.abs() / g["conso"]).mean(),            # erreur relative moyenne par demi-heure
        "biais_%": 100 * e.sum() / g["conso"].sum(),              # > 0 : surestimation
        "rmse_mw": float((e ** 2).mean() ** 0.5),
        "p95_erreur_mw": float(e.abs().quantile(0.95)),
        "pire_jour_wape_%": 100 * (jour["e"] / jour["c"]).max(),
        "pire_jour": str(pd.Timestamp(pire).date()),
        "demi_heures": len(g),
    })


if __name__ == "__main__":  # contrôle : erreurs connues
    g = pd.DataFrame({"prevision": [110.0, 90.0, 100.0, 100.0], "conso": [100.0] * 4,
                      "jour": ["2025-01-01"] * 2 + ["2025-01-02"] * 2})
    s = scores(g)
    assert s["wape_%"] == 5.0 and s["biais_%"] == 0.0 and s["mape_%"] == 5.0, s
    assert s["pire_jour"] == "2025-01-01" and s["pire_jour_wape_%"] == 10.0, s
    print("metriques ok")
