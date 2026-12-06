"""API de lecture : prévision du lendemain et écarts prévu / réalisé (fichiers écrits par prevoir.py).

GET /prevision/demain      prévision du lendemain, demi-heure par demi-heure, avec la prévision J-1 de RTE
GET /prevision/{jour}      un jour donné (AAAA-MM-JJ), avec le réalisé quand il est publié
GET /ecarts                WAPE et biais des jours complets, modèle contre RTE
GET /sante                 date de la dernière prévision
"""
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException

SORTIES = Path(__file__).resolve().parent.parent / "sorties"
app = FastAPI(title="Prévision de la consommation électrique France (J-1)",
                description="Projet 29 du portfolio : LightGBM contre la prévision J-1 de RTE. Données ODRÉ (RTE) et Open-Meteo.",
                version="1.0")


def lire(jour: str):
    f = SORTIES / f"{jour}.json"
    if not f.exists():
        raise HTTPException(404, f"pas de prévision pour {jour}")
    return json.loads(f.read_text(encoding="utf-8"))


@app.get("/prevision/demain")
def demain():
    return lire((datetime.now(ZoneInfo("Europe/Paris")) + timedelta(days=1)).date().isoformat())


@app.get("/prevision/{jour}")
def prevision(jour: date):
    return lire(jour.isoformat())


@app.get("/ecarts")
def ecarts():
    jours = []
    for f in sorted(SORTIES.glob("*.json")):
        dh = json.loads(f.read_text(encoding="utf-8"))["demi_heures"]
        if not dh or any(x["realise_mw"] is None or x["rte_j1_mw"] is None for x in dh):
            continue  # jour pas encore entièrement réalisé
        reel = sum(x["realise_mw"] for x in dh)
        mesure = lambda k: {"wape_%": round(100 * sum(abs(x[k] - x["realise_mw"]) for x in dh) / reel, 2),
                            "biais_%": round(100 * sum(x[k] - x["realise_mw"] for x in dh) / reel, 2)}
        jours.append({"jour": f.stem, "modele": mesure("prevision_mw"), "rte_j1": mesure("rte_j1_mw")})
    return {"jours": jours, "nombre": len(jours)}


@app.get("/sante")
def sante():
    fichiers = sorted(SORTIES.glob("*.json"))
    return {"derniere_prevision": fichiers[-1].stem if fichiers else None}
