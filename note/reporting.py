"""Reporting mensuel des écarts prévu / réalisé, rédigé comme en contrôle de gestion -> note/reporting_AAAA-MM.html (+ PDF).

Écart = prévu - réalisé (convention budgétaire : > 0 = surestimation).
Décomposition de l'écart du modèle :
  effet météo    = prévision avec température prévue - prévision avec température observée (erreur de la prévision météo)
  écart modèle   = prévision avec température observée - réalisé (ce que le modèle rate même avec la bonne météo)
Usage : python note/reporting.py [AAAA-MM]   (par défaut : dernier mois complet)
"""
import base64
import io
import subprocess
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI / "analyse"))
from erreurs import type_de_jour  # noqa: E402

PETROLE, PROFOND, CLAIR, AMBRE, ENCRE, ARDOISE, BORDURE = "#137A8B", "#0C5563", "#A9CCD3", "#E4A93C", "#1C2733", "#5E6B7A", "#DCE2E8"
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
fr = lambda x, d=1: f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
pct = lambda x: ("+" if x > 0 else "") + fr(x, 2) + " %"


def image(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BORDURE)
    ax.tick_params(colors=ARDOISE, labelsize=8)
    ax.grid(axis="y", color="#EEF1F4", lw=0.8)
    ax.set_axisbelow(True)


def mesures(g):
    c = g["conso"].sum()
    return {"wape": 100 * (g["prevision"] - g["conso"]).abs().sum() / c, "biais": 100 * (g["prevision"] - g["conso"]).sum() / c}


def main():
    p = pd.read_parquet(ICI / "data" / "predictions.parquet")
    cal = pd.read_parquet(ICI / "data" / "calendrier.parquet").set_index("jour")
    cal["veille_ferie"], cal["lendemain_ferie"] = cal["ferie"].shift(-1, fill_value=False), cal["ferie"].shift(1, fill_value=False)
    types = type_de_jour(cal)
    w = p.pivot_table(index=["ts", "jour"], columns="modele", values="prevision").join(
        p.drop_duplicates("ts").set_index(["ts", "jour"])[["conso"]]).reset_index()
    w["mois"] = w["jour"].dt.to_period("M")
    complets = w.groupby("mois")["jour"].nunique()
    complets = complets[complets == complets.index.days_in_month]
    mois = pd.Period(sys.argv[1], "M") if len(sys.argv) > 1 else complets.index.max()
    m = w[w["mois"] == mois].copy()
    nom_mois = f"{MOIS[mois.month - 1]} {mois.year}"

    ours, rte = m.assign(prevision=m["lgbm_temp_prevue"]), m.assign(prevision=m["rte_j1"])
    mo, mr = mesures(ours), mesures(rte)
    conso_twh = m["conso"].sum() * 0.5 / 1e6
    effet_meteo = 100 * (m["lgbm_temp_prevue"] - m["lgbm_temp_observee"]).sum() / m["conso"].sum()
    ecart_modele = 100 * (m["lgbm_temp_observee"] - m["conso"]).sum() / m["conso"].sum()

    # écarts journaliers (en % de la consommation du jour)
    j = m.groupby("jour").agg(conso=("conso", "sum"), modele=("lgbm_temp_prevue", "sum"), rte=("rte_j1", "sum"),
                              obs=("lgbm_temp_observee", "sum"))
    j["ecart_modele_%"] = 100 * (j["modele"] - j["conso"]) / j["conso"]
    j["ecart_rte_%"] = 100 * (j["rte"] - j["conso"]) / j["conso"]
    j["effet_meteo_%"] = 100 * (j["modele"] - j["obs"]) / j["conso"]
    j["type"] = j.index.map(types)

    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    x = range(len(j))
    ax.bar([i - 0.2 for i in x], j["ecart_modele_%"], 0.4, color=PETROLE, label="Modèle (météo prévue)")
    ax.bar([i + 0.2 for i in x], j["ecart_rte_%"], 0.4, color=CLAIR, label="RTE J-1")
    ax.axhline(0, color=ENCRE, lw=0.8)
    ax.set_xticks(list(x)[::3], [d.strftime("%d/%m") for d in j.index[::3]])
    ax.set_ylabel("écart prévu - réalisé (%)", color=ARDOISE, fontsize=8)
    for i, (d, t) in enumerate(j["type"].items()):
        if t in ("férié", "pont"):
            ax.annotate(t, (i, ax.get_ylim()[1]), ha="center", va="top", fontsize=7, color=AMBRE)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    style(ax)
    g_jours = image(fig)

    # historique mensuel
    h = w.groupby("mois").apply(lambda g: pd.Series({
        "modele": mesures(g.assign(prevision=g["lgbm_temp_prevue"]))["wape"],
        "rte": mesures(g.assign(prevision=g["rte_j1"]))["wape"],
        "naif": mesures(g.assign(prevision=g["naif_j7"]))["wape"]}))
    h = h[h.index <= mois]
    fig, ax = plt.subplots(figsize=(7.6, 2.2))
    xs = h.index.to_timestamp()
    ax.plot(xs, h["naif"], color=BORDURE, lw=1.5, label="Naïf (J-7)")
    ax.plot(xs, h["rte"], color=CLAIR, lw=2, label="RTE J-1")
    ax.plot(xs, h["modele"], color=PETROLE, lw=2, label="Modèle (météo prévue)")
    ax.scatter([xs[-1]], [h["modele"].iloc[-1]], color=AMBRE, zorder=3, s=30)
    bascule = pd.Timestamp("2026-09-01")
    if xs[-1] >= bascule:
        ax.axvline(bascule, color=ARDOISE, lw=0.8, ls="--")
        ax.annotate("temps réel →", (bascule, ax.get_ylim()[1]), xytext=(3, -10), textcoords="offset points", fontsize=7, color=ARDOISE)
    ax.set_ylabel("WAPE mensuel (%)", color=ARDOISE, fontsize=8)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    style(ax)
    g_hist = image(fig)

    # erreurs par type de jour sur le mois
    par_type = j.groupby("type").agg(jours=("conso", "size"), modele=("ecart_modele_%", lambda s: s.abs().mean()),
                                     rte=("ecart_rte_%", lambda s: s.abs().mean())).sort_values("modele", ascending=False)
    pires = j.reindex(j["ecart_modele_%"].abs().sort_values(ascending=False).index).head(3)

    # ré-estimation : on ne corrige que si le biais est persistant (même signe, > 0,5 %, 3 mois de suite).
    # Le backtest montre qu'un recalage systématique sur le mois précédent dégrade le modèle (biais non persistant).
    b3 = [mesures(w[w["mois"] == mois - k].assign(prevision=lambda g: g["lgbm_temp_prevue"]))["biais"] for k in (2, 1, 0)]
    persistant = all(abs(b) > 0.5 for b in b3) and len({b > 0 for b in b3}) == 1
    gagne = mo["wape"] < mr["wape"]
    meteo_dominante = abs(effet_meteo) > abs(ecart_modele)

    lignes_types = "".join(f"<tr><td>{t}</td><td>{int(r.jours)}</td><td>{fr(r.modele, 2)} %</td><td>{fr(r.rte, 2)} %</td></tr>"
                           for t, r in par_type.iterrows())
    lignes_pires = "".join(
        f"<tr><td>{d.strftime('%a %d/%m').replace('Mon', 'lun.').replace('Tue', 'mar.').replace('Wed', 'mer.').replace('Thu', 'jeu.').replace('Fri', 'ven.').replace('Sat', 'sam.').replace('Sun', 'dim.')}</td>"
        f"<td>{pct(r['ecart_modele_%'])}</td><td>{pct(r['ecart_rte_%'])}</td><td>{pct(r['effet_meteo_%'])}</td><td>{r['type']}</td></tr>"
        for d, r in pires.iterrows())

    html = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Reporting des écarts, {nom_mois}</title>
<style>
@page {{ size: A4; margin: 14mm 15mm; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; color: {ENCRE}; font-size: 10pt; line-height: 1.42; margin: 0; }}
.bandeau {{ background: {PROFOND}; color: #fff; padding: 12px 16px; border-radius: 4px; }}
.bandeau h1 {{ margin: 0; font-size: 16pt; }} .bandeau p {{ margin: 3px 0 0; color: {CLAIR}; font-size: 9pt; }}
.kpis {{ display: flex; gap: 8px; margin: 12px 0; }}
.kpi {{ flex: 1; border: 1px solid {BORDURE}; border-radius: 4px; padding: 7px 10px; }}
.kpi .v {{ font-size: 15pt; font-weight: 700; color: {PETROLE}; }} .kpi .l {{ font-size: 8pt; color: {ARDOISE}; }}
.kpi.a {{ border-color: {AMBRE}; }}
h2 {{ font-size: 11pt; color: {PROFOND}; border-bottom: 1px solid {BORDURE}; padding-bottom: 2px; margin: 14px 0 6px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; }}
th {{ background: {PROFOND}; color: #fff; text-align: left; padding: 3px 6px; font-weight: 600; }}
td {{ border-bottom: 1px solid {BORDURE}; padding: 3px 6px; }}
img {{ width: 100%; }} .petit {{ font-size: 8pt; color: {ARDOISE}; }} .saut {{ break-before: page; }}
</style></head><body>
<div class="bandeau"><h1>Reporting des écarts prévu / réalisé : {nom_mois}</h1>
<p>Consommation électrique France, prévision du lendemain émise la veille à 10 h. Écart = prévu - réalisé.</p></div>

<div class="kpis">
<div class="kpi"><div class="v">{fr(conso_twh, 1)} TWh</div><div class="l">consommation réalisée du mois</div></div>
<div class="kpi a"><div class="v">{fr(mo['wape'], 2)} %</div><div class="l">erreur du modèle (WAPE)</div></div>
<div class="kpi"><div class="v">{fr(mr['wape'], 2)} %</div><div class="l">erreur de RTE J-1 (WAPE)</div></div>
<div class="kpi"><div class="v">{pct(mo['biais'])}</div><div class="l">biais du modèle (RTE : {pct(mr['biais'])})</div></div>
</div>

<h2>Synthèse</h2>
<p>En {nom_mois}, le modèle s'est trompé de <b>{fr(mo['wape'], 2)} %</b> en moyenne, contre <b>{fr(mr['wape'], 2)} %</b> pour la prévision J-1 de RTE :
{"il fait <b>mieux</b> que la référence ce mois-ci" if gagne else "la référence reste <b>meilleure</b> ce mois-ci"}, d'un écart de {fr(abs(mo['wape'] - mr['wape']), 2)} point.
Sur l'ensemble du mois, il {"surestime" if mo['biais'] > 0 else "sous-estime"} la consommation de {fr(abs(mo['biais']), 2)} %.</p>

<h2>Analyse de l'écart du modèle</h2>
<table><tr><th>Composante</th><th>Écart (% de la consommation)</th><th>Lecture</th></tr>
<tr><td>Effet météo</td><td>{pct(effet_meteo)}</td><td>part due à l'erreur de la prévision de température de la veille</td></tr>
<tr><td>Écart propre au modèle</td><td>{pct(ecart_modele)}</td><td>ce que le modèle rate même avec la température observée</td></tr>
<tr><td><b>Écart total (biais)</b></td><td><b>{pct(mo['biais'])}</b></td><td>somme des deux</td></tr></table>
<p>{"L'écart du mois vient d'abord de la <b>prévision météo</b> : avec la température réellement observée, le modèle aurait été plus juste. Améliorer le modèle n'y changerait rien ; c'est la donnée d'entrée qui a manqué." if meteo_dominante else "L'écart du mois vient d'abord du <b>modèle lui-même</b> : la prévision météo était bonne, c'est la relation entre température, calendrier et consommation qui a dérivé. C'est un signal pour réentraîner ou ajouter une variable."}</p>

<h2>Écarts jour par jour</h2>
<img src="{g_jours}">

<div class="saut"></div>
<h2>Erreur moyenne par type de jour (écart journalier absolu)</h2>
<table><tr><th>Type de jour</th><th>Jours</th><th>Modèle</th><th>RTE J-1</th></tr>{lignes_types}</table>

<h2>Les 3 jours les plus mal prévus</h2>
<table><tr><th>Jour</th><th>Écart modèle</th><th>Écart RTE</th><th>dont effet météo</th><th>Type</th></tr>{lignes_pires}</table>

<h2>Ré-estimation proposée</h2>
<p>Biais du modèle sur les trois derniers mois : {" ; ".join(pct(b) for b in b3)}.
{f"Le biais est <b>persistant</b> (même sens, au-delà de 0,5 % trois mois de suite) : la proposition est de <b>corriger les prévisions du mois suivant de {pct(-b3[-1])}</b> et d'avancer le réentraînement." if persistant else "Le biais n'est <b>pas persistant</b> : <b>aucune correction</b> n'est proposée. Sur le backtest, corriger chaque mois du biais du mois précédent dégrade la prévision (2,16 % → 2,40 % d'erreur en temps réel) : un écart isolé se surveille, il ne se corrige pas."}</p>

<h2>Historique : erreur mensuelle depuis mars 2024</h2>
<img src="{g_hist}">
<p class="petit">Jusqu'en août 2026, l'erreur est mesurée sur la consommation consolidée, révisée après coup : elle pénalise RTE
d'environ 2 points, sa prévision visant le temps réel. La comparaison juste commence en septembre 2026 (ligne pointillée).
Backtest glissant : le modèle (LightGBM) est réentraîné chaque mois sur l'historique connu et prévoit chaque jour avec la température
prévue la veille (Open-Meteo, 10 villes pondérées par leur population), comme dans les conditions réelles. Données : RTE éCO2mix (ODRÉ), Open-Meteo.
Projet 29 du portfolio, github.com/valentinratigniet-byte/projet-29-prevision-consommation.</p>
</body></html>"""
    sortie = ICI / "note" / f"reporting_{mois}.html"
    sortie.write_text(html, encoding="utf-8")
    pdf = sortie.with_suffix(".pdf")
    if Path(CHROME).exists():
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", sortie.as_uri()],
                       check=True, capture_output=True)
    print(sortie.name, "modèle", fr(mo["wape"], 2), "% / RTE", fr(mr["wape"], 2), "%")


if __name__ == "__main__":
    main()
