"""Contrôles rejoués par la CI (sans téléchargement lourd) : python tests/test_pipeline.py

1. Pas de fuite : changer la consommation du jour J ne change aucune variable du jour J.
2. Les trous du passage à l'heure d'hiver ne décalent pas les retards (retards par horodatage).
3. La correction de biais météo retire un biais constant, avec le délai prévu.
4. Calendrier : fériés, ponts et changements d'heure de 2026.
5. Les mesures d'écart (WAPE, biais) sur un cas calculé à la main.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ICI / "modele"), str(ICI / "ingestion")]
from features import VARIABLES, table  # noqa: E402
from ingest import biais_glissant, calendrier  # noqa: E402
import metriques  # noqa: E402,F401  (son auto-contrôle s'exécute dans le main)

cal = calendrier("2025-10-01", "2026-12-31")

# --- données synthétiques : 6 semaines, avec le trou d'une heure du 25/10/2026 comme chez RTE
ts = pd.date_range("2026-10-01", "2026-11-15", freq="30min", tz="UTC", inclusive="left")
ts = ts[~((ts >= "2026-10-25 00:00") & (ts < "2026-10-25 01:00"))]
rng = np.random.default_rng(0)
r = pd.DataFrame({"ts": ts, "conso": 50000 + 5000 * np.sin(np.arange(len(ts)) / 48 * 2 * np.pi) + rng.normal(0, 300, len(ts)),
                  "rte_j1": 50000.0})
h = pd.date_range("2026-09-20", "2026-11-16", freq="h", tz="UTC")
m = pd.DataFrame({"ts": h, "temp_obs": 10 + 5 * np.sin(np.arange(len(h)) / 24 * 2 * np.pi)})
m["temp_prevue"] = m["temp_obs"] + 0.3

# 1. fuite
jour = pd.Timestamp("2026-11-10")
a = table("temp_prevue", r=r, m=m, cal=cal)
r2 = r.copy()
loc = r2["ts"].dt.tz_convert("Europe/Paris").dt.normalize().dt.tz_localize(None)
r2.loc[loc == jour, "conso"] *= 1.5
b = table("temp_prevue", r=r2, m=m, cal=cal)
xa, xb = a[a["jour"] == jour][VARIABLES], b[b["jour"] == jour][VARIABLES]
assert len(xa) == 48 and xa.equals(xb), "fuite : une variable du jour J dépend de la consommation du jour J"
print("1. pas de fuite d'information sur le jour prévu")

# 2. retards par horodatage malgré le trou
t = pd.Timestamp("2026-11-01 01:00", tz="UTC")
assert a.at[t, "conso_j7"] == r.set_index("ts").at[t - pd.Timedelta(days=7), "conso"]
assert np.isnan(a.at[pd.Timestamp("2026-11-01 00:30", tz="UTC"), "conso_j7"])  # tombe dans le trou : absent, pas décalé
print("2. retards J-7 exacts autour du passage à l'heure d'hiver")

# 3. biais météo : +1 °C constant, corrigé dès que la fenêtre a 20 jours, décalée de 7 jours
hh = pd.date_range("2026-01-01", "2026-03-01", freq="h", tz="UTC")
mm = pd.DataFrame({"temp_obs": np.sin(np.arange(len(hh)) / 24)}, index=hh)
mm["temp_prevue_brute"] = mm["temp_obs"] + 1.0
b = biais_glissant(mm)
assert b[: "2026-01-26"].isna().all() and b.first_valid_index() == pd.Timestamp("2026-01-27", tz="UTC") and np.allclose(b["2026-02-10":], 1.0)
print("3. biais météo constant retiré, à partir du 27e jour (20 jours de fenêtre + 7 jours de délai)")

# 4. calendrier
c = cal.set_index("jour")
assert c.at[pd.Timestamp("2026-05-14"), "ferie"] and c.at[pd.Timestamp("2026-05-15"), "pont"]  # Ascension + pont
assert c.at[pd.Timestamp("2026-10-25"), "changement_heure"] and not c.at[pd.Timestamp("2026-10-26"), "changement_heure"]
assert c["changement_heure"].sum() == 3  # 26/10/2025, 29/03/2026, 25/10/2026
print("4. fériés, ponts et changements d'heure corrects")

# 5. mesures
import runpy  # noqa: E402
runpy.run_path(str(ICI / "modele" / "metriques.py"), run_name="__main__")
print("tous les contrôles passent")
