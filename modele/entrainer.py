"""Entraîne le modèle de production sur tout l'historique (mêmes paramètres que le backtest) -> api/modele.txt + run MLflow."""
import sys
from pathlib import Path

import lightgbm as lgb
import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import PARAMS  # noqa: E402
from features import VARIABLES, apprentissage, cible, table  # noqa: E402

ICI = Path(__file__).resolve().parent.parent
d = table("temp_obs")
app = apprentissage(d)
modele = lgb.LGBMRegressor(**PARAMS).fit(app[VARIABLES], cible(app))
modele.booster_.save_model(str(ICI / "api" / "modele.txt"))

mlflow.set_tracking_uri(f"sqlite:///{(ICI / 'mlflow.db').as_posix()}")
mlflow.set_experiment("prevision-conso-j1")
with mlflow.start_run(run_name="production"):
    mlflow.log_params({**PARAMS, "fin_apprentissage": str(app["jour"].max().date()), "lignes": len(app)})
    mlflow.log_artifact(str(ICI / "api" / "modele.txt"))
imp = sorted(zip(modele.booster_.feature_importance("gain"), VARIABLES), reverse=True)
print("modèle de production :", len(app), "demi-heures jusqu'au", app["jour"].max().date())
print("variables les plus utiles :", ", ".join(v for _, v in imp[:6]))
