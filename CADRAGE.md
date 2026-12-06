# Projet 29 : prévoir la consommation électrique du lendemain

*Cadrage du 06/12/2026.*

## Question métier

Chaque jour avant midi, RTE publie sa prévision de la consommation française du lendemain (« prévision J-1 »).
Un fournisseur ou un responsable d'équilibre qui se trompe paie l'écart.

1. **Un modèle simple et ouvert peut-il approcher la prévision J-1 de RTE ?** Si oui, de combien en est-il loin ? L'écart se mesure en WAPE et en MAPE sur un backtest glissant.
2. **Où se trouvent les erreurs ?** On regarde les jours fériés, les ponts, les vagues de froid, les changements d'heure et les vacances, et on cherche si les sous-estimations sont systématiques.
3. **Livrable métier** : un **reporting mensuel des écarts entre le prévu et le réalisé**, rédigé comme en contrôle de gestion. Il donne l'écart et le biais, décompose l'écart en effet météo et effet calendrier, et propose une ré-estimation.

## Données (étape 0 vérifiée le 06/12)

| Source | Contenu | Accès |
|---|---|---|
| ODRÉ `eco2mix-national-cons-def` | Consommation France (pas de 30 min), prévisions RTE J-1 et J (pas de 15 min), 2012 → 31/08/2026 | API Opendatasoft, export CSV, sans clé |
| ODRÉ `eco2mix-national-tr` | Même chose en temps réel (pas de 15 min), 01/09/2026 → aujourd'hui | Idem |
| Open-Meteo `archive-api` | Température observée (ERA5), horaire | Sans clé |
| Open-Meteo `historical-forecast-api` | **Prévisions météo telles qu'elles étaient publiées** à l'époque (depuis 2022) | Sans clé |
| Calendrier | Jours fériés, vacances scolaires (3 zones), changements d'heure | `holidays` + data.education.gouv.fr |

La collecte Eco2mix du projet 18 sur le VPS n'est pas nécessaire : l'open data couvre toute la période.

## Le piège à éviter : la fuite d'information

RTE prévoit J+1 avec la **prévision** météo de la veille. Un modèle entraîné et évalué avec la température **observée** le jour J dispose d'une information que RTE n'avait pas. La comparaison serait flatteuse et fausse.

- **Entraînement** : on utilise la température observée, sur toute l'histoire.
- **Évaluation contre RTE** : on utilise la température **prévue la veille** (historical-forecast). C'est pourquoi la fenêtre de comparaison commence en 2022.
- On mesure les deux versions, et l'écart entre elles chiffre ce que coûte l'erreur de la prévision météo.

La température est une moyenne de grandes villes pondérée par leur population. Elle sert d'approximation de la « température France » utilisée par RTE.

## Chaîne

1. **Ingestion** (Python, DuckDB) : CSV ODRÉ, météo (10 villes, pondération INSEE), calendrier.
2. **Références** : une prévision naïve (même demi-heure la semaine précédente), une prévision saisonnière (statsforecast) et la **prévision J-1 de RTE**.
3. **Modèle** : LightGBM sur le calendrier, les jours fériés et ponts, la température, ses retards et ses lissages (inertie thermique), et la consommation de J-7. La prévision est produite la veille à 10 h, comme RTE.
4. **Backtest glissant** : réentraînement mensuel, prévision jour par jour sur 2023 → 2026. On mesure le WAPE, le MAPE, le biais et le pire jour.
5. **MLflow** (local) : chaque essai conserve ses paramètres, ses scores et son modèle.
6. **Reporting mensuel des écarts** : une note PDF d'une à deux pages par mois, plus une synthèse.
7. **API FastAPI** sur le VPS : elle sert la prévision du lendemain, recalculée par un cron quotidien. Elle tourne en conteneur avec une limite mémoire de 256 Mo, pour respecter la règle de la moitié du quota.

## Ce qui sera montré

- Le **score honnête**, avec la météo prévue. Si RTE fait mieux, on le dit et on chiffre l'écart.
- Une analyse d'erreurs par type de jour.
- Un reporting écrit pour un contrôleur de gestion ou un acheteur d'énergie.
- Le vocabulaire travaillé : écart prévu/réalisé, biais, ré-estimation, WAPE, MAPE, MLOps.

## Hors périmètre

- La prévision régionale et la production renouvelable.
- L'infra-journalier (J) : seul le J-1 est traité.
- La version payante d'Open-Meteo et les API RTE avec compte.

## Étapes

| # | Étape | Sortie |
|---|---|---|
| 1 | Ingestion + contrôles (trous, changements d'heure, doublons 15/30 min) | `data/*.parquet`, tests |
| 2 | Références (naïve, saisonnière, RTE J-1) | premier tableau de scores |
| 3 | LightGBM + backtest glissant + MLflow | scores température observée / prévue |
| 4 | Analyse des erreurs | top 20 des pires jours, expliqués |
| 5 | Reporting mensuel des écarts | `note/` PDF |
| 6 | API FastAPI + cron VPS | URL de démo |
| 7 | README, CI, publication | dépôt public |
