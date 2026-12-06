# Prévoir la consommation électrique du lendemain, et expliquer chaque mois l'écart prévu / réalisé

[![CI](https://github.com/valentinratigniet-byte/projet-29-prevision-consommation/actions/workflows/ci.yml/badge.svg)](https://github.com/valentinratigniet-byte/projet-29-prevision-consommation/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB) ![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32) ![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2) ![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688) ![Docker](https://img.shields.io/badge/Docker-VPS-2496ED) ![Licence MIT](https://img.shields.io/badge/licence-MIT-555)

**Livrable : [reporting mensuel des écarts, octobre 2026 (PDF, 2 pages)](note/reporting_2026-10.pdf)** ·
**API en ligne : [prévision de demain](https://conso.76.13.43.130.sslip.io/prevision/demain)** (mise à jour chaque matin) ·
données ouvertes RTE et Open-Meteo, 2012-2026

Chaque jour à 10 h, RTE publie sa prévision de la consommation électrique française du lendemain, demi-heure par
demi-heure. Ce projet construit une prévision concurrente avec des données publiques, la juge honnêtement face à
celle de RTE, la met en production sur un serveur, et en tire ce qu'un contrôleur de gestion produirait : un
reporting mensuel qui dit de combien on s'est trompé, pourquoi, et s'il faut corriger.

## Question

**Avec les seules données publiques, peut-on prévoir la consommation du lendemain aussi bien que RTE ? Et quand
la prévision se trompe, la faute en revient-elle à la météo ou au modèle ?**

## Résultats

Erreur moyenne en % de la consommation (WAPE) et biais (prévu − réalisé), sur les mêmes demi-heures pour tous :

| Prévision | Avr. 2024 → août 2026 (consolidé) | Sept. → nov. 2026 (temps réel) |
|---|---|---|
| Naïve : même demi-heure, 7 jours plus tôt | 6,46 % · biais +0,15 % | 5,73 % · biais −2,97 % |
| Statistique : MSTL (saisons jour + semaine, sans météo) | 3,74 % · biais −0,11 % | 2,98 % · biais −0,38 % |
| **Modèle, température prévue la veille** | **2,08 % · biais +0,22 %** | **2,16 % · biais +0,61 %** |
| Modèle, température observée (borne haute) | 2,05 % | 2,05 % |
| RTE J-1 | 2,70 % · biais −2,15 % | **1,42 %** · biais +0,34 % |
| RTE J-1 recalé de son biais du mois précédent | 2,10 % | 1,76 % |

Ce qu'il faut en retenir :

- **Le modèle divise par trois l'erreur de la prévision naïve**, de 6,5 % à 2,1 %. Il fait aussi mieux que la
  référence statistique MSTL (3,7 %), qui ne voit ni la météo ni le calendrier : c'est ce que rapportent ces variables.
- **RTE reste meilleur, et c'est la comparaison temps réel qui le montre** : 1,42 % contre 2,16 %. Sur la période
  consolidée, RTE semble moins bon (2,70 %), mais c'est un artefact de périmètre (voir plus bas). Une fois ce biais
  retiré, les deux prévisions font jeu égal (2,10 % contre 2,08 %).
- **La météo prévue ne coûte qu'un dixième de point** (2,16 % contre 2,05 % avec la température réellement
  observée). L'essentiel de l'erreur vient donc du modèle, pas de la prévision météo, une fois corrigé le biais
  de cette dernière (voir l'étape 3 de la démarche).
- **Les jours les plus mal prévus sont les retournements de température.** Le 22/11/2025, la température a chuté
  de 12,5 °C en une semaine : erreur de 12,6 %, contre 2,9 % pour RTE. Les jours fériés et les ponts suivent
  ([erreur par type de jour](resultats/erreurs_par_type.csv), [20 pires jours expliqués](resultats/pires_jours.csv)).

## Démarche

**1. Partir de la référence, pas du modèle.** La comparaison se fait contre deux références : la prévision naïve
(J-7) et celle de RTE, publiée dans les mêmes fichiers que la consommation. Un modèle qui ne bat pas la naïve ne
sert à rien ; celui qui ne s'approche pas de RTE n'a pas d'intérêt opérationnel.

**2. Interdire la fuite d'information.** La prévision est émise la veille à 10 h. Les retards de consommation
s'arrêtent donc à J-2 (`conso_j2`, `conso_j7`, `conso_j14`, et la moyenne du même jour de la semaine précédente). Ils
sont calculés par horodatage, pas par ligne, sinon les trous du passage à l'heure d'hiver décaleraient tout. Un test
le vérifie : changer la consommation du jour J ne change aucune variable du jour J.

**3. Évaluer avec la météo qu'on aurait eue, pas avec celle qui s'est produite.** Le modèle est entraîné sur la
température observée (10 villes pondérées par leur population, Open-Meteo ERA5). Il est jugé avec la température
**prévue la veille**, archivée par Open-Meteo depuis 2024. Cette prévision s'est révélée plus chaude que l'observé
de 0,83 °C en moyenne. Je la corrige par une moyenne glissante de l'écart sur 60 jours, heure par heure, décalée de
7 jours pour n'utiliser que ce qui était connu : biais ramené à 0,01 °C, erreur moyenne de 0,96 °C à 0,55 °C.

**4. Prédire une évolution plutôt qu'un niveau.** Un premier modèle prédisait directement les mégawatts. Il
surestimait de 2,5 à 2,9 % : les arbres de décision n'extrapolent pas, et la baisse durable de consommation
depuis 2022 (sobriété, prix) sort de ce qu'ils ont vu. Le modèle prédit désormais le **rapport** à la consommation
du même jour de la semaine précédente, avec l'écart de température entre les deux. Le biais tombe à +0,2 %.

**5. Backtester comme en production.** Le LightGBM (objectif L1) est réentraîné chaque mois sur tout l'historique
connu, de mars 2024 à novembre 2026 : 33 réentraînements, chacun prévoyant le mois suivant jour par jour. Le
confinement de 2020 est exclu de l'apprentissage. Chaque modèle et chaque période sont tracés dans MLflow.

**6. Se méfier du périmètre de la cible.** Jusqu'en août 2026, la consommation publiée est **consolidée**, révisée
après coup ; depuis septembre, elle est en **temps réel**. Or RTE prévoit la consommation temps réel. Mesuré sur
le consolidé, RTE paraît biaisé de −2 % depuis 2023, contre −0,5 % avant 2022. Mesuré sur le temps réel, son biais
n'est plus que de +0,3 %. D'où les deux périodes du tableau, et la variante « recalée ».

**7. Expliquer l'écart, et ne corriger que ce qui persiste.** Le reporting mensuel décompose l'écart du modèle en
**effet météo** (écart entre la prévision faite avec la température prévue et celle faite avec la température
observée) et **écart propre au modèle**. Il le ventile par type de jour, explique les trois pires jours, puis propose
ou non une ré-estimation. Le backtest montre qu'un recalage systématique sur le biais du mois précédent *dégrade* la prévision (2,16 % → 2,40 % en
temps réel) : le reporting ne propose donc une correction que si le biais persiste trois mois dans le même sens.

La référence statistique MSTL est réajustée chaque jour sur les 8 dernières semaines, avec la même origine que
RTE (la veille à 9 h 30), dans un script à part qui enregistre chaque mois et reprend s'il est interrompu.
**Ce que j'ai écarté :** l'entraînement sur les seules années récentes (un peu
meilleur en été, moins bon en hiver) et le recalage automatique (voir ci-dessus).

## Mise en production

Une tâche quotidienne (cron, 8 h UTC) récupère la consommation temps réel des trois dernières semaines (ODRÉ),
la prévision météo des 10 villes avec ses 75 derniers jours d'historique pour la correction de biais, et prévoit
le lendemain. Elle complète aussi les fichiers des jours passés avec le réalisé. FastAPI sert le résultat :

| Adresse | Contenu |
|---|---|
| [`/prevision/demain`](https://conso.76.13.43.130.sslip.io/prevision/demain) | 48 demi-heures : prévision, RTE J-1, réalisé quand il est publié |
| `/prevision/{AAAA-MM-JJ}` | une prévision passée |
| [`/ecarts`](https://conso.76.13.43.130.sslip.io/ecarts) | erreur et biais du modèle et de RTE sur les jours complets |
| [`/sante`](https://conso.76.13.43.130.sslip.io/sante) | date de la dernière prévision |

Conteneur Docker derrière Traefik (HTTPS Let's Encrypt), limité à 256 Mo (35 Mo utilisés). La fraîcheur de la
prévision est suivie sur la [page de statut](https://statut.76.13.43.130.sslip.io) du serveur.

## Structure

```
ingestion/ingest.py     RTE (ODRÉ), météo observée et prévue (Open-Meteo), calendrier (fériés, ponts, vacances, heure)
modele/features.py      table de variables, sans fuite ; cible = rapport à la semaine précédente
modele/backtest.py      réentraînement mensuel, prévisions avec température observée et prévue
modele/mstl.py          référence statistique MSTL, un fichier par mois, reprise après interruption
modele/scores.py        WAPE, MAPE, biais, RMSE par période ; runs MLflow
modele/entrainer.py     modèle de production -> api/modele.txt
analyse/erreurs.py      erreur par type de jour, 20 pires jours avec leur explication
note/reporting.py       reporting mensuel prévu / réalisé (HTML -> PDF)
api/                    tâche quotidienne, FastAPI, Dockerfile, docker-compose
tests/test_pipeline.py  fuite, retards, correction météo, calendrier, mesures (rejoués par la CI)
```

## Lancer

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python ingestion/ingest.py tout        # ~30 min la première fois (Open-Meteo limite le débit)
python modele/backtest.py              # ~25 min
python modele/mstl.py                  # ~35 min, reprend où il s'est arrêté
python modele/scores.py
python analyse/erreurs.py
python note/reporting.py 2026-10       # mois au choix ; par défaut le dernier mois complet
python modele/entrainer.py && python api/prevoir.py
uvicorn api.app:app
```

## Limites

- Une seule température nationale pondérée : ni nébulosité, ni vent, ni production locale (autoconsommation solaire).
- Trois mois de comparaison en temps réel seulement : à suivre au fil des reportings.
- Pas d'intervalle de prévision : le modèle donne une valeur centrale.

Données : [RTE éCO2mix via ODRÉ](https://odre.opendatasoft.com) (Licence Ouverte), [Open-Meteo](https://open-meteo.com) (CC BY 4.0),
[calendrier scolaire](https://data.education.gouv.fr) (Licence Ouverte).
