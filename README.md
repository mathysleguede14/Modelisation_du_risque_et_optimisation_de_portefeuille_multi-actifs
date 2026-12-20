# Modelisation_du_risque_et_optimisation_de_portefeuille_multi-actifs

Python · Économétrie financière · Gestion de portefeuille · Streamlit

## 1. Présentation du projet

Ce projet s'inscrit dans une démarche d'apprentissage de l'économétrie appliquée à la finance et de l'ingénierie financière. L'objectif est de mettre en pratique les connaissances statistiques et financières à travers une étude empirique, depuis la collecte des données jusqu'à l'interprétation des résultats.

**Problématique : la modélisation conditionnelle de la covariance permet-elle de mieux réduire le risque d'un portefeuille de variance minimale hors échantillon ?**

L'étude compare quatre estimateurs de covariance en conservant la même fonction objectif et les mêmes contraintes d'allocation. Elle cherche à évaluer l'intérêt d'un modèle plus complexe, sans présupposer sa supériorité.

## 2. Données financières

Les prix ajustés journaliers proviennent de Yahoo Finance, de janvier 2011 à novembre 2026 (date de fin exclusive : 27 novembre 2026).

| Classe d'actifs | ETF |
|---|---|
| Actions | SPY, EFA, EEM |
| Obligations | IEF, TIP, LQD, HYG |
| Or | GLD |
| Matières premières | DBC |
| Immobilier coté | VNQ |

Les estimations utilisent les rendements logarithmiques. Le backtest utilise les rendements simples. Le taux sans risque est approximé à partir du taux des bons du Trésor américain à 13 semaines (`^IRX`), converti en taux journalier et décalé d'une séance.

## 3. Méthodologie

### Diagnostics économétriques

| Test | Objectif |
|---|---|
| ADF | Tester la présence d'une racine unitaire |
| Jarque-Bera | Tester la normalité des rendements |
| ARCH-LM | Détecter des effets ARCH |

Le filtre de sélection repose uniquement sur le test ADF au seuil de 5 %, appliqué aux données disponibles jusqu'à fin 2018. Les autres tests servent à caractériser les rendements et à motiver la modélisation conditionnelle du risque.

### Estimation de la covariance

| Estimateur | Principe |
|---|---|
| Empirique | Covariance historique |
| EWMA | Pondération exponentielle des observations récentes (lambda = 0,94) |
| Ledoit-Wolf | Régularisation de la matrice de covariance |
| GARCH(1,1)-CCC | Prévision des volatilités individuelles et corrélations des résidus standardisés supposées constantes sur l'horizon de prévision |

La covariance GARCH-CCC est construite sous la forme $\Sigma = DRD$, où $D$ contient les volatilités prévues et $R$ les corrélations estimées. En cas de non-convergence du GARCH, le programme signale l'incident et utilise la covariance empirique.

### Optimisation de portefeuille

La stratégie minimise la variance du portefeuille :

$$\min_w w^\top \Sigma w$$

Sous les contraintes suivantes :

- Somme des poids égale à 100 %.
- Poids individuels compris entre 0 et 40 % (pas de vente à découvert).
- Rebalancement toutes les 21 séances.
- Coût de transaction de 5 points de base par unité de turnover (achats et ventes), hors allocation initiale.

L'optimisation est réalisée avec SciPy (SLSQP). Elle ne cherche pas à maximiser le rendement espéré.

### Protocole temporel

| Période | Rôle |
|---|---|
| 2011–2013 | Historique initial pour les estimations |
| 2014–2018 | Exploration et diagnostics |
| 2019–2021 | Validation et sélection de la fenêtre d'estimation |
| 2022–novembre 2026 | Évaluation historique hors échantillon |

Trois fenêtres sont comparées en validation : 126, 252 et 504 séances. La fenêtre commune est choisie selon la volatilité réalisée du GARCH sur cette période, puis conservée sur le test. À chaque rebalancement, les estimations utilisent uniquement les observations antérieures à la date d'allocation.

Les stratégies sont comparées à trois références : portefeuille équipondéré (1/N), SPY et portefeuille 60/40 SPY/IEF.

### Évaluation financière et statistique

Les principaux indicateurs sont le rendement annualisé, la volatilité annualisée, le ratio de Sharpe, le maximum drawdown et le turnover annualisé. Les rendements du backtest intègrent les coûts de transaction.

Un bootstrap stationnaire apparié (2 000 réplications, blocs de longueur moyenne de 21 séances) permet d'estimer des intervalles de confiance à 95 % pour les écarts de volatilité et de Sharpe entre le GARCH et les autres stratégies.

## 4. Principaux résultats

Résultats historiques issus du rapport de l'étude :

| Indicateur | Résultat |
|---|---:|
| Volatilité annualisée GARCH-CCC | 5,99 % |
| Volatilité annualisée 1/N | 9,43 % |
| Écart relatif de volatilité GARCH / 1/N | −36,43 % |
| IC à 95 % de cet écart | [−43,75 % ; −30,10 %] |
| Exposition obligataire finale GARCH | 94,50 % |

La stratégie de variance minimale réduit la volatilité observée face aux allocations de référence. Toutefois, les intervalles de confiance ne permettent pas d'établir un avantage du GARCH-CCC sur les trois autres estimateurs de covariance. Cela ne démontre pas leur équivalence.

La réduction du risque s'accompagne d'un rendement inférieur à celui du portefeuille équipondéré sur la période étudiée. Le GARCH génère également davantage de transactions que l'estimateur empirique. La forte concentration obligataire finale souligne les limites d'une optimisation sans contrainte par classe d'actifs.

**Conclusion :** la complexité d'un modèle ne garantit pas une meilleure gestion du risque. Le choix de l'estimateur doit aussi tenir compte du rendement, de la stabilité des allocations et des coûts de transaction.

Le détail des résultats et leur interprétation figurent dans le [rapport d'analyse (PDF)](Rapport_resultat.pdf).

## 5. Interface Streamlit

L'application permet de consulter les résultats à travers cinq onglets :

1. Synthèse : principaux résultats et protocole temporel.
2. Économétrie : diagnostics statistiques et évolution des actifs.
3. Optimisation : comparaison des fenêtres et allocations.
4. Backtesting : performances et stabilité des portefeuilles.
5. Conclusion : intervalles de confiance et limites de l'étude.

## 6. Structure du projet

```text
.
├── README.md
├── requirements.txt
├── config.py          # Paramètres de l'étude
├── down.py            # Téléchargement des données
├── clean.py           # Nettoyage des données
├── econometrie.py     # Rendements, tests et sélection des actifs
├── quant.py           # Covariances, optimisation, backtest et bootstrap
├── main.py            # Exécution du pipeline
├── app.py             # Interface Streamlit
└── Rapport_resultat.pdf
```

## 7. Installation et exécution

Depuis le dossier du projet, sous Windows (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Exécution du pipeline dans le terminal :

```powershell
python main.py
```

Lancement de l'interface :

```powershell
python -m streamlit run app.py
```

Une connexion Internet est nécessaire pour télécharger les données. Les calculs GARCH et bootstrap peuvent prendre plusieurs minutes. Les résultats peuvent varier si le fournisseur révise ses données.

Principales bibliothèques : NumPy, Pandas, SciPy, Statsmodels, ARCH, Scikit-learn, yfinance, Streamlit et Plotly.

## 8. Limites et perspectives

- Univers d'actifs sélectionné rétrospectivement et période historique unique.
- Corrélations supposées constantes sur l'horizon de prévision du GARCH-CCC.
- Fenêtre commune sélectionnée selon le critère de volatilité du GARCH.
- Absence de contrainte de diversification par classe d'actifs.
- Coûts de transaction simplifiés et risque de change non couvert.
- Intervalles de confiance sans correction pour comparaisons multiples.
- La période de test a déjà été observée lors du développement : elle ne constitue pas une nouvelle validation indépendante.

Des fonctions complémentaires d'évaluation des prévisions et de robustesse sont présentes dans `quant.py`, mais ne sont pas exécutées par défaut. Une perspective serait de comparer les estimateurs sur différents univers d'actifs et de tester la sensibilité aux contraintes d'allocation.

## 9. Références théoriques

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Bollerslev, T. (1986). *Generalized Autoregressive Conditional Heteroskedasticity*. Journal of Econometrics.
- Bollerslev, T. (1990). *Modelling the Coherence in Short-Run Nominal Exchange Rates: A Multivariate Generalized ARCH Model*. Review of Economics and Statistics.
- Ledoit, O. et Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*. Journal of Multivariate Analysis.
- Politis, D. N. et Romano, J. P. (1994). *The Stationary Bootstrap*. Journal of the American Statistical Association.

---

Projet personnel à vocation pédagogique.
