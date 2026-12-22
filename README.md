# Prédiction du prix des logements en Californie

Projet final du cours **Python Avancé & Librairies IA**.
Cas choisi : **Machine Learning classique sur données tabulaires (régression)**.

Le projet prédit le prix médian d'un quartier californien à partir de ses caractéristiques (revenu médian, position géographique, proximité de l'océan, etc.), explique chaque prédiction avec SHAP et propose une application web Streamlit.

## Équipe

| N° | Membre |
|----|--------|
| 1 | Sita FAYAMA |
| 2 | Feuzane OUATTARA |
| 3 | Cheick BAMBA |
| 4 | Xavier OLAMA |
| 5 | Nolan CLEMENT |

## Jeu de données

- **Source :** [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) (Kaggle, recensement californien de 1990).
- **Taille :** 20 640 quartiers, 10 colonnes. La cible est `median_house_value`.
- **Particularités :** 207 valeurs manquantes dans `total_bedrooms`, une variable catégorielle (`ocean_proximity`), et un prix plafonné à 500 001 USD.
- **Nettoyage :** suppression des 965 lignes au prix plafonné (19 675 lignes restantes). Découpage unique en train (70 %), validation (15 %) et test (15 %) avec `random_state=42`.

## Méthode

- **Prétraitement** (scikit-learn `Pipeline` + `ColumnTransformer`, appris sur le train uniquement) :
  - variables numériques : imputation par la médiane, puis `StandardScaler` ;
  - variable catégorielle : imputation par la valeur la plus fréquente, puis `OneHotEncoder`.
- **Modèles comparés :** Ridge, Random Forest, Gradient Boosting.
- **Modèle final :** Gradient Boosting réglé par `GridSearchCV` (validation croisée à 3 plis sur le train) : `learning_rate=0.1`, `max_depth=5`, `n_estimators=400`.
- **Explicabilité :** importances du modèle et SHAP (global, puis prédictions correctes et incorrectes).

## Résultats

| Ensemble | RMSE (USD) | MAE (USD) | R² |
|---|---|---|---|
| Train | 27 491 | 19 712 | 0,921 |
| Validation | 41 419 | 28 508 | 0,815 |
| **Test** | **43 391** | **29 459** | **0,811** |

Comparaison avant réglage (validation) : Ridge R² 0,605 ; Random Forest R² 0,792 ; Gradient Boosting R² 0,733 (paramètres par défaut).

Le modèle est bien centré mais sous-estime les logements les plus chers. Les détails et les graphiques sont dans `notebooks/` et `figures/`.

## Structure du dépôt

```
projet-logements/
├── README.md
├── requirements.txt
├── app.py                          # application Streamlit
├── report.pdf                      # rapport final
├── presentation.pptx               # présentation
├── data/
│   ├── housing.csv                 # données brutes
│   └── processed/                  # train.csv, val.csv, test.csv
├── notebooks/
│   ├── 01_exploration_nettoyage.ipynb
│   ├── 02_modele_pipeline.ipynb
│   └── 03_explicabilite.ipynb
├── models/
│   ├── housing_pipeline.joblib     # pipeline complet entraîné
│   └── metadata.json               # colonnes et plages pour le formulaire
└── figures/                        # graphiques du rapport
```

## Installation

Prérequis : Python 3.12 ou plus récent (version minimale exigée par numpy, scikit-learn et shap dans les versions de `requirements.txt`).

```bash
git clone https://github.com/daevlan/projet-logements.git
cd projet-logements
python -m venv .venv
```

Activer l'environnement :

```bash
# Windows (PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre dans le navigateur (en général sur `http://localhost:8501`). Elle **charge** le pipeline sauvegardé dans `models/` et ne réentraîne jamais le modèle.

Deux onglets :

1. **Saisie manuelle** : renseigner les caractéristiques du logement, puis cliquer sur « Prédire le prix ». L'application affiche le prix prédit et un graphique SHAP qui explique la prédiction.
2. **Fichier CSV** : téléverser un fichier avec les colonnes attendues (par exemple `data/processed/test.csv`) pour obtenir une prédiction par ligne, puis télécharger les résultats.

## Reproduire l'entraînement

Pour régénérer les données découpées, le modèle et les figures, exécuter les notebooks **dans l'ordre**, depuis le dossier `notebooks/` :

1. `01_exploration_nettoyage.ipynb` : exploration, nettoyage, découpage ;
2. `02_modele_pipeline.ipynb` : pipeline, comparaison, réglage, évaluation, sauvegarde dans `models/` ;
3. `03_explicabilite.ipynb` : SHAP et analyse des erreurs.

Les fichiers `models/` et `data/processed/` sont déjà fournis : l'application fonctionne sans relancer les notebooks.

## Vidéo de présentation

Lien : https://youtu.be/87AQUZbbRgY

La vidéo est disponible en français et propose des sous-titres en français et en anglais, sélectionnables dans les paramètres du lecteur YouTube (Paramètres ⚙️ → Sous-titres).

## Limites

- Les données sont des moyennes par quartier (pas des logements individuels) et datent de 1990.
- Le modèle sous-estime les prix très élevés, et 27 quartiers à 500 000 USD exacts sont restés dans les données après le nettoyage.
- Le Random Forest n'a pas été réglé, donc la comparaison finale entre modèles n'est pas parfaitement équitable.