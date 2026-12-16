# Prédiction du prix des logements

Projet final – Python Advanced AI Libraries.
Cas : machine learning classique sur données tabulaires (régression).
Jeu de données : California Housing (`housing.csv`, avec la colonne `ocean_proximity`).

## Contenu du dépôt

| Élément | Description |
|---|---|
| `notebooks/01_exploration_nettoyage.ipynb` | Exploration, nettoyage, découpage train/validation/test (graine fixe) |
| `notebooks/02_modele_pipeline.ipynb` | Pipeline scikit-learn, réglage par validation croisée, métriques sur le test, sauvegarde |
| `notebooks/03_explicabilite.ipynb` | SHAP, prédictions correctes et incorrectes |
| `app.py` | Application Streamlit |
| `models/` | Pipeline entraîné (`housing_pipeline.joblib`) et `metadata.json` |
| `requirements.txt` | Bibliothèques et versions |
| `report.pdf` | Rapport final |
| `presentation.pptx` | Présentation |

## Installation

```bash
git clone <URL_DU_DEPOT>
cd <NOM_DU_DEPOT>
python -m venv .venv
# Windows : .venv\Scripts\activate
# macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

L'application charge `models/housing_pipeline.joblib` : elle ne réentraîne pas le modèle.
Si les fichiers du dossier `models/` sont absents, exécutez les notebooks dans l'ordre (01, 02, 03).

## Utilisation

1. Onglet **Saisie manuelle** : renseigner les caractéristiques du logement, puis cliquer sur « Prédire le prix ». Le prix prédit et l'explication SHAP s'affichent.
2. Onglet **Fichier CSV** : téléverser un CSV avec les colonnes attendues pour obtenir une prédiction par ligne.

## Vidéo de démonstration

Lien : <À COMPLÉTER si la vidéo dépasse 100 Mo>

## Équipe

<Noms des membres du groupe>
Sita FAYAMA
Feuzane OUATTARA
Cheick BAMBA
Xavier OLAMA
Nolan CLEMENT