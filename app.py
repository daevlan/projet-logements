"""Application Streamlit : prédiction du prix médian d'un logement.

L'application CHARGE le pipeline sauvegardé dans le notebook 2.
Elle ne réentraîne jamais le modèle.

Lancer : streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/housing_pipeline.joblib")
META_PATH = Path("models/metadata.json")

st.set_page_config(page_title="Prix des logements", page_icon="🏠", layout="wide")


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "Fichiers du modèle introuvables. Exécutez d'abord les notebooks pour "
        "générer `models/housing_pipeline.joblib` et `models/metadata.json`."
    )
    st.stop()

pipeline = load_pipeline()
meta = load_metadata()
FEATURES = meta["features"]            # ordre des colonnes brutes
NUM_RANGES = meta["numeric_ranges"]    # {"colonne": [min, median, max]}
CAT_VALUES = meta["categorical_values"]  # {"colonne": ["val1", "val2", ...]}

st.title("🏠 Prédiction du prix médian d'un logement")
st.caption("Le modèle est chargé depuis un fichier sauvegardé (aucun réentraînement).")

tab_form, tab_csv = st.tabs(["Saisie manuelle", "Fichier CSV"])


def explain(row: pd.DataFrame):
    import matplotlib.pyplot as plt
    import shap

    prep = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X = prep.transform(row)
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]

    values = shap.TreeExplainer(model)(X)
    values.feature_names = names

    # Afficher les valeurs saisies au lieu des valeurs normalisées
    num_cols = [c for c in FEATURES if c not in CAT_VALUES]
    shown = X.copy()
    shown[0, :len(num_cols)] = row[num_cols].iloc[0].to_numpy(dtype=float)
    values.data = shown

    fig = plt.figure()
    shap.plots.waterfall(values[0], show=False)
    st.pyplot(fig)


with tab_form:
    st.subheader("Caractéristiques du logement")
    inputs = {}
    cols = st.columns(3)
    for i, feat in enumerate(FEATURES):
        with cols[i % 3]:
            if feat in CAT_VALUES:
                inputs[feat] = st.selectbox(feat, CAT_VALUES[feat])
            else:
                lo, med, hi = NUM_RANGES[feat]
                inputs[feat] = st.number_input(
                    feat, min_value=float(lo), max_value=float(hi), value=float(med)
                )

    if st.button("Prédire le prix", type="primary"):
        row = pd.DataFrame([inputs], columns=FEATURES)
        pred = float(pipeline.predict(row)[0])
        st.metric("Prix médian prédit", f"{pred:,.0f} $")

        st.subheader("Pourquoi cette prédiction ? (SHAP)")
        try:
            explain(row)
        except Exception as e:  # SHAP non installé ou modèle non compatible
            st.info(f"Explication indisponible : {e}")

with tab_csv:
    st.subheader("Prédictions sur un fichier CSV")
    st.write("Colonnes attendues : " + ", ".join(FEATURES))
    file = st.file_uploader("Choisir un fichier CSV", type="csv")
    if file is not None:
        df = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Colonnes manquantes : {missing}")
        else:
            df["prix_predit"] = pipeline.predict(df[FEATURES])
            st.dataframe(df)
            st.download_button(
                "Télécharger les résultats",
                df.to_csv(index=False).encode("utf-8"),
                "predictions.csv",
                "text/csv",
            )