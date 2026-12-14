from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "tfidf_logreg.joblib"

st.set_page_config(page_title="Classification de comptes rendus", page_icon="🩺")

st.title("Classification de comptes rendus médicaux")
st.write(
    "Saisissez un compte rendu synthétique en français pour obtenir "
    "une spécialité prédite."
)

if not MODEL_PATH.exists():
    st.error(
        "Modèle introuvable. Exécutez d'abord la cellule de sauvegarde "
        "dans 04_baseline_tfidf.ipynb."
    )
    st.stop()

@st.cache_resource
def charger_modele(path):
    return joblib.load(path)

model = charger_modele(str(MODEL_PATH))

report = st.text_area(
    "Compte rendu",
    height=180,
    placeholder="Collez ou écrivez un compte rendu ici…"
)

if st.button("Prédire la spécialité"):
    if not report.strip():
        st.warning("Veuillez saisir un compte rendu.")
    else:
        prediction = model.predict([report])[0]
        probabilities = model.predict_proba([report])[0]
        classes = model.classes_

        top_indices = probabilities.argsort()[::-1][:3]

        st.subheader(f"Spécialité prédite : {prediction}")
        st.write("Trois prédictions les plus probables :")

        results = pd.DataFrame({
            "Spécialité": classes[top_indices],
            "Probabilité": probabilities[top_indices],
        })
        results["Probabilité"] = results["Probabilité"].map(
            lambda value: f"{value:.1%}"
        )

        st.dataframe(results, hide_index=True, use_container_width=True)

st.caption(
    "Prototype pédagogique évalué sur des données synthétiques. "
    "Ne pas utiliser pour une décision médicale."
)