"""Application de démonstration : prédire la spécialité d'un compte rendu médical.

Modèle : TF-IDF + régression logistique (modèle final, phase 12).
Usage  : streamlit run app/app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
EXEMPLE_LIBRE = "Écrire ou coller mon propre texte"
MOTS_MIN = 10  # en dessous, trop peu de mots connus pour se prononcer


@st.cache_resource
def charger_modele():
    return joblib.load(RACINE / "models" / "baseline_tfidf.joblib")


@st.cache_data
def charger_exemples():
    """Un compte rendu par spécialité, tiré de la validation (jamais vu à l'entraînement)."""
    data = pd.read_json(RACINE / "data" / "final" / "comptes_rendus.jsonl", lines=True)
    val = data[data["split"] == "val"].sample(frac=1, random_state=42)
    return val.groupby("specialite").head(1).sort_values("specialite").reset_index(drop=True)


def predire(model, texte):
    """Probabilités par spécialité (décroissantes) et mots qui ont le plus compté pour la première."""
    proba = pd.Series(model.predict_proba([texte])[0], index=model.classes_).sort_values(ascending=False)
    x = model["tfidf"].transform([texte])
    k = list(model.classes_).index(proba.index[0])
    poids = x.toarray()[0] * model["model"].coef_[k]
    mots = pd.Series(poids, index=model["tfidf"].get_feature_names_out())
    return proba, mots[mots > 0].sort_values(ascending=False).head(10), x.nnz


st.set_page_config(page_title="Classification de comptes rendus médicaux", page_icon="🩺")
st.title("Spécialité d'un compte rendu médical")
st.write("Le modèle lit un compte rendu en français et propose la spécialité la plus probable parmi 15.")
st.warning("Démonstration pédagogique, entraînée sur des textes **synthétiques**. Ne pas l'utiliser pour "
           "une décision médicale et ne pas y coller de données de vrais patients.")

model = charger_modele()
exemples = charger_exemples()

choix = st.selectbox("Choisir un exemple ou écrire un texte",
                     [EXEMPLE_LIBRE] + [f"Exemple {i + 1}" for i in range(len(exemples))])
exemple = None if choix == EXEMPLE_LIBRE else exemples.iloc[int(choix.split()[1]) - 1]
texte = st.text_area("Compte rendu", value="" if exemple is None else exemple["texte"], height=320,
                     key=f"texte_{choix}")

if st.button("Prédire la spécialité", type="primary"):
    proba, mots, n_connus = predire(model, texte)
    if n_connus < MOTS_MIN:
        st.error("Texte trop court ou trop éloigné d'un compte rendu en français : le modèle ne peut pas se prononcer.")
    else:
        st.subheader(f"Spécialité proposée : {proba.index[0]}")
        # Seuils observés sur la validation (phase 11) : 98 % de bonnes réponses au-dessus de 0,8
        if proba.iloc[0] >= 0.8:
            st.success(f"Confiance élevée ({proba.iloc[0]:.0%})")
        elif proba.iloc[0] >= 0.6:
            st.info(f"Confiance moyenne ({proba.iloc[0]:.0%})")
        else:
            st.warning(f"Confiance faible ({proba.iloc[0]:.0%}) : à faire relire par une personne.")
        if exemple is not None and texte == exemple["texte"]:
            st.write(f"Étiquette réelle de cet exemple : **{exemple['specialite']}**")

        st.markdown("**Les 3 spécialités les plus probables**")
        for specialite, p in proba.head(3).items():
            st.progress(float(p), text=f"{specialite} : {p:.0%}")

        st.markdown("**Les mots qui ont le plus compté**")
        st.caption("Poids du mot dans le texte × coefficient du modèle. Les accents sont retirés par le modèle.")
        st.bar_chart(mots.rename("contribution").rename_axis("mot").reset_index(),
                     x="mot", y="contribution", horizontal=True, sort="-contribution")

with st.expander("À propos du modèle"):
    st.write("TF-IDF + régression logistique, entraîné sur 1 355 comptes rendus synthétiques (Synthea et LLM local). "
             "Sur le test : F1 macro de 0,914 et accuracy de 0,917. Ces scores ne mesurent pas une performance clinique.")
