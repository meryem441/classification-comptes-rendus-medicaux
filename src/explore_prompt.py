"""Exploration phase 6 : test du prompt sur 3 fiches réelles (qualité + vitesse)."""
import json
import time
from pathlib import Path

import ollama
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
FICHES = RACINE / "data" / "interim" / "fiches_B.jsonl"
MODELE = "qwen2.5:3b"
GRAINE = 42

SYSTEME = (
    "Tu es un médecin français. Tu rédiges des comptes rendus cliniques réalistes, "
    "en français correct, dans un style médical sobre."
)

CONSIGNE = """Rédige le compte rendu de ce séjour à partir de la fiche ci-dessous.

Fiche du séjour :
- Patient : {sexe}, {age} ans
- Type de séjour : {type_sejour}
- Médicaments prescrits : {medicaments}
- Actes réalisés : {actes}
- Diagnostic (CONFIDENTIEL) : {diagnostics}

Règles obligatoires :
1. N'écris JAMAIS le diagnostic, ni en français ni en anglais, ni un synonyme, ni une abréviation.
2. N'écris JAMAIS le nom d'une spécialité médicale ni d'un spécialiste.
3. Décris plutôt des symptômes, des antécédents et des signes d'examen cohérents avec ce diagnostic.
4. Traduis en français les médicaments et les actes.
5. Structure : Motif de consultation, Antécédents, Examen clinique, Traitement, Conduite à tenir.
6. Entre 150 et 250 mots. Pas de titre, pas de phrase d'introduction, pas de signature."""


def liste(x):
    return ", ".join(x) if x else "aucun"


fiches = pd.read_json(FICHES, lines=True)
train = fiches[fiches["split"] == "train"]
# Trois cas variés : un séjour cardiologique, un dentaire, une fiche sans médicament ni acte.
choix = [
    train[train["specialite"] == "Cardiologie"].sample(1, random_state=GRAINE),
    train[train["specialite"] == "Dentisterie"].sample(1, random_state=GRAINE),
    train[(train["medicaments"].str.len() == 0) & (train["actes"].str.len() == 0)]
        .sample(1, random_state=GRAINE),
]

for f in pd.concat(choix).itertuples(index=False):
    prompt = CONSIGNE.format(
        sexe=f.sexe, age=f.age, type_sejour=f.type_sejour,
        medicaments=liste(f.medicaments), actes=liste(f.actes),
        diagnostics=liste(f.diagnostics_internes),
    )
    t0 = time.time()
    rep = ollama.chat(
        model=MODELE,
        messages=[{"role": "system", "content": SYSTEME},
                  {"role": "user", "content": prompt}],
        options={"temperature": 0.7, "seed": GRAINE, "num_predict": 500},
    )
    duree = time.time() - t0
    texte = rep["message"]["content"].strip()

    print("=" * 80)
    print(f"Spécialité : {f.specialite} | diagnostic caché : {liste(f.diagnostics_internes)}")
    print(f"Durée : {duree:.0f} s | tokens générés : {rep['eval_count']} | mots : {len(texte.split())}")
    print("-" * 80)
    print(texte)
