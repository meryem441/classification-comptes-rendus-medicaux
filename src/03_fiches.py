"""Phase 5 : fiches d'entrée pour le LLM (version B, sans REASONDESCRIPTION).

Sorties : data/interim/fiches_B.jsonl      — séjours à une seule spécialité (phases 6 à 12)
          data/interim/fiches_multi.jsonl  — séjours à plusieurs spécialités (extension, phase 13)
"""
import json
import re
import pandas as pd
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
RAW = RACINE / "data" / "raw" / "csv"
INTERIM = RACINE / "data" / "interim"
FINAL = RACINE / "data" / "final"

# REASONDESCRIPTION contient le diagnostic : elle n'est JAMAIS lue (usecols explicite).
enc = pd.read_csv(RAW / "encounters.csv", usecols=["Id", "START", "ENCOUNTERCLASS"])
med = pd.read_csv(RAW / "medications.csv", usecols=["ENCOUNTER", "DESCRIPTION"])
pro = pd.read_csv(RAW / "procedures.csv", usecols=["ENCOUNTER", "DESCRIPTION"])
pat = pd.read_csv(RAW / "patients.csv", usecols=["Id", "BIRTHDATE", "GENDER"])
uniques = pd.read_csv(INTERIM / "sejours_etiquetes.csv")
multi = pd.read_csv(INTERIM / "sejours_multi_specialites.csv").rename(columns={"SPECIALITES": "SPECIALITE"})
splits = pd.read_csv(FINAL / "splits.csv")

TYPE_SEJOUR = {
    "ambulatory": "consultation ambulatoire",
    "wellness": "consultation de suivi / bilan de santé",
    "outpatient": "consultation externe",
    "urgentcare": "soins urgents",
    "emergency": "passage aux urgences",
    "inpatient": "hospitalisation",
    "virtual": "téléconsultation",
    "home": "visite à domicile",
    "hospice": "soins palliatifs",
    "snf": "établissement de soins infirmiers",
}

# Bruit administratif : dépistages, évaluations, réconciliation, orientations.
BRUIT = re.compile(
    r"^(assessment of|assessment using|depression screening|screening for|"
    r"medication reconciliation|patient referral|nursing care/supplementary|"
    r"professional / ancillary services)",
    re.IGNORECASE,
)


def nettoyer(s):
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


# --- Actes : nettoyage, filtre du bruit, retrait de l'étiquette finale "(procedure)" ---
pro = pro.dropna(subset=["DESCRIPTION"]).copy()
pro["DESCRIPTION"] = nettoyer(pro["DESCRIPTION"])
n_avant = len(pro)
pro = pro[~pro["DESCRIPTION"].str.match(BRUIT)].copy()
print(f"Actes : {n_avant} lignes, {n_avant - len(pro)} filtrées comme bruit administratif.")
pro["DESCRIPTION"] = pro["DESCRIPTION"].str.replace(r"\s*\([^()]*\)\s*$", "", regex=True)

med = med.dropna(subset=["DESCRIPTION"]).copy()
med["DESCRIPTION"] = nettoyer(med["DESCRIPTION"])

# Une liste dédoublonnée (ordre conservé) par séjour.
unique_liste = lambda s: list(dict.fromkeys(s))
meds = med.groupby("ENCOUNTER")["DESCRIPTION"].apply(unique_liste)
actes = pro.groupby("ENCOUNTER")["DESCRIPTION"].apply(unique_liste)

# --- Assemblage ---
enc = enc.rename(columns={"Id": "ENCOUNTER"})
pat = pat.rename(columns={"Id": "PATIENT"})
as_list = lambda x: x if isinstance(x, list) else []


def construire_fiches(sejours, sortie):
    """Assemble et écrit une fiche par séjour. Renvoie le tableau et la liste des fiches."""
    f = (sejours.merge(enc, on="ENCOUNTER", how="left")
                .merge(pat, on="PATIENT", how="left")
                .merge(splits, on="PATIENT", how="left"))
    assert len(f) == len(sejours), "Doublons créés par une jointure"
    assert f[["START", "BIRTHDATE", "SPLIT"]].notna().all().all()

    debut = pd.to_datetime(f["START"], utc=True).dt.tz_localize(None)
    naissance = pd.to_datetime(f["BIRTHDATE"])
    f["AGE"] = ((debut - naissance).dt.days // 365.25).clip(lower=0).astype(int)
    f["MEDS"] = f["ENCOUNTER"].map(meds).apply(as_list)
    f["ACTES"] = f["ENCOUNTER"].map(actes).apply(as_list)

    fiches = []
    for r in f.itertuples(index=False):
        fiches.append({
            "encounter": r.ENCOUNTER,
            "patient": r.PATIENT,
            "split": r.SPLIT,
            "specialite": r.SPECIALITE,  # suivi uniquement : jamais donnée au LLM
            "age": int(r.AGE),
            "sexe": "femme" if r.GENDER == "F" else "homme",
            "type_sejour": TYPE_SEJOUR.get(r.ENCOUNTERCLASS, r.ENCOUNTERCLASS),
            "medicaments": r.MEDS,
            "actes": r.ACTES,
            "diagnostics_internes": r.DIAGNOSTICS.split(" ; "),
        })
    with open(sortie, "w", encoding="utf-8") as fh:
        for fiche in fiches:
            fh.write(json.dumps(fiche, ensure_ascii=False) + "\n")
    return f, fiches


f, fiches = construire_fiches(uniques, INTERIM / "fiches_B.jsonl")
_, fiches_multi = construire_fiches(multi, INTERIM / "fiches_multi.jsonl")

# --- Rapport ---
print("\nFiches écrites :", len(fiches), "| multi-spécialités :", len(fiches_multi))
print("\nPar sous-ensemble :")
print(f["SPLIT"].value_counts().reindex(["train", "val", "test"]).to_string())
print("\nPar type de séjour :")
print(f["ENCOUNTERCLASS"].value_counts().to_string())
print("\nÂge au séjour :")
print(f["AGE"].describe().round(1).to_string())
sans_med = (f["MEDS"].str.len() == 0).mean() * 100
sans_acte = (f["ACTES"].str.len() == 0).mean() * 100
sans_rien = ((f["MEDS"].str.len() == 0) & (f["ACTES"].str.len() == 0)).mean() * 100
print(f"\nSans médicament : {sans_med:.1f} % | sans acte : {sans_acte:.1f} % | "
      f"sans médicament ni acte : {sans_rien:.1f} %")

print("\n3 fiches au hasard (graine 42) :")
for fiche in pd.Series(fiches).sample(3, random_state=42):
    print(json.dumps(fiche, ensure_ascii=False, indent=2))