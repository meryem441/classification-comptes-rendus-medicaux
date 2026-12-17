"""Exploration phase 5 : colonnes et bruit des tables patients, séjours, médicaments, actes."""
import pandas as pd

RAW = "data/raw/csv/"
p = pd.read_csv(RAW + "patients.csv")
e = pd.read_csv(RAW + "encounters.csv")
m = pd.read_csv(RAW + "medications.csv")
pr = pd.read_csv(RAW + "procedures.csv")

print("PATIENTS    :", p.columns.tolist())
print("MEDICATIONS :", m.columns.tolist())
print("PROCEDURES  :", pr.columns.tolist())

print("\nTypes de séjours (ENCOUNTERCLASS) :")
print(e["ENCOUNTERCLASS"].value_counts().to_string())

print("\nSexe (GENDER) :")
print(p["GENDER"].value_counts().to_string())

nettoyer = lambda s: s.str.replace(r"\s+", " ", regex=True).str.strip()

print("\nActes les plus fréquents (DESCRIPTION) :")
pr["DESCRIPTION"] = nettoyer(pr["DESCRIPTION"])
print(pr["DESCRIPTION"].value_counts().head(40).to_string())

print("\nMédicaments les plus fréquents (DESCRIPTION) :")
m["DESCRIPTION"] = nettoyer(m["DESCRIPTION"])
print(m["DESCRIPTION"].value_counts().head(25).to_string())