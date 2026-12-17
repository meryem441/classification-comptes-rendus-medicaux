"""Phase 4 : découpage train / validation / test par patient (70 / 15 / 15)."""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

RACINE = Path(__file__).resolve().parents[1]
INTERIM = RACINE / "data" / "interim"
FINAL = RACINE / "data" / "final"
GRAINE = 42

uniques = pd.read_csv(INTERIM / "sejours_etiquetes.csv")
multi = pd.read_csv(INTERIM / "sejours_multi_specialites.csv")

# Tous les patients qui ont au moins un séjour étiqueté (une ou plusieurs spécialités).
patients = sorted(set(uniques["PATIENT"]) | set(multi["PATIENT"]))
df = pd.DataFrame({"PATIENT": patients})
print("Patients à répartir :", len(df))

# 70 % train, 30 % reste ; puis le reste est coupé en deux (15 % / 15 %).
gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=GRAINE)
idx_train, idx_reste = next(gss1.split(df, groups=df["PATIENT"]))
reste = df.iloc[idx_reste]

gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=GRAINE)
idx_val, idx_test = next(gss2.split(reste, groups=reste["PATIENT"]))

df["SPLIT"] = None
df.loc[df.index[idx_train], "SPLIT"] = "train"
df.loc[reste.index[idx_val], "SPLIT"] = "val"
df.loc[reste.index[idx_test], "SPLIT"] = "test"

# --- Contrôles ---
assert df["SPLIT"].notna().all(), "Un patient n'a pas de sous-ensemble"
ens = {s: set(df.loc[df["SPLIT"] == s, "PATIENT"]) for s in ["train", "val", "test"]}
assert not (ens["train"] & ens["val"]), "Patients communs train/val"
assert not (ens["train"] & ens["test"]), "Patients communs train/test"
assert not (ens["val"] & ens["test"]), "Patients communs val/test"
print("Contrôle OK : aucun patient dans deux sous-ensembles.")

df.to_csv(FINAL / "splits.csv", index=False)

# --- Rapport ---
print("\nPatients par sous-ensemble :")
print(df["SPLIT"].value_counts().reindex(["train", "val", "test"]).to_string())

u = uniques.merge(df, on="PATIENT")
print("\nSéjours étiquetés par sous-ensemble :")
print(u["SPLIT"].value_counts().reindex(["train", "val", "test"]).to_string())

print("\nSéjours par spécialité et par sous-ensemble :")
tab = pd.crosstab(u["SPECIALITE"], u["SPLIT"])[["train", "val", "test"]]
print(tab.sort_values("train", ascending=False).to_string())

print("\nPatients distincts par spécialité et par sous-ensemble :")
tabp = u.groupby(["SPECIALITE", "SPLIT"])["PATIENT"].nunique().unstack(fill_value=0)
print(tabp[["train", "val", "test"]].sort_values("train", ascending=False).to_string())

m = multi.merge(df, on="PATIENT")
print("\nSéjours multi-spécialités par sous-ensemble :")
print(m["SPLIT"].value_counts().reindex(["train", "val", "test"]).to_string())