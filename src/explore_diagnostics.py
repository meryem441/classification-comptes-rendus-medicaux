"""Exploration : diagnostics les plus fréquents dans conditions.csv."""
import pandas as pd

c = pd.read_csv("data/raw/csv/conditions.csv")
c["DESCRIPTION"] = c["DESCRIPTION"].str.replace(r"\s+", " ", regex=True).str.strip()
c["TAG"] = c["DESCRIPTION"].str.extract(r"\(([^()]*)\)\s*$")[0].fillna("sans tag")

print("Diagnostics :", len(c), "| séjours distincts :", c["ENCOUNTER"].nunique(),
      "| patients :", c["PATIENT"].nunique())
print()
print(c["TAG"].value_counts().head(10))
print()

d = c[c["TAG"] == "disorder"]
top = d.groupby("DESCRIPTION").agg(n_sejours=("ENCOUNTER", "nunique"))
top = top.sort_values("n_sejours", ascending=False)
print("Diagnostics (disorder) distincts :", len(top))
print(top.head(60).to_string())