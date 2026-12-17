"""Phase 3 : étiquetage diagnostic -> spécialité (dictionnaire explicite)."""
import pandas as pd
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
RAW = RACINE / "data" / "raw" / "csv"
INTERIM = RACINE / "data" / "interim"
FINAL = RACINE / "data" / "final"
INTERIM.mkdir(parents=True, exist_ok=True)
FINAL.mkdir(parents=True, exist_ok=True)

# Dictionnaire : spécialité -> diagnostics Synthea (sans l'étiquette "(disorder)").
# Tout ce qui n'est pas listé ici est ignoré (constats sociaux, antécédents,
# symptômes vagues, diagnostics trop ambigus : overdose, sepsis, brûlures...).
MAPPING = {
    "Dentisterie": [
        "Gingivitis", "Gingival disease", "Primary dental caries",
        "Infection of tooth", "Loss of teeth", "Impacted molars",
        "Alveolitis of jaw", "Resorption of alveolar process due to dental trauma",
    ],
    "ORL": [
        "Viral sinusitis", "Acute viral pharyngitis", "Chronic sinusitis",
        "Otitis media", "Streptococcal sore throat", "Acute bacterial sinusitis",
        "Sinusitis",
        # Discutable : rhinites allergiques classées en ORL (et pas en allergologie).
        "Perennial allergic rhinitis",
        "Perennial allergic rhinitis with seasonal variation",
        "Seasonal allergic rhinitis",
    ],
    "Pneumologie": [
        "Acute bronchitis", "Asthma", "Childhood asthma",
        "Obstructive sleep apnea syndrome", "Sleep apnea",
        "Pneumonia", "Chronic obstructive bronchitis", "Pulmonary emphysema",
        # Discutable : la COVID pourrait relever des maladies infectieuses.
        "Disease caused by severe acute respiratory syndrome coronavirus 2",
    ],
    "Cardiologie": [
        "Essential hypertension", "Ischemic heart disease",
        "Chronic congestive heart failure", "Myocardial infarction",
        "Acute non-ST segment elevation myocardial infarction",
        "Acute ST segment elevation myocardial infarction",
        "Atrial fibrillation", "Aortic valve stenosis", "Mitral valve regurgitation",
    ],
    "Endocrinologie": [
        "Diabetes mellitus type 2", "Metabolic syndrome X", "Hyperglycemia",
        # Discutable : dyslipidémies classées en endocrinologie (métabolisme).
        "Hyperlipidemia", "Hypertriglyceridemia",
    ],
    "Néphrologie": [
        "Chronic kidney disease stage 1", "Chronic kidney disease stage 2",
        "Chronic kidney disease stage 3", "Chronic kidney disease stage 4",
        "End-stage renal disease",
        # Complications rénales du diabète : néphrologie.
        "Disorder of kidney due to diabetes mellitus",
        "Microalbuminuria due to type 2 diabetes mellitus",
        "Proteinuria due to type 2 diabetes mellitus",
    ],
    "Urologie": [
        "Acute infective cystitis", "Recurrent urinary tract infection",
    ],
    "Traumatologie-Orthopédie": [
        "Fracture of bone", "Fracture of forearm", "Fracture of clavicle",
        "Fracture of ankle", "Fracture subluxation of wrist", "Fracture of rib",
        "Closed fracture of hip", "Osteoporotic fracture of bone",
        "Sprain of ankle", "Sprain of wrist", "Injury of knee",
        "Injury of tendon of the rotator cuff of shoulder",
        "Injury of medial collateral ligament of knee",
        "Injury of anterior cruciate ligament", "Rupture of patellar tendon",
        "Laceration - injury", "Facial laceration", "Laceration of foot",
        "Laceration of forearm", "Laceration of thigh", "Laceration of hand",
        "Injury of neck", "Whiplash injury to neck",
        "Adolescent idiopathic scoliosis",
    ],
    "Rhumatologie": [
        "Osteoarthritis of knee", "Osteoarthritis of hip", "Osteoporosis",
        "Localized primary osteoarthritis of the hand", "Fibromyalgia",
    ],
    "Neurologie": [
        "Seizure disorder", "Epilepsy", "Chronic intractable migraine without aura",
        "Transformed migraine", "Cerebrovascular accident",
        "Alzheimer's disease", "Familial Alzheimer's disease of early onset",
        # Discutable : complication neurologique du diabète classée en neurologie.
        "Neuropathy due to type 2 diabetes mellitus",
        # Discutable : commotions et lésions cérébrales classées en neurologie.
        "Concussion injury of brain", "Concussion with no loss of consciousness",
        "Concussion with loss of consciousness",
        "Traumatic or nontraumatic brain injury",
    ],
    "Psychiatrie": [
        "Dependent drug abuse", "Child attention deficit disorder",
    ],
    "Hématologie": [
        "Anemia",
    ],
    "Gynécologie-Obstétrique": [
        "Miscarriage in first trimester", "Miscarriage in second trimester",
        "Complete miscarriage", "Blighted ovum", "Tubal pregnancy",
        "Fetus with chromosomal abnormality",
        "Eclampsia in pregnancy", "Pre-eclampsia",
    ],
    "Gastro-entérologie": [
        "Polyp of colon", "Recurrent rectal polyp", "Appendicitis",
    ],
    "Oncologie": [
        # Discutable : cancer de la prostate classé en oncologie (et pas en urologie).
        "Malignant neoplasm of breast", "Neoplasm of prostate",
        "Carcinoma in situ of prostate", "Metastatic malignant neoplasm to prostate",
        "Overlapping malignant neoplasm of colon",
    ],
}

# Dictionnaire inversé : diagnostic (minuscules) -> spécialité.
DIAG_VERS_SPEC = {}
for spec, diagnostics in MAPPING.items():
    for d in diagnostics:
        cle = d.lower()
        assert cle not in DIAG_VERS_SPEC, f"Diagnostic en double : {d}"
        DIAG_VERS_SPEC[cle] = spec

# --- Lecture et nettoyage ---
c = pd.read_csv(RAW / "conditions.csv")
c["DESCRIPTION"] = c["DESCRIPTION"].str.replace(r"\s+", " ", regex=True).str.strip()
c["TAG"] = c["DESCRIPTION"].str.extract(r"\(([^()]*)\)\s*$")[0].fillna("sans tag")
c["DIAG"] = c["DESCRIPTION"].str.replace(r"\s*\([^()]*\)\s*$", "", regex=True)

# On n'étiquette que les vrais diagnostics (disorder).
c["SPECIALITE"] = None
est_disorder = c["TAG"] == "disorder"
c.loc[est_disorder, "SPECIALITE"] = c.loc[est_disorder, "DIAG"].str.lower().map(DIAG_VERS_SPEC)

classees = c[c["SPECIALITE"].notna()].copy()
print("Diagnostics classés :", len(classees), "sur", int(est_disorder.sum()), "(disorder)")

# --- Un séjour = une ligne ---
sej = classees.groupby("ENCOUNTER").agg(
    PATIENT=("PATIENT", "first"),
    SPECIALITES=("SPECIALITE", lambda s: "|".join(sorted(set(s)))),
    DIAGNOSTICS=("DIAG", lambda s: " ; ".join(sorted(set(s)))),
)
sej["N_SPEC"] = sej["SPECIALITES"].str.count(r"\|") + 1

uniques = sej[sej["N_SPEC"] == 1].rename(columns={"SPECIALITES": "SPECIALITE"})
uniques = uniques.drop(columns="N_SPEC").reset_index()
multi = sej[sej["N_SPEC"] > 1].reset_index()

uniques.to_csv(INTERIM / "sejours_etiquetes.csv", index=False)
multi.to_csv(INTERIM / "sejours_multi_specialites.csv", index=False)
classees.to_csv(INTERIM / "conditions_classees.csv", index=False)
pd.DataFrame(
    [(spec, d) for spec, ds in MAPPING.items() for d in ds],
    columns=["specialite", "diagnostic"],
).to_csv(FINAL / "mapping_specialites.csv", index=False)

# --- Rapport ---
print("\nSéjours à une seule spécialité :", len(uniques))
print("Séjours multi-spécialités (extension multi-label) :", len(multi))
print("\nRépartition par spécialité :")
rep = uniques.groupby("SPECIALITE").agg(
    sejours=("ENCOUNTER", "count"), patients=("PATIENT", "nunique"))
print(rep.sort_values("sejours", ascending=False).to_string())

print("\nDiagnostics (disorder) NON classés, les plus fréquents :")
non = c[est_disorder & c["SPECIALITE"].isna()]
print(non.groupby("DIAG")["ENCOUNTER"].nunique()
      .sort_values(ascending=False).head(25).to_string())