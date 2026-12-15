"""Phase 2 : génération des patients synthétiques avec Synthea (graine fixe)."""
import subprocess
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
JAR = RACINE / "tools" / "synthea-with-dependencies.jar"
SORTIE = RACINE / "data" / "raw"
NB_PATIENTS = 1000
GRAINE = 42

if (SORTIE / "csv" / "patients.csv").exists():
    print("Données déjà générées dans data/raw/csv : rien à faire.")
    print("Supprime data/raw pour tout régénérer.")
    raise SystemExit(0)

commande = [
    "java", "-jar", str(JAR),
    "-p", str(NB_PATIENTS),
    "-s", str(GRAINE),
    f"--exporter.baseDirectory={SORTIE}",
    "--exporter.csv.export=true",
    "--exporter.fhir.export=false",
]
print("Lancement de Synthea...")
subprocess.run(commande, check=True)
print("Génération terminée.")