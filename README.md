# Classification de comptes rendus médicaux

Projet de Machine Learning (EMI, 2026) : attribuer automatiquement une
spécialité médicale à un compte rendu clinique rédigé en français, en texte libre.

## Contexte

- **Tâche** : classification de texte multi-classes (une spécialité par compte rendu).
- **Données** : patients synthétiques générés avec [Synthea](https://github.com/synthetichealth/synthea)
  (graine fixe `-s 42`), puis comptes rendus en français rédigés par un LLM local
  pour chaque séjour. La spécialité est connue par construction.
- **Limite importante** : les étiquettes viennent d'un dictionnaire et les textes d'un LLM.
  Les scores mesurent la capacité à retrouver une spécialité dans du texte synthétique,
  ils ne représentent pas une performance clinique réelle.

## Démarche

1. Génération des patients (Synthea) et étiquetage diagnostic → spécialité
2. Découpage train / validation / test **par patient**, avant tout prétraitement
3. Comptes rendus sans le diagnostic (filtre anti-fuite)
4. Baseline TF-IDF + régression logistique
5. Embeddings gelés (encodeurs multilingues et biomédicaux), moyenne par document
6. Classifieurs : régression logistique, SVM, LightGBM, kNN
7. Analyse : UMAP/PCA, matrice de confusion, interprétabilité
8. Évaluation finale unique sur le test, extension, déploiement

## Installation (Windows, PowerShell)

```powershell
git clone https://github.com/meryem441/classification-comptes-rendus-medicaux.git
cd classification-comptes-rendus-medicaux
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Structure du dépôt

```
src/          scripts numérotés du pipeline
notebooks/    exploration et figures
data/         données (non versionnées, sauf data/final/)
embeddings/   vecteurs sauvegardés (.npy, non versionnés)
models/       modèles entraînés (non versionnés)
reports/      figures, tableaux, rapport
app/          application de démonstration
tools/        outils externes (jar Synthea, non versionné)
```

## Ordre d'exécution

À compléter au fil du projet.

## Résultats

À compléter.

## Équipe

Projet réalisé en équipe de 3 (EMI, filière GMIS).