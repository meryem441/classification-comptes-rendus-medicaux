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

## Application de démonstration

```powershell
streamlit run app/app.py
```

L'application utilise `models/baseline_tfidf.joblib`, versionné dans le dépôt : elle fonctionne sans
refaire les calculs. Ses dépendances de déploiement sont dans `app/requirements.txt`.

## Ordre d'exécution

| Étape | Fichier | Où |
|---|---|---|
| Génération des patients | `src/00_generation_synthea.py` (Java et jar Synthea dans `tools/`) | PC |
| Étiquetage diagnostic → spécialité | `src/01_etiquetage.py` | PC |
| Découpage par patient | `src/02_splits.py` | PC |
| Fiches données au LLM | `src/03_fiches.py` | PC |
| Génération des textes (mistral-nemo, Ollama) | `notebooks/colab_generation.ipynb` → `src/04_generation.py` | Colab, GPU |
| Fusion et nettoyage | `src/05_fusion.py` | PC |
| Normalisation et segments | `src/06_preprocess.py` | PC |
| Exploration des données | `notebooks/03_preprocessing.ipynb` | PC |
| Baseline | `notebooks/04_baseline_tfidf.ipynb` | PC |
| Embeddings gelés | `notebooks/05_embeddings.ipynb` | Colab, GPU |
| Comparaison des modèles | `notebooks/06_classification.ipynb` | PC |
| Interprétabilité et erreurs | `notebooks/08_interpretability.ipynb` | PC |
| Évaluation finale sur le test | `notebooks/07_evaluation.ipynb` | PC |
| Extension multi-label | `notebooks/colab_generation_multi.ipynb`, puis `notebooks/09_multilabel.ipynb` | Colab, puis PC |

Les comptes rendus finaux sont versionnés dans `data/final/` : on peut reprendre à `src/06_preprocess.py`
sans régénérer les textes. Les notebooks 03, 08, 07 et 09 lisent en plus des fichiers intermédiaires
(`data/raw/`, `data/interim/`) produits par les étapes précédentes. Les graines sont fixées à 42.

`notebooks/01_data_collection.ipynb` (PubMed) et `02_data_exploration.ipynb` sont des essais du début du
projet, non utilisés dans les résultats.

## Résultats

Test : 327 comptes rendus de 140 patients jamais vus, évalués une seule fois.

| Modèle | Accuracy | F1 macro | Intervalle à 95 % | Top-3 |
|---|---|---|---|---|
| **TF-IDF + régression logistique (final)** | **0,917** | **0,914** | 0,867 à 0,943 | 0,979 |
| bge-m3 + régression logistique | 0,914 | 0,907 | 0,873 à 0,935 | 0,972 |

- Les deux modèles sont à égalité sur le test : les embeddings gelés n'apportent pas de gain sur ces données.
- Les encodeurs multilingues (bge-m3, e5) devancent les encodeurs biomédicaux anglais en validation croisée.
- Extension multi-label (exploratoire, 33 textes de test) : F1 par texte de 0,760.

**Limites.** Les textes viennent d'un seul LLM, dont les tournures donnent des indices : avec 100 mots
grammaticaux seulement, le F1 macro atteint 0,49 (environ 0,06 au hasard). Environ 1 % des étiquettes sont
contestables (séjours dentaires portant un autre diagnostic). Ces scores ne mesurent pas une performance clinique.

## Équipe

Projet réalisé en équipe de 3 (EMI, filière GMIS).