"""Phase 7 : prétraitement des comptes rendus.

Entrée  : data/final/comptes_rendus.jsonl
Sorties : data/processed/documents.jsonl  — un compte rendu par ligne (texte normalisé, classe)
          data/processed/segments.jsonl   — un segment par ligne, pour les encodeurs (phase 9)

1. Normalisation légère : Unicode, apostrophes, espaces. Ni les accents ni les majuscules ne sont retirés.
2. Classes rares : une spécialité ayant moins de SEUIL_PATIENTS patients DANS LE TRAIN devient « Autres ».
   Le seuil a été fixé après la génération, avant tout entraînement, sans regarder le test.
3. Segments : chaque texte tient en un ou plusieurs segments de MAX_TOKENS tokens au plus, coupés entre
   deux phrases. La longueur est la plus grande des quatre encodeurs, pour qu'ils reçoivent tous
   exactement les mêmes segments et qu'aucun ne tronque le texte.

Usage : python src/06_preprocess.py
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anti_fuite import verifier  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
ENTREE = RACINE / "data" / "final" / "comptes_rendus.jsonl"
SORTIE = RACINE / "data" / "processed"

SEUIL_PATIENTS = 20
MAX_TOKENS = 480  # limite de 512, avec une marge pour les tokens spéciaux et le préfixe de e5
ENCODEURS = [
    "intfloat/multilingual-e5-base",
    "BAAI/bge-m3",
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "emilyalsentzer/Bio_ClinicalBERT",
]


def normaliser_texte(texte):
    texte = unicodedata.normalize("NFC", texte).replace("’", "'").replace("‘", "'")
    texte = re.sub(r"[^\S\n]+", " ", texte)      # espaces multiples, insécables, tabulations
    texte = re.sub(r" ?\n\s*", "\n", texte)      # lignes vides
    texte = re.sub(r" +([.,)])", r"\1", texte)   # espace avant un point ou une virgule
    return texte.strip()


def longueurs(morceaux, tokenizers):
    """Nombre de tokens de chaque morceau : le maximum sur les encodeurs."""
    comptes = [[len(ids) for ids in t(morceaux, add_special_tokens=False, verbose=False)["input_ids"]]
               for t in tokenizers]
    return [max(c) for c in zip(*comptes)]


def segmenter(texte, tokenizers):
    """Découpe en segments de taille voisine (pas de petit reste qui pèserait autant dans la moyenne)."""
    if longueurs([texte], tokenizers)[0] <= MAX_TOKENS:
        return [texte]
    phrases = [p for p in re.split(r"(?<=[.!?])\s+|\n", texte) if p]
    tailles = longueurs(phrases, tokenizers)
    total = sum(tailles)
    for n in range(2, len(phrases) + 1):
        groupes, cumul = [[] for _ in range(n)], 0
        for phrase, taille in zip(phrases, tailles):
            groupes[min(int((cumul + taille / 2) * n / total), n - 1)].append(phrase)
            cumul += taille
        segments = [" ".join(g) for g in groupes if g]
        if max(longueurs(segments, tokenizers)) <= MAX_TOKENS:
            return segments
    raise ValueError(f"Une phrase dépasse {MAX_TOKENS} tokens : {texte[:80]}")


def main():
    df = pd.read_json(ENTREE, lines=True)
    df["texte"] = df["texte"].map(normaliser_texte)

    fuites = sum(bool(verifier(t, s)["fuite"]) for t, s in zip(df["texte"], df["specialite"]))
    assert fuites == 0, f"{fuites} fuites après normalisation"
    assert (df.groupby("patient")["split"].nunique() == 1).all(), "patient dans deux sous-ensembles"

    patients = df[df["split"] == "train"].groupby("specialite")["patient"].nunique()
    rares = [s for s in sorted(df["specialite"].unique()) if patients.get(s, 0) < SEUIL_PATIENTS]
    df["classe"] = df["specialite"].where(~df["specialite"].isin(rares), "Autres")

    tokenizers = [AutoTokenizer.from_pretrained(e) for e in ENCODEURS]
    print("--- Longueur des textes, en tokens ---")
    for nom, tok in zip(ENCODEURS, tokenizers):
        n = pd.Series(longueurs(df["texte"].tolist(), [tok]))
        print(f"{nom.split('/')[-1][:32]:<33} médiane {n.median():>4.0f} | max {n.max():>4} | "
              f"plus de {MAX_TOKENS} : {(n > MAX_TOKENS).sum()}")

    segments = []
    for r in df.itertuples():
        for i, seg in enumerate(segmenter(r.texte, tokenizers)):
            segments.append({"encounter": r.encounter, "segment": i, "split": r.split, "texte": seg})

    SORTIE.mkdir(parents=True, exist_ok=True)
    docs = df[["encounter", "patient", "split", "specialite", "classe", "texte"]].to_dict("records")
    for nom, lignes in (("documents", docs), ("segments", segments)):
        with open(SORTIE / f"{nom}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes)

    par_doc = pd.Series([s["encounter"] for s in segments]).value_counts()
    print(f"\nClasses regroupées dans « Autres » (moins de {SEUIL_PATIENTS} patients) : {rares or 'aucune'}")
    print(f"Documents : {len(df)} | segments : {len(segments)} | "
          f"documents par nombre de segments : {par_doc.value_counts().sort_index().to_dict()}")
    print("\n" + pd.crosstab(df["classe"], df["split"], margins=True)[["train", "val", "test", "All"]].to_string())


if __name__ == "__main__":
    main()
