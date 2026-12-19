"""Phase 6 (fin) : fusion et nettoyage des fichiers de génération des sessions Colab.

Entrée  : data/raw/generation/  — les fichiers téléchargés depuis le dossier Drive
          (comptes_rendus.jsonl, comptes_rendus_t1.jsonl, comptes_rendus_t2.jsonl et leurs _rejets).
Sorties : data/final/comptes_rendus.jsonl         — textes gardés (sans fuite), un par séjour
          data/final/comptes_rendus_rejets.jsonl  — séjours rejetés pour fuite (non utilisés)
          data/interim/comptes_rendus_ecartes.jsonl — textes écartés au nettoyage, avec le motif

Un séjour peut apparaître deux fois si deux sessions l'ont traité : on garde de préférence
une version acceptée, sinon la première rencontrée. On vérifie aussi que la sélection
(même plafond que la génération) est entièrement couverte.

Nettoyage (les fichiers d'entrée ne sont jamais modifiés) :
  1. textes dégénérés écartés : « Known » en boucle, réponse coupée, trop courte,
     caractères étrangers, dernière phrase inachevée ;
  2. « Known » isolé remplacé par « connu(e)(s) », accordé avec le nom qui précède ;
  3. copies supprimées. Des fiches identiques et une graine fixe redonnent le même texte pour des
     patients différents : on garde la copie du test, sinon de la validation, sinon du train.

Usage : python src/05_fusion.py [--plafond 200]
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
SOURCE = RACINE / "data" / "raw" / "generation"
FINAL = RACINE / "data" / "final"

INTERIM = RACINE / "data" / "interim"
MAX_KNOWN = 4  # au-delà, le modèle est parti en boucle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anti_fuite import verifier  # noqa: E402

# Réutilise exactement les fonctions du script de génération (sélection, lecture tolérante).
_spec = importlib.util.spec_from_file_location("generation", Path(__file__).with_name("04_generation.py"))
generation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generation)


_FEMININ = r"allergie|maladie|lésion|pathologie|affection|complication|plainte"
_MASCULIN = r"antécédent|signe|symptôme|facteur|trouble|problème"
_K = r"known(?:es|s)?"
# Nom, jusqu'à 3 mots, puis « Known » (répété ou non), sauf s'il est suivi d'une expression anglaise.
_KNOWN = re.compile(
    rf"\b(?P<nom>(?P<f>{_FEMININ})|{_MASCULIN})(?P<s>s?)(?P<milieu>(?: (?!known)[\w'’-]+){{0,3}}?)"
    rf"\s*{_K}(?:\s+{_K})*(?:\s+connue?s?)?\b"
    r"(?!\s+(?:to|for|allerg|drug|disease|medical|risk|family|history|of))", re.IGNORECASE)
_KNOWN_AVANT = re.compile(rf"\bde {_K} allergies\b(?: connues)?", re.IGNORECASE)
_ETRANGER = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def corriger_known(texte):
    texte = _KNOWN_AVANT.sub("d'allergies connues", texte)
    return _KNOWN.sub(lambda m: m["nom"] + m["s"] + m["milieu"] + " connu" + ("e" if m["f"] else "") + m["s"].lower(),
                      texte)


def motif_ecart(r):
    """Raison d'écarter un texte dégénéré, ou None."""
    if len(re.findall("known", r["texte"], re.IGNORECASE)) > MAX_KNOWN:
        return "boucle"
    if r["historique"][-1] in ("coupe", "court"):
        return r["historique"][-1]
    if _ETRANGER.search(r["texte"]):
        return "caracteres_etrangers"
    # Texte arrêté au milieu d'une phrase, sans qu'Ollama l'ait signalé comme coupé.
    if not re.search(r"[.!?»)]$", r["texte"].strip()):
        return "inacheve"
    return None


def nettoyer(lignes):
    """Renvoie (textes propres, textes écartés avec leur motif, nombre de textes corrigés)."""
    propres, ecartes, corriges = [], [], 0
    for r in lignes:
        motif = motif_ecart(r)
        if motif:
            ecartes.append({**r, "ecart": motif})
            continue
        texte = corriger_known(r["texte"])
        corriges += texte != r["texte"]
        propres.append({**r, "texte": texte})
    vus, uniques = set(), set()
    for r in sorted(propres, key=lambda r: ("test", "val", "train").index(r["split"])):
        cle = " ".join(r["texte"].lower().split())
        if cle in vus:
            ecartes.append({**r, "ecart": "copie"})
        else:
            vus.add(cle)
            uniques.add(r["encounter"])
    return [r for r in propres if r["encounter"] in uniques], ecartes, corriges


def ecrire(chemin, lignes):
    with open(chemin, "w", encoding="utf-8") as fh:
        for r in lignes:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plafond", type=int, default=200, help="le même que pour la génération")
    args = p.parse_args()

    fichiers = sorted(SOURCE.glob("comptes_rendus*.jsonl"))
    if not fichiers:
        raise SystemExit(f"Aucun fichier comptes_rendus*.jsonl dans {SOURCE}")

    gardes, rejetes = {}, {}
    for chemin in fichiers:
        lignes = generation.lire_jsonl(chemin)
        print(f"{chemin.name:<38} {len(lignes):>5} lignes")
        cible = rejetes if chemin.stem.endswith("_rejets") else gardes
        for r in lignes:
            cible.setdefault(r["encounter"], r)
    # Accepté par une session, rejeté par une autre : la version acceptée l'emporte.
    rejetes = {e: r for e, r in rejetes.items() if e not in gardes}

    sel = generation.selectionner(pd.read_json(generation.RACINE / "data" / "interim" / "fiches_B.jsonl",
                                               lines=True), args.plafond)
    attendus = set(sel["encounter"])
    traites = set(gardes) | set(rejetes)
    manquants = attendus - traites
    hors_selection = traites - attendus

    # Ordre stable : celui de la sélection.
    ordre = {e: i for i, e in enumerate(sel["encounter"])}
    tri = lambda d: sorted(d.values(), key=lambda r: ordre.get(r["encounter"], len(ordre)))
    FINAL.mkdir(parents=True, exist_ok=True)
    propres, ecartes, corriges = nettoyer(tri(gardes))
    fuites = [r["encounter"] for r in propres if verifier(r["texte"], r["specialite"])["fuite"]]
    assert not fuites, f"Fuite après nettoyage : {fuites[:5]}"
    ecrire(FINAL / "comptes_rendus.jsonl", propres)
    ecrire(INTERIM / "comptes_rendus_ecartes.jsonl", ecartes)
    ecrire(FINAL / "comptes_rendus_rejets.jsonl", tri(rejetes))

    g = pd.DataFrame(tri(gardes))
    print("\n--- Bilan de la fusion ---")
    print(f"Sélection attendue      : {len(attendus)}")
    print(f"Textes gardés           : {len(gardes)}")
    print(f"Rejetés (fuite)         : {len(rejetes)}  ({len(rejetes) / max(len(traites), 1) * 100:.1f} %)")
    print(f"Manquants               : {len(manquants)}")
    print(f"Hors sélection          : {len(hors_selection)}")
    print(f"Gardés avec pollution   : {(g['pollution'].str.len() > 0).sum()}")
    print(f"Acceptés du 1er coup    : {(g['essais'] == 1).mean() * 100:.1f} %")
    print("\n--- Nettoyage ---")
    print(f"Textes corrigés (Known) : {corriges}")
    e = pd.DataFrame(ecartes, columns=["ecart", "split"])
    print(f"Textes écartés          : {len(e)}")
    print(pd.crosstab(e["ecart"], e["split"]).to_string())
    reste = sum("known" in r["texte"].lower() for r in propres)
    print(f"« Known » non corrigé   : {reste} textes")

    f = pd.DataFrame(propres)
    print(f"\nJeu final : {len(f)} textes")
    print(pd.crosstab(f["specialite"], f["split"], margins=True).to_string())
    if manquants:
        print("\nATTENTION : séjours manquants (à relancer) :", sorted(manquants)[:10], "...")


if __name__ == "__main__":
    main()
