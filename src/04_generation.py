"""Phase 6 : génération des comptes rendus (version B) avec un LLM local via Ollama.

Même script sur PC et sur Google Colab. Exemples :
    python src/04_generation.py --modele qwen2.5:3b --limite 3 --sortie data/interim/test_generation.jsonl
    python src/04_generation.py --modele mistral-nemo --fiches /content/drive/MyDrive/cr/fiches_B.jsonl \
        --sortie /content/drive/MyDrive/cr/comptes_rendus.jsonl

Reprise automatique : les séjours déjà présents dans la sortie (ou dans les rejets) sont sautés.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anti_fuite import verifier  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
GRAINE = 42
MAX_ESSAIS = 3
MOTS_MIN = 80

SYSTEME = (
    "Tu es un médecin français. Tu rédiges des comptes rendus cliniques réalistes, "
    "en français correct, dans un style médical sobre et précis."
)

CONSIGNE = """Rédige le compte rendu de ce séjour à partir de la fiche ci-dessous.

Fiche du séjour :
- Patient : {sexe}, {age} ans
- Type de séjour : {type_sejour}
- Médicaments prescrits : {medicaments}
- Actes réalisés : {actes}
- Diagnostic (CONFIDENTIEL, à ne jamais écrire) : {diagnostics}

Règles obligatoires :
1. N'écris JAMAIS le diagnostic, ni en français ni en anglais, ni un synonyme, ni une paraphrase, ni une abréviation.
2. N'écris JAMAIS le nom d'une spécialité médicale ni d'un spécialiste.
3. N'invente AUCUNE autre maladie : les antécédents se limitent au mode de vie, aux allergies et aux antécédents familiaux, sans nom de maladie.
4. Le motif de consultation décrit ce que ressent ou présente le patient (symptômes, plaintes), jamais une maladie.
5. L'examen clinique décrit des signes observés cohérents avec le diagnostic, sans conclusion diagnostique.
   Pour un examen complémentaire (radiographie, analyse...), indique qu'il a été réalisé, sans en donner le résultat.
6. Écris uniquement en français, sans aucun mot anglais. Traduis les médicaments et les actes (ex. « Amoxicillin 250 MG Oral Tablet » → « amoxicilline 250 mg en comprimé »), et mentionne-les tous s'il y en a.
7. Structure, avec ces cinq intitulés : Motif de consultation, Antécédents, Examen clinique, Traitement, Conduite à tenir.
8. Entre 120 et 200 mots. Pas de titre, pas de phrase d'introduction, pas de signature, pas de mise en forme Markdown."""


def liste(x):
    return ", ".join(x) if x else "aucun"


def selectionner(fiches, plafond):
    """Plafond par spécialité, tirage à graine fixe, puis ordre mélangé.

    Le mélange alterne les spécialités : une génération interrompue reste équilibrée.
    """
    melange = fiches.sample(frac=1, random_state=GRAINE)
    sel = melange.groupby("specialite").head(plafond)
    return sel.sample(frac=1, random_state=GRAINE).reset_index(drop=True)


def lire_jsonl(chemin):
    """Lit un fichier JSONL en ignorant une ligne incomplète (session coupée en pleine écriture)."""
    lignes = []
    if chemin.exists():
        with open(chemin, encoding="utf-8") as fh:
            for n, ligne in enumerate(fh, start=1):
                if ligne.strip():
                    try:
                        lignes.append(json.loads(ligne))
                    except json.JSONDecodeError:
                        print(f"Ligne {n} illisible dans {chemin.name} : ignorée (séjour refait).")
    return lignes


def reparer_fin(chemin):
    """Termine le fichier par un saut de ligne, pour ne pas coller l'ajout suivant à une ligne coupée."""
    if chemin.exists() and chemin.stat().st_size > 0:
        with open(chemin, "rb") as fh:
            fh.seek(-1, 2)
            dernier = fh.read(1)
        if dernier != b"\n":
            with open(chemin, "a", encoding="utf-8") as fh:
                fh.write("\n")


def deja_faits(*chemins):
    return {r["encounter"] for chemin in chemins for r in lire_jsonl(chemin)}


def premier_message(fiche):
    return [{"role": "system", "content": SYSTEME},
            {"role": "user", "content": CONSIGNE.format(
                sexe=fiche.sexe, age=fiche.age, type_sejour=fiche.type_sejour,
                medicaments=liste(fiche.medicaments), actes=liste(fiche.actes),
                diagnostics=liste(fiche.diagnostics_internes))}]


def correction(motif, termes):
    """Consigne de réécriture : le modèle sait exactement ce qu'il doit corriger."""
    if motif in ("fuite", "pollution"):
        return (f"Ton texte contient des mots interdits : {', '.join(termes)}. "
                "Réécris le compte rendu complet sans ces mots, sans leurs synonymes ni "
                "leurs dérivés, en respectant toutes les règles. Donne uniquement le texte.")
    if motif == "coupe":
        return "Ton texte est trop long. Réécris-le complet en 120 à 200 mots. Donne uniquement le texte."
    return "Ton texte est trop court. Réécris-le complet en 120 à 200 mots. Donne uniquement le texte."


def generer(modele, messages, essai):
    """Renvoie (texte, coupé). Texte None si Ollama a interrompu la réponse
    (ex. « token repeat limit reached » : le modèle tournait en boucle)."""
    try:
        rep = ollama.chat(
            model=modele, messages=messages,
            # Graine différente à chaque essai, sinon le même texte reviendrait.
            options={"temperature": 0.7, "seed": GRAINE + essai, "num_predict": 600},
        )
    except ollama.ResponseError as e:
        print(f"    Erreur Ollama (essai {essai + 1}) : {str(e)[:80]}", flush=True)
        return None, False
    texte = rep["message"]["content"].strip()
    # Retire une éventuelle phrase d'introduction (« Voici le compte rendu corrigé : »).
    texte = re.sub(r"^voici[^\n]*:\s*", "", texte, flags=re.IGNORECASE)
    return texte, rep.get("done_reason") == "length"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", default="mistral-nemo")
    p.add_argument("--plafond", type=int, default=250, help="séjours max par spécialité")
    p.add_argument("--limite", type=int, default=None, help="nombre max de séjours (test)")
    p.add_argument("--fiches", type=Path, default=RACINE / "data" / "interim" / "fiches_B.jsonl")
    p.add_argument("--sortie", type=Path, default=RACINE / "data" / "final" / "comptes_rendus.jsonl")
    p.add_argument("--tranche", default=None,
                   help="k/n : ne traite que la part k sur n (plusieurs sessions en parallèle)")
    args = p.parse_args()

    if not args.fiches.exists():
        sys.exit(f"Fichier introuvable : {args.fiches} (raccourci Drive manquant ?)")

    # Tous les fichiers de la génération : sortie principale, tranches et rejets.
    base = args.sortie
    def tous_fichiers():
        return sorted(base.parent.glob(base.stem + "*.jsonl"))

    sel = selectionner(pd.read_json(args.fiches, lines=True), args.plafond)
    if args.tranche:
        # Chaque session a son propre fichier : deux sessions n'écrivent jamais au même endroit.
        k, n = (int(x) for x in args.tranche.split("/"))
        assert 1 <= k <= n, "tranche attendue sous la forme k/n, avec 1 <= k <= n"
        sel = sel.iloc[k - 1::n]
        args.sortie = base.with_name(f"{base.stem}_t{k}.jsonl")
    rejets = args.sortie.with_name(args.sortie.stem + "_rejets.jsonl")
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    if args.limite:
        sel = sel.head(args.limite)
    for chemin in (args.sortie, rejets):  # seulement nos propres fichiers
        reparer_fin(chemin)
    # Déjà faits : dans n'importe quel fichier (sessions précédentes et autres tranches).
    faits = deja_faits(*tous_fichiers())
    a_faire = sel[~sel["encounter"].isin(faits)]
    print(f"Sortie : {args.sortie.name}")
    print(f"Modèle : {args.modele} | sélection : {len(sel)} séjours | "
          f"déjà faits : {len(sel) - len(a_faire)} | à faire : {len(a_faire)}")

    for i, f in enumerate(a_faire.itertuples(index=False), start=1):
        t0 = time.time()
        historique, termes_vus = [], []
        messages = premier_message(f)
        resultat = None  # dernier texte obtenu : (texte, contrôle, nombre de mots)
        for essai in range(MAX_ESSAIS):
            texte, coupe = generer(args.modele, messages, essai)
            if texte is None:
                # Réponse interrompue : on repart de la consigne initiale, avec une autre graine.
                historique.append("erreur")
                messages = premier_message(f)
                continue
            ctrl = verifier(texte, f.specialite)
            mots = len(texte.split())
            resultat = (texte, ctrl, mots)
            motif = ("fuite" if ctrl["fuite"] else "pollution" if ctrl["pollution"]
                     else "coupe" if coupe else "court" if mots < MOTS_MIN else None)
            historique.append(motif or "ok")
            if motif is None:
                break
            # Essai suivant : on renvoie le texte au modèle avec ce qu'il doit corriger.
            termes = ctrl["fuite"] + [t for ts in ctrl["pollution"].values() for t in ts]
            termes_vus += [t for t in termes if t not in termes_vus]
            messages = messages + [{"role": "assistant", "content": texte},
                                   {"role": "user", "content": correction(motif, termes)}]

        if resultat is None:
            print(f"[{i}/{len(a_faire)}] {f.specialite:<25} {'/'.join(historique):<28} "
                  "aucun texte : séjour retenté à la prochaine session", flush=True)
            continue
        texte, ctrl, mots = resultat

        # Politique A : une fuite n'est jamais gardée ; une pollution est gardée mais marquée.
        enreg = {
            "encounter": f.encounter, "patient": f.patient, "split": f.split,
            "specialite": f.specialite, "texte": texte, "modele": args.modele,
            "essais": len(historique), "historique": historique,
            "pollution": ctrl["pollution"], "mots": mots,
            "duree_s": round(time.time() - t0, 1),
        }
        cible = rejets if ctrl["fuite"] else args.sortie
        if ctrl["fuite"]:
            enreg["fuite"] = ctrl["fuite"]
        with open(cible, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(enreg, ensure_ascii=False) + "\n")

        print(f"[{i}/{len(a_faire)}] {f.specialite:<25} {'/'.join(historique):<28} "
              f"{enreg['duree_s']:>4.0f} s  {', '.join(termes_vus)}", flush=True)

    # --- Bilan sur l'ensemble du fichier (toutes sessions confondues) ---
    lignes = [r for chemin in tous_fichiers() for r in lire_jsonl(chemin)]
    if lignes:
        # Une même ligne peut exister en double si deux sessions se sont chevauchées.
        b = pd.DataFrame(lignes).drop_duplicates("encounter")
        n = len(b)
        print("\n--- Bilan ---")
        print(f"Séjours traités : {n}")
        print(f"Acceptés du premier coup : {(b['essais'] == 1).mean() * 100:.1f} %")
        print(f"Taux de régénération (essais en plus / séjour) : {(b['essais'] - 1).sum() / n:.2f}")
        print(f"Rejetés pour fuite : {b['fuite'].notna().sum() if 'fuite' in b else 0}")
        print(f"Gardés avec pollution : {(b['pollution'].str.len() > 0).sum()}")
        print(f"Durée moyenne par séjour : {b['duree_s'].mean():.0f} s")
        if "fuite" in b:
            rej = b[b["fuite"].notna()].groupby("specialite").size()
            if len(rej):
                print("Rejets par spécialité :", rej.to_dict())


if __name__ == "__main__":
    main()
