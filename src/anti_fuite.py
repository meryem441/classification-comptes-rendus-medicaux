"""Phase 6 : filtre anti-fuite (le texte ne doit nommer ni le diagnostic ni la spécialité).

Pour chaque spécialité : noms des maladies (français et anglais, synonymes, abréviations)
et noms de la spécialité ou du spécialiste. Les mots de description restent permis
(« dentaire », « cardiaque », « toux »...) : un vrai compte rendu les emploie.

La comparaison se fait sans accents et sans majuscules : écrire les motifs ainsi.
"""
import re
import unicodedata

# Paraphrase « infection / inflammation (+ 2 mots au plus) + de l'organe ».
# Ex. « infection virale du sinus », « inflammation aiguë de la gorge ».
def _paraphrase(organes):
    return rf"(?:infect|inflamm)\w*(?: \w+){{0,2}} (?:du|des|de la|de l'|de l) ?(?:{organes})"


# Même idée avec un adjectif : « inflammation gingivale », « infection sinusale ».
def _paraphrase_adj(adjectifs):
    return rf"(?:infect|inflamm)\w*(?: \w+)? (?:{adjectifs})"


MOTS_INTERDITS = {
    "Dentisterie": [
        r"gingivit", r"maladie gingivale", r"gingival disease", r"parodont",
        r"carie", r"caries", r"abces dentaire", r"infection (dentaire|de la dent|of tooth)",
        r"dents? incluses?", r"molaires? incluses?", r"impacted", r"alveolit",
        r"edent", r"perte (de|des) dents", r"loss of teeth", r"resorption",
        r"dentist", r"chirurgien[- ]dentiste", r"chirurgien dentaire", r"odontolog",
        r"stomatolog", _paraphrase(r"gencives?"), _paraphrase_adj(r"gingiva\w*"),
    ],
    "ORL": [
        r"sinusit", r"pharyngit", r"angine", r"otite", r"otitis", r"rhinite", r"rhinitis",
        r"rhume des foins", r"sore throat", r"streptococc",
        r"orl", r"oto-?rhino", r"otorhino",
        _paraphrase(r"sinus|gorge|oreilles?|pharynx|amygdales?"),
        _paraphrase_adj(r"sinusa\w*|pharyng\w*|amygdalien\w*|auriculaire\w*"),
    ],
    "Pneumologie": [
        r"bronchit", r"asthm", r"apnee", r"apnea", r"saos", r"pneumoni", r"pneumopathi",
        r"bpco", r"copd", r"bronchopneumopathi", r"emphysem", r"covid", r"coronavirus",
        r"sars-?cov", r"pneumolog",
        r"infection pulmonaire", _paraphrase(r"bronches|poumons?|voies respiratoires"),
        _paraphrase_adj(r"bronchique\w*|pulmonaire\w*"),
    ],
    "Cardiologie": [
        r"hypertension", r"hta", r"insuffisance cardiaque", r"heart failure",
        r"cardiopathi", r"ischemic heart", r"infarctus", r"infarction", r"idm",
        r"syndrome coronarien", r"fibrillation", r"acfa", r"stenose", r"stenosis",
        r"retrecissement aortique", r"insuffisance mitrale", r"regurgitation",
        r"cardiolog",
    ],
    "Endocrinologie": [
        r"diabet", r"syndrome metabolique", r"metabolic syndrome", r"hyperglycemi",
        r"hyperlipidemi", r"dyslipidemi", r"hypercholesterolemi", r"hypertriglyceridemi",
        r"cholesterol eleve", r"endocrinolog", r"diabetolog",
    ],
    "Néphrologie": [
        r"insuffisance renale", r"maladie renale", r"kidney disease", r"renal disease",
        r"mrc", r"irc", r"nephropathi", r"microalbuminuri", r"proteinuri",
        r"nephrolog", r"atteinte renale", _paraphrase_adj(r"renale?s?"),
        r"(?:maladie|atteinte|insuffisance)(?: \w+){0,2} (?:du|des) reins?",
    ],
    "Urologie": [
        r"cystit", r"infection urinaire", r"infections urinaires",
        r"infection vesicale", _paraphrase(r"voies urinaires|vessie"), _paraphrase_adj(r"vesica\w*|urinaire\w*"),
        r"ivu",
        r"urinary tract infection", r"pyelonephrit", r"urolog",
    ],
    "Traumatologie-Orthopédie": [
        r"fracture", r"entorse", r"sprain", r"luxation", r"subluxation",
        r"rupture (du|des|d'un) (tendon|ligament)", r"dechirure", r"coiffe des rotateurs",
        r"rotator cuff", r"ligament croise", r"cruciate", r"lacerat", r"plaie",
        r"coup du lapin", r"whiplash", r"scolios", r"orthoped", r"traumatolog",
    ],
    "Rhumatologie": [
        r"arthrose", r"gonarthrose", r"coxarthrose", r"osteoarthrit", r"osteoporo",
        r"fibromyalgi", r"rhumatolog",
    ],
    "Neurologie": [
        r"epilep", r"trouble convulsif", r"seizure", r"migrain", r"avc",
        r"accident vasculaire", r"stroke", r"alzheimer", r"demence", r"dementia",
        r"neuropathi", r"commotion", r"concussion", r"traumatisme cranien",
        r"lesion cerebrale", r"brain injury", r"neurolog",
    ],
    "Psychiatrie": [
        r"toxicomani", r"addiction", r"dependance", r"abus de (drogues?|substances?)",
        r"drug abuse", r"tdah", r"adhd", r"deficit de l'attention", r"attention deficit",
        r"hyperactivit", r"psychiatr", r"addictolog",
    ],
    "Hématologie": [
        r"anemi", r"hematolog",
    ],
    "Gynécologie-Obstétrique": [
        r"fausse couche", r"miscarriage", r"avortement spontane", r"grossesse extra",
        r"grossesse ectopique", r"geu", r"tubal pregnancy", r"oeuf clair", r"blighted ovum",
        r"anomalie chromosomique", r"trisomi", r"eclampsi", r"pre-?eclampsi",
        r"gyneco", r"obstetri", r"sage-femme",
    ],
    "Gastro-entérologie": [
        r"polype", r"polyp", r"appendicit", r"gastro-?enterolog", r"hepato-?gastro",
    ],
    "Oncologie": [
        r"cancer", r"carcinom", r"neoplas", r"tumeur maligne", r"malin", r"maligne",
        r"malignant", r"metasta", r"oncolog",
    ],
}

# Un motif doit commencer au début d'un mot (« hta » ne doit pas trouver « shtak »).
# Les abréviations courtes doivent aussi finir en fin de mot.
_COURTS = {"hta", "idm", "acfa", "mrc", "irc", "ivu", "avc", "geu", "orl",
           "saos", "bpco", "copd", "tdah", "adhd", "malin"}
REGEX = {
    spec: re.compile(
        "|".join(rf"\b(?:{m})\b" if m in _COURTS else rf"\b(?:{m})" for m in motifs)
    )
    for spec, motifs in MOTS_INTERDITS.items()
}


def normaliser(texte):
    """Minuscules, sans accents, apostrophes unifiées."""
    t = unicodedata.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.replace("’", "'")


def detecter(texte):
    """Renvoie {spécialité: [termes trouvés]} pour toutes les spécialités touchées."""
    t = normaliser(texte)
    trouves = {}
    for spec, rx in REGEX.items():
        termes = sorted({m.group(0) for m in rx.finditer(t)})
        if termes:
            trouves[spec] = termes
    return trouves


def verifier(texte, specialite):
    """Contrôle d'un compte rendu.

    fuite     : termes de SA spécialité (diagnostic ou spécialité nommés) -> régénérer.
    pollution : maladies d'AUTRES spécialités inventées par le LLM (bruit d'étiquette).

    Séjour multi-spécialités (« Cardiologie|Dentisterie », phase 13) : toutes ses spécialités sont contrôlées.
    """
    trouves = detecter(texte)
    fuite = [t for s in specialite.split("|") for t in trouves.pop(s, [])]
    return {"fuite": fuite, "pollution": trouves, "ok": not fuite and not trouves}
