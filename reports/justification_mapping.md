# Justification du dictionnaire diagnostic → spécialité

Script : `src/01_etiquetage.py`. Dictionnaire exporté : `data/final/mapping_specialites.csv`.

## Règles générales

- Seuls les diagnostics marqués `(disorder)` par Synthea sont étiquetés. Les `(finding)`
  et `(situation)` (constats sociaux, emploi, éducation, antécédents) sont ignorés.
- Un séjour est gardé pour la classification uniquement si tous ses diagnostics
  classés relèvent d'une seule spécialité (11 433 séjours).
- Les séjours multi-spécialités (269) sont mis de côté pour l'extension multi-label.
- Un diagnostic absent du dictionnaire est ignoré : une étiquette douteuse est pire
  qu'un séjour non étiqueté.
- Couverture finale : 13 123 diagnostics classés sur 13 628 `(disorder)` (96,3 %).

## Choix discutables

| Diagnostic(s) | Spécialité retenue | Justification |
|---|---|---|
| Hyperlipidémie, hypertriglycéridémie | Endocrinologie | Troubles du métabolisme des lipides ; pourrait relever de la cardiologie. |
| Syndrome métabolique, hyperglycémie | Endocrinologie | Troubles métaboliques, proches du diabète. |
| Atteintes rénales liées au diabète (microalbuminurie, protéinurie) | Néphrologie | La manifestation est rénale, même si la cause est endocrinienne. |
| Neuropathie due au diabète | Neurologie | La manifestation est neurologique. |
| Commotions et lésions cérébrales | Neurologie | Traumatisme crânien suivi en neurologie ; pourrait relever de la traumatologie. |
| Rhinites allergiques | ORL | Prise en charge courante en ORL ; l'allergologie n'est pas une classe du projet. |
| COVID-19 | Pneumologie | Atteinte principalement respiratoire ; pourrait relever des maladies infectieuses. |
| Cancer de la prostate | Oncologie | Pourrait relever de l'urologie ; on suit la nature de la maladie (cancer). |
| Lacérations, entorses, fractures | Traumatologie-Orthopédie | Lésions traumatiques ; les lacérations pourraient relever de la chirurgie. |
| TDAH de l'enfant, dépendance aux drogues | Psychiatrie | Troubles psychiatriques ; la classe reste très petite. |

## Diagnostics volontairement non classés

Overdose, sepsis, choc septique, hypoxémie, troubles du sommeil, réaction allergique aiguë,
brûlures, dermatites, torus palatin : spécialité ambiguë (réanimation, toxicologie,
dermatologie) ou trop peu fréquents pour former une classe.

## Limites

- Les étiquettes viennent d'un dictionnaire écrit à la main, pas de médecins.
- Fort déséquilibre : Dentisterie (5045 séjours) contre Oncologie (58 séjours).
  Traité par plafonnement, pondération et regroupement des classes rares
  (règle fixée sur le train, phases 6 et 7).