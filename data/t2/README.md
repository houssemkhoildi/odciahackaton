# T2 · Predict the typology of a contact

Orange's CRM gives each customer contact a **typology** (e.g. `RET632-Echec de connexion`, `RET634-Lenteur`,
`REC541-Perte de solde`, `RES761-Autre motif`). Predict it for each contact of `test.csv`, mobile and Maxbox
(5,973 mobile and 53,569 Maxbox contacts in all), from what we know about the customer: BSS, SmartCare,
network KPIs and incidents of their site, their other contacts… **There is no text.**

## Files

| File | Rows | Content |
| --- | ---: | --- |
| `train.csv` | 47,634 | `contact_id, msisdn, creation_date, mois_crm, plusieurs_lignes, site_mentionne, product, typologie, type_reclamation` |
| `test.csv` | 11,908 | `contact_id, msisdn, creation_date, mois_crm, plusieurs_lignes, site_mentionne, product` |
| `sample_submission.csv` | 11,908 | `contact_id, typologie` |
| `typologies.csv` | 112 + | every typology code seen, with its label |

A customer is either in train or in test, never both (19,902 train customers, 4,822 test customers).
Only technical, commercial and cancellation contacts are included (no `autre`: information, IVR, administrative requests).
`type_reclamation` is the family of the typology (technique / commerciale / résiliation), given in train only.
The letters of the code give the family too (RET = technical, REC = commercial, RES = cancellation).
Use only information dated **before** `creation_date`.

## Submit

`contact_id,typologie`: every test contact once. Give the code (`RET632`) or the full typology (`RET632-Echec de connexion`):
only the code before the first `-` is compared.

## Scoring

Weighted F1 over the typology codes (each code weighted by how often it occurs in the test), 30 % public / 70 % private.
Always answering the most frequent code (`RET632`) scores 0.1229.
