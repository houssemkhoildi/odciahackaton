# T1 · Customer churn in October 2026

Predict, for each customer in `test.csv`, the probability that they **churn in October 2026**:
a mobile line inactive that month (`churn_mobile = 1`) or a Maxbox suspended that month (`churn_max = 1`).

## Files

| File | Rows | Content |
| --- | ---: | --- |
| `bss_history.csv` | 1,483,547 | Monthly BSS rows (same 47 columns as `bss/`). **Test customers stop in September**; train customers go to October. |
| `train.csv` | 111,307 | `msisdn, ligne_pdt, churn_oct`: train customers and their October answer |
| `test.csv` | 47,750 | `msisdn, ligne_pdt`: the customers to score |
| `sample_submission.csv` | 47,750 | `msisdn, score`: the format to upload, every test customer once |

You may join anything else in the lot (complaints, SmartCare, network KPIs through the customer's home `site`).
For test customers, records after 30 September are not available.

## Scoring

Average precision (PR-AUC) on the hidden October labels, 30 % public / 70 % private. Share of churners in train: 2.6%.
Churn is a **monthly event** and can be reversed: most churners are active again later, so past churn flags are useful features.
