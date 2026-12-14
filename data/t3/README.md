# T3 · Segmentation: a QoE score that explains churn

Give each of the 109,465 customers of `customers.csv` (active in November 2026: 58,276 Maxbox,
51,189 mobile) a **QoE score from 0 (very bad experience) to 100 (very good)**.

The score must come from an **explainable formula** you design: a mathematical combination of QoS and QoE parameters
(SmartCare voice and data sessions, radio KPIs and incidents of the customer's site, …), each with its weight.
**No machine-learning model**: the point is to show which parameters drive the experience, and by how much.
Hand in the formula with the weight of each parameter and why (with your deliverables).

## Files

| File | Rows | Content |
| --- | ---: | --- |
| `customers.csv` | 109,465 | `msisdn, product` |
| `sample_submission.csv` | 109,465 | `msisdn, score`: every customer once, score between 0 and 100 |

The BSS you have stops in **October 2026**; QoE data (SmartCare voice from 12/11, data sessions from 22/11) runs to early December.

## How it is checked

A hidden set holds customers who **churned in November 2026** (and have QoE data) and, for each of them, one customer
with the same profile (product, offer, tenure and the same amount of traffic) who did not: as many churners as non-churners.
Churn means: mobile line inactive that month, or Maxbox suspended. Counting traffic does not help: the pairs have the same activity. On that set we measure how well your
score explains churn: churners should be **close to 0**, the others high.

Two measures, shown **side by side** on the leaderboard (both from −1 to 1, sign flipped so that higher is better):

* **Linear: Pearson correlation** between your score and churn. Rewards scores whose values follow churn
  (churners really close to 0, the others really high).
* **Non-linear: Spearman correlation** (rank order). Rewards putting churners below the others, whatever the exact values.

A constant score gets 0 on both. The leaderboard is sorted by the linear measure; the jury weighs both,
with your formula and how clearly it explains the experience.

