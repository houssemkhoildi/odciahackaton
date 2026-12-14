# T3: explainable QoE score
Each parameter is turned into a percentile "badness" b from 0 (best) to 1 (worst).
Missing values get the average badness.
raw = 1 - sum(weight * b); score = raw rescaled to 0-100.

| Parameter | Weight | Why |
|---|---|---|
| 4G download throughput of the site (Oct) | 0.20 | speed felt by the user |
| 4G downlink PRB load (Oct) | 0.15 | congestion |
| Site incident minutes (Sep-Oct) | 0.15 | outages |
| Customer voice drop rate (smoothed) | 0.15 | dropped calls |
| Customer voice failure rate (smoothed) | 0.10 | failed calls |
| Site 4G drop rate (Oct) | 0.10 | unstable connection |
| Site RRC setup failure (Oct) | 0.05 | access problems |
| Customer call setup time | 0.05 | waiting time |
| Technical complaints before November | 0.05 | reported dissatisfaction |

Weights are expert judgement, not fitted by a model.
Limits: radio data is 4G only; SmartCare data sessions are not used.
