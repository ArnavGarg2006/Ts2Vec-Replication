# TS2Vec replication - results

Seed 42, representation dim 320, SVM (RBF) evaluation protocol, match tolerance +/-0.050 absolute accuracy.

| Batch | Dataset | Reported acc | Replicated acc | Delta | AUPRC | Final loss | Train (s) | Status |
|---|---|---|---|---|---|---|---|---|
| 4 | ArrowHead | 0.805 | 0.811 | +0.006 | 0.851 | 1.008 | 24 | MATCH |
| 4 | GunPoint | 0.986 | 0.987 | +0.001 | 1.000 | 1.245 | 20 | MATCH |
| 4 | Coffee | - | 1.000 | - | 1.000 | 1.319 | 26 | no reported value |
| 4 | ECG200 | 0.860 | 0.890 | +0.030 | 0.981 | 1.324 | 17 | MATCH |
| 8 | ArrowHead | 0.857 | 0.846 | -0.011 | 0.865 | 1.423 | 32 | MATCH |
| 8 | GunPoint | 0.980 | 0.980 | +0.000 | 0.999 | 1.417 | 24 | MATCH |
| 8 | Coffee | - | 1.000 | - | 1.000 | 1.217 | 35 | no reported value |
| 8 | ECG200 | 0.880 | 0.860 | -0.020 | 0.981 | 1.466 | 20 | MATCH |
| 16 | ArrowHead | 0.805 | 0.806 | +0.001 | 0.849 | 1.204 | 52 | MATCH |
| 16 | GunPoint | 0.973 | 0.973 | +0.000 | 0.999 | 1.660 | 37 | MATCH |
| 16 | Coffee | - | 1.000 | - | 1.000 | 2.082 | 61 | no reported value |
| 16 | ECG200 | 0.900 | 0.890 | -0.010 | 0.983 | 1.983 | 27 | MATCH |

**9/9 reported cells reproduced within tolerance.**

- Mean absolute deviation from the deck: 0.0088
- Largest deviation: ECG200 at batch size 4 (+0.0300)

Mean replicated accuracy per batch size: bs=4: 0.922, bs=8: 0.921, bs=16: 0.917
