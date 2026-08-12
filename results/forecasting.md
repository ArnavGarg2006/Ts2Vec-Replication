# TS2Vec replication - forecasting results

Ridge regression on the last-timestamp representation (Sec. 3.2). `norm` is the normalized scale the model is trained on; `raw` is after inverting the StandardScaler. Seed 42, repr-dim 320.

## Univariate

| Dataset | H | norm MSE | norm MAE | raw MSE | raw MAE |
|---|---|---|---|---|---|
| ETTh1 | 24 | 0.0410 | 0.1553 | 3.4489 | 1.4251 |
| ETTh1 | 48 | 0.0682 | 0.1998 | 5.7461 | 1.8336 |
| ETTh1 | 168 | 0.1300 | 0.2795 | 10.9499 | 2.5652 |
| ETTh1 | 336 | 0.1693 | 0.3279 | 14.2535 | 3.0086 |
| ETTh1 | 720 | 0.1703 | 0.3345 | 14.3393 | 3.0699 |
| **ETTh1** | **AVG** | **0.1158** | **0.2594** | **9.7475** | **2.3805** |
| ETTh2 | 24 | 0.0926 | 0.2303 | 12.4267 | 2.6684 |
| ETTh2 | 48 | 0.1245 | 0.2729 | 16.7123 | 3.1616 |
| ETTh2 | 168 | 0.1904 | 0.3489 | 25.5484 | 4.0421 |
| ETTh2 | 336 | 0.1995 | 0.3596 | 26.7732 | 4.1662 |
| ETTh2 | 720 | 0.2109 | 0.3733 | 28.2975 | 4.3250 |
| **ETTh2** | **AVG** | **0.1636** | **0.3170** | **21.9516** | **3.6726** |
| ETTm1 | 24 | 0.0156 | 0.0921 | 1.3126 | 0.8452 |
| ETTm1 | 48 | 0.0286 | 0.1263 | 2.4034 | 1.1582 |
| ETTm1 | 96 | 0.0504 | 0.1698 | 4.2369 | 1.5571 |
| ETTm1 | 288 | 0.0918 | 0.2315 | 7.7203 | 2.1238 |
| ETTm1 | 672 | 0.1310 | 0.2797 | 11.0213 | 2.5656 |
| **ETTm1** | **AVG** | **0.0634** | **0.1799** | **5.3389** | **1.6500** |

## Multivariate

| Dataset | H | norm MSE | norm MAE | raw MSE | raw MAE |
|---|---|---|---|---|---|
| ETTh1 | 24 | 0.5188 | 0.4974 | 10.2032 | 1.7891 |
| ETTh1 | 48 | 0.5690 | 0.5304 | 12.1508 | 1.9892 |
| ETTh1 | 168 | 0.7016 | 0.6118 | 15.2507 | 2.3247 |
| ETTh1 | 336 | 0.8412 | 0.6865 | 15.2306 | 2.4169 |
| ETTh1 | 720 | 1.0186 | 0.7799 | 16.3489 | 2.6353 |
| **ETTh1** | **AVG** | **0.7298** | **0.6212** | **13.8369** | **2.2310** |
| ETTh2 | 24 | 0.3827 | 0.4606 | 18.9593 | 3.2659 |
| ETTh2 | 48 | 0.5567 | 0.5734 | 30.9976 | 4.2100 |
| ETTh2 | 168 | 1.8149 | 1.0624 | 64.9532 | 6.8284 |
| ETTh2 | 336 | 2.2401 | 1.2101 | 86.4263 | 7.9460 |
| ETTh2 | 720 | 2.6438 | 1.3871 | 139.6022 | 9.9977 |
| **ETTh2** | **AVG** | **1.5277** | **0.9387** | **68.1877** | **6.4496** |
| ETTm1 | 24 | 0.4700 | 0.4548 | 8.5936 | 1.5494 |
| ETTm1 | 48 | 0.5539 | 0.5002 | 10.6327 | 1.7665 |
| ETTm1 | 96 | 0.6189 | 0.5488 | 11.1561 | 1.9027 |
| ETTm1 | 288 | 0.6770 | 0.5882 | 13.1260 | 2.1225 |
| ETTm1 | 672 | 0.7560 | 0.6396 | 14.8564 | 2.3281 |
| **ETTm1** | **AVG** | **0.6152** | **0.5463** | **11.6729** | **1.9338** |

## Against the deck (slide 16)

The deck gives a single MSE/MAE pair per dataset without stating the setting, the scale, or whether it is one horizon or an average. Each reported pair is therefore matched against every replicated cell and the closest one is shown, with the runner-up for context.

| Dataset | Reported MSE/MAE | Closest replicated cell | Repl. MSE/MAE | Abs. diff |
|---|---|---|---|---|
| **ETTh1** | 0.520 / 0.503 | multivar, norm, H=24 | 0.5188 / 0.4974 | 0.0068 |
|  | 0.520 / 0.503 | multivar, norm, H=48 | 0.5690 / 0.5304 | 0.0764 |
| **ETTh2** | 0.392 / 0.463 | multivar, norm, H=24 | 0.3827 / 0.4606 | 0.0117 |
|  | 0.392 / 0.463 | univar, norm, H=720 | 0.2109 / 0.3733 | 0.2708 |
| **ETTm1** | 0.423 / 0.431 | multivar, norm, H=24 | 0.4700 / 0.4548 | 0.0708 |
|  | 0.423 / 0.431 | multivar, norm, H=48 | 0.5539 / 0.5002 | 0.2001 |
