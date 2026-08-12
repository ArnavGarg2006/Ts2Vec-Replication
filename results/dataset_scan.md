# Dataset scan

18 datasets profiled and auto-configured. Profiling uses no labels and no training.

| Dataset | Source | Shape | Classes | Depth | Dims | Batch | Iters | temporal_unit | Norm | VarAttn | TimeEmb | HardNeg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArrowHead | UCR | 36×251×1 | 3 | 5 | 320 | 4 | 200 | 0 | – | – | – | ✓ |
| GunPoint | UCR | 50×150×1 | 2 | 5 | 320 | 4 | 200 | 0 | – | – | – | ✓ |
| Coffee | UCR | 28×286×1 | 2 | 6 | 128 | 4 | 200 | 0 | – | – | – | ✓ |
| ECG200 | UCR | 100×96×1 | 2 | 4 | 320 | 8 | 200 | 0 | – | – | – | ✓ |
| Chinatown | UCR | 20×24×1 | 2 | 3 | 128 | 4 | 200 | 0 | – | – | – | ✓ |
| ItalyPowerDemand | UCR | 67×24×1 | 2 | 3 | 320 | 8 | 200 | 0 | – | – | – | ✓ |
| PowerCons | UCR | 180×144×1 | 2 | 5 | 320 | 8 | 200 | 0 | – | – | – | ✓ |
| Rock | UCR | 20×2844×1 | 4 | 9 | 128 | 4 | 200 | 2 | – | – | – | ✓ |
| Beef | UCR | 30×470×1 | 5 | 6 | 128 | 4 | 200 | 0 | – | – | – | ✓ |
| OliveOil | UCR | 30×570×1 | 4 | 7 | 128 | 4 | 200 | 1 | – | – | – | ✓ |
| Crop | UCR | 7200×46×1 | 24 | 3 | 320 | 8 | 600 | 0 | – | – | – | ✓ |
| FordA | UCR | 3601×500×1 | 2 | 6 | 320 | 8 | 600 | 0 | – | – | – | ✓ |
| DodgerLoopDay | UCR | 78×288×1 | 7 | 6 | 320 | 8 | 200 | 0 | ✓ | – | – | ✓ |
| BasicMotions | UEA | 40×100×6 | 4 | 4 | 320 | 4 | 200 | 0 | – | ✓ | – | ✓ |
| ArticularyWordRecognition | UEA | 275×144×9 | 25 | 5 | 320 | 8 | 600 | 0 | – | ✓ | – | ✓ |
| NATOPS | UEA | 180×51×24 | 6 | 3 | 320 | 8 | 600 | 0 | – | ✓ | – | ✓ |
| raw-scale-sensor | SYN | 60×200×1 | 2 | 5 | 320 | 4 | 200 | 0 | ✓ | – | – | ✓ |
| gappy-sensor-30pct | SYN | 60×200×1 | 2 | 5 | 320 | 4 | 200 | 0 | – | – | ✓ | ✓ |

## Branch coverage

| Configuration branch | Datasets | Exercised by |
|---|---|---|
| shallow depth (<10) | 18 | ArrowHead, GunPoint, Coffee, ECG200, Chinatown (+13) |
| full depth (10) | 0 | **none** |
| reduced repr dims | 5 | Coffee, Chinatown, Rock, Beef, OliveOil |
| small batch (<8) | 10 | ArrowHead, GunPoint, Coffee, Chinatown, Rock (+5) |
| 600-iteration budget | 4 | Crop, FordA, ArticularyWordRecognition, NATOPS |
| temporal_unit > 0 | 2 | Rock, OliveOil |
| normalization applied | 2 | DodgerLoopDay, raw-scale-sensor |
| variable attention on | 3 | BasicMotions, ArticularyWordRecognition, NATOPS |
| time embedding on | 1 | gappy-sensor-30pct |
| hard negatives on | 18 | ArrowHead, GunPoint, Coffee, ECG200, Chinatown (+13) |
| multivariate input | 3 | BasicMotions, ArticularyWordRecognition, NATOPS |
| many classes (>5) | 4 | Crop, DodgerLoopDay, ArticularyWordRecognition, NATOPS |
| large N (>1000) | 2 | Crop, FordA |
| long series (>1000) | 1 | Rock |
| very short series (<32) | 2 | Chinatown, ItalyPowerDemand |
| seasonal signal detected | 8 | ArrowHead, ItalyPowerDemand, PowerCons, FordA, DodgerLoopDay (+3) |
| class imbalance flagged | 2 | ECG200, OliveOil |
| missing values present | 2 | DodgerLoopDay, gappy-sensor-30pct |

**17/18 branches exercised.**
Uncovered: full depth (10)
