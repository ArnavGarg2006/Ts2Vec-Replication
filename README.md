# TS2Vec Replication — G-13

Runnable replication of **"TS2Vec: Towards Universal Representation of Time
Series"** (Yue, Wang, Duan, Yang, Huang, Tong, Xu — AAAI 2022,
[arXiv:2106.10466](https://arxiv.org/abs/2106.10466)).

Pradyuman Singh (2021B5A71204P) · Arnav Garg (2023A7PS0638P) · Dhrubajyoti B. (2022A7PS1172P)

The whole point of this repo is that the numbers on the slides can be
regenerated with one command and diffed automatically against what was
reported.

---

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python verify_components.py
```

```bash
python test_ts2vec.py
```

```bash
python replicate.py
```

`verify_components.py` walks every component (filters, masking, cropping, each
loss, the training loop, all four encoding modes, both downstream protocols,
the CLI and the harness) and prints PASS/FAIL with the observed values —
filter shapes, dilations, receptive field, mask rates, loss magnitudes.
`test_ts2vec.py` is the assertion-only test suite.

`replicate.py` trains 4 datasets × 3 batch sizes (12 runs), evaluates each one,
and writes `results/results.csv`, `results/summary.md` and
`results/loss_curves.png`. It prints a reported-vs-replicated table and exits
non-zero if any reported cell falls outside the tolerance, so it works as a CI
check.

Single run, identical CLI to the original `ucr_*.sh` scripts:

```bash
python -u train.py ArrowHead UCR --loader UCR --batch-size 8 --repr-dims 320 --max-threads 8 --seed 42 --eval
```

---

## What is being replicated

Two stages, exactly as in the deck.

**Stage 1 — unsupervised representation learning.** The encoder is trained on
the *training split only*, with labels never touched. Each instance is turned
into two augmented context views by random cropping plus timestamp masking, and
the encoder is optimized with the hierarchical contrastive loss.

**Stage 2 — downstream evaluation.** The encoder is frozen. Every train and
test series is pushed through it, max-pooled over time into one 320-d instance
embedding, and an RBF-kernel SVM is fitted on the training embeddings. Reported
accuracy is that SVM's accuracy on the test embeddings.

### Method → code map

| Paper | Where |
|---|---|
| Encoder: input projection → timestamp masking → dilated CNN (Sec. 2.2) | [models/encoder.py](models/encoder.py) |
| 10 residual blocks, `GELU→DilatedConv→GELU→DilatedConv`, dilation 2^i, kernel 3, 64 channels (App. C.2) | [models/dilated_conv.py](models/dilated_conv.py) |
| Timestamp masking, Bernoulli(0.5) on latent vectors, resampled every forward pass (Sec. 2.3) | [models/encoder.py:66](models/encoder.py) |
| Random cropping, `0 < a1 ≤ a2 ≤ b1 ≤ b2 ≤ T` (Sec. 2.3, App. B.2) | [ts2vec.py](ts2vec.py) — `fit()` |
| Temporal contrastive loss (Eq. 1) | [models/losses.py](models/losses.py) — `temporal_contrastive_loss` |
| Instance-wise contrastive loss (Eq. 2) | [models/losses.py](models/losses.py) — `instance_contrastive_loss` |
| Hierarchical contrasting over max-pooled scales (Algorithm 1, Eq. 3) | [models/losses.py](models/losses.py) — `hierarchical_contrastive_loss` |
| Instance-level repr. by max pooling over all timestamps (Sec. 3.1) | [tasks/classification.py](tasks/classification.py) |
| SVM (RBF), C grid-searched over `{10^i, i ∈ [-4,4]} ∪ {∞}` (App. C.4) | [tasks/_eval_protocols.py](tasks/_eval_protocols.py) — `fit_svm` |
| Ridge regression on the last-timestamp repr., α grid on validation (Sec. 3.2, App. C.4) | [tasks/forecasting.py](tasks/forecasting.py) |

### Hyper-parameters (Appendix C.2, unchanged)

| | |
|---|---|
| Representation dim `K` | 320 |
| Hidden channels | 64 |
| Depth | 10 residual blocks (+1 output block) |
| Kernel size | 3 |
| Optimizer | AdamW, lr = 0.001 |
| Iterations | 200 (datasets under 100k values), 600 otherwise |
| Batch size | 8 by default; the ablation sweeps 4 / 8 / 16 |
| Max train length | 3000 timestamps |
| Seed | 42 |

No per-dataset tuning is performed — that is the paper's own protocol, since
choosing hyper-parameters per dataset would require the labels the first stage
is supposed to do without.

An important implementation detail carried over from the reference code: the
evaluated encoder is the **running average of the weights over every
optimization step** (`torch.optim.swa_utils.AveragedModel`), not the final
iterate. Dropping this changes the accuracies by a few points.

---

## Datasets

The four UCR datasets are committed under `datasets/UCR/` (they are small):

| Dataset | Train | Test | Length | Classes |
|---|---|---|---|---|
| ArrowHead | 36 | 175 | 251 | 3 |
| GunPoint | 50 | 150 | 150 | 2 |
| Coffee | 28 | 28 | 286 | 2 |
| ECG200 | 100 | 100 | 96 | 2 |

Format: `datasets/UCR/<Name>/<Name>_TRAIN.tsv` and `_TEST.tsv`, tab-separated,
column 0 is the label. Labels are remapped to `0..L-1` at load time. All four
ship z-normalized in the UCR archive, so no extra normalization is applied
(the datasets that *do* need it are listed in `datautils.NOT_NORMALIZED_UCR`).

To add another UCR dataset, drop its folder in next to these and pass its name.

### Forecasting (ETT)

The ETT CSVs are not committed (~15 MB). Download `ETTh1.csv`, `ETTh2.csv` and
`ETTm1.csv` from [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset)
(`ETT-small/`) into `datasets/forecasting/`, then:

```bash
python replicate_forecast.py --setting both
```

Splits follow the paper: 12 months train / 4 valid / 4 test, `StandardScaler`
fit on the training slice only, and seven calendar covariates (minute, hour,
day of week, day, day of year, month, ISO week) concatenated to the
observations. Metrics are reported per horizon — `H ∈ {24, 48, 168, 336, 720}`
for ETTh, `{24, 48, 96, 288, 672}` for ETTm — on both the normalized scale the
model trains on and the raw scale after inverting the scaler.

---

## Replication outcome

Full grid, seed 42, CPU (torch 2.13, scikit-learn 1.9), total wall clock ~7 min.
**9/9 reported cells reproduced**, mean absolute deviation **0.0088**.

| Batch | Dataset | Reported | Replicated | Delta | AUPRC | Status |
|---|---|---|---|---|---|---|
| 4 | ArrowHead | 0.805 | 0.811 | +0.006 | 0.851 | MATCH |
| 4 | GunPoint | 0.986 | 0.987 | +0.001 | 1.000 | MATCH |
| 4 | Coffee | – | 1.000 | – | 1.000 | not on a slide |
| 4 | ECG200 | 0.860 | 0.890 | +0.030 | 0.981 | MATCH |
| 8 | ArrowHead | 0.857 | 0.846 | −0.011 | 0.865 | MATCH |
| 8 | GunPoint | 0.980 | 0.980 | ±0.000 | 0.999 | MATCH |
| 8 | Coffee | – | 1.000 | – | 1.000 | not on a slide |
| 8 | ECG200 | 0.880 | 0.860 | −0.020 | 0.981 | MATCH |
| 16 | ArrowHead | 0.805 | 0.806 | +0.001 | 0.849 | MATCH |
| 16 | GunPoint | 0.973 | 0.973 | ±0.000 | 0.999 | MATCH |
| 16 | Coffee | – | 1.000 | – | 1.000 | not on a slide |
| 16 | ECG200 | 0.900 | 0.890 | −0.010 | 0.983 | MATCH |

GunPoint lands on the reported value exactly at all three batch sizes, and
ArrowHead does at batch size 16. Everything else is within one to three test
items of the deck (ECG200's ±0.030 is three of its 100 test series). The batch
size ablation reproduces qualitatively too: mean accuracy is flat across
4 / 8 / 16 (0.922 / 0.921 / 0.917) while individual datasets move by up to five
points — the paper's own observation in Appendix D.2.

`results/loss_curves.png` shows Stage 1 converging on all four datasets.

## Forecasting outcome

**Univariate** reproduces the paper's own Table 2 almost exactly, which is the
strongest available check on this code path (MSE, paper vs. replicated):

| H | ETTh1 | ETTh2 | | H | ETTm1 |
|---|---|---|---|---|---|
| 24 | 0.039 / 0.041 | 0.090 / 0.093 | | 24 | 0.015 / 0.016 |
| 48 | 0.062 / 0.068 | 0.124 / 0.125 | | 48 | 0.027 / 0.029 |
| 168 | 0.134 / 0.130 | 0.208 / 0.190 | | 96 | 0.044 / 0.050 |
| 336 | 0.154 / 0.169 | 0.213 / 0.200 | | 288 | 0.103 / 0.092 |
| 720 | 0.163 / 0.170 | 0.214 / 0.211 | | 672 | 0.156 / 0.131 |

**Which setting the deck reported.** Slide 16 gives one MSE/MAE pair per
dataset without saying whether it is univariate or multivariate, normalized or
raw, one horizon or an average. Rather than assume, `replicate_forecast.py`
scores the reported pair against every replicated cell and reports the closest.
The answer is unambiguous — **multivariate, normalized scale, H = 24**:

| Dataset | Deck | Replicated (multivar, norm, H=24) | Abs. diff |
|---|---|---|---|
| ETTh1 | 0.520 / 0.503 | 0.5188 / 0.4974 | 0.0068 |
| ETTh2 | 0.392 / 0.463 | 0.3827 / 0.4606 | 0.0117 |
| ETTm1 | 0.423 / 0.431 | 0.4700 / 0.4548 | 0.0708 |

All three datasets select the same cell out of the 60 candidates considered
(2 settings × 2 scales × 5 horizons + averages), so the identification is not a
coincidence of one dataset. ETTm1 sits further off than the other two but is
still closest by a wide margin, and it brackets the paper's own multivariate
H=24 figure (0.443 / 0.436).

So the deck's forecasting numbers are single-horizon results, not averages —
worth stating explicitly on the slide, since an unqualified "ETTh1 MSE = 0.52"
reads as a headline number and is ~7× the univariate figure for the same data.

Full per-horizon results for both settings are in `results/forecasting.md`.

## Reading the output

`results/summary.md` is the regenerated version of the table above:

| Batch | Dataset | Reported acc | Replicated acc | Delta | AUPRC | Final loss | Train (s) | Status |
|---|---|---|---|---|---|---|---|---|

`reported_results.json` holds the numbers from slides 14–16 and is the thing
being diffed against. Coffee was trained but no accuracy was put on a slide, so
it is measured and printed with no comparison.

Per-run artifacts land in `training/<Dataset>__UCR_<timestamp>/`: the encoder
weights (`model.pkl`), the frozen representations (`out.pkl`), metrics
(`eval_res.json`), the loss curve (`loss_log.npy`) and the full config
(`summary.json`).

### On exact reproducibility

Seed 42 is set for `random`, `numpy` and `torch` before anything else runs, and
each grid cell is a fresh subprocess, so **repeated runs on the same machine
give identical numbers**. Across machines they will not be bit-identical:
convolution kernel selection, thread count and CPU-vs-GPU all perturb
floating-point accumulation, and with test splits of 28–175 items a single
flipped prediction moves accuracy by 0.6–3.6 points. `replicate.py` therefore
compares within a ±0.05 tolerance (override with `--tolerance`). A cell drifting
by more than one or two test items is a genuine discrepancy worth investigating,
not noise.

---

## Repository layout

```
train.py               Stage 1 + Stage 2 for a single (dataset, config)
replicate.py           Runs the classification grid, diffs against the deck
replicate_forecast.py  Runs the ETT forecasting grid, identifies the deck's setting
show_forecast.py       Prints per-horizon metrics for completed forecasting runs
verify_components.py   Component health checks, prints observed values
test_ts2vec.py         Correctness tests for the model, losses and data loader
ts2vec.py              TS2Vec class: fit() and encode()
datautils.py           UCR / UEA / forecasting loaders
utils.py               Seeding, NaN-safe padding, cropping helpers
models/
  encoder.py           Input projection + timestamp masking + dilated CNN
  dilated_conv.py      SamePadConv, residual ConvBlock, DilatedConvEncoder
  losses.py            Temporal, instance-wise and hierarchical losses
tasks/
  classification.py    Frozen-encoder classification protocol
  forecasting.py       Ridge forecasting protocol
  _eval_protocols.py   SVM / logistic / kNN / ridge fitting
scripts/               ucr_4.sh, ucr_8.sh, ucr_16.sh, ucr_all.ps1, forecast_ett.sh
datasets/UCR/          ArrowHead, GunPoint, Coffee, ECG200
results/               Generated: results.csv, summary.md, loss_curves.png, raw/
training/              Generated: per-run checkpoints and metrics
```

## Useful flags

```bash
python replicate.py --datasets ECG200 --batch-sizes 8      # one cell
python replicate.py --report-only                          # rebuild the report
python replicate.py --tolerance 0.02                       # stricter check
python -u train.py GunPoint UCR --loader UCR --eval --eval-protocol linear --seed 42
python -u train.py ECG200 UCR --loader UCR --eval --seed 42 --irregular 0.5
```

`--irregular p` drops a fraction `p` of observations at random, reproducing the
paper's missing-data robustness analysis.
