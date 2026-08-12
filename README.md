<div align="center">

<img src="assets/hero.svg" alt="TS2Vec Replication — 9/9 reported results reproduced" width="100%">

**Towards Universal Representation of Time Series** — reproduced end to end, and verified automatically.

[![Python](https://img.shields.io/badge/Python-3.10%20→%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-69%2F69%20passing-2ea44f)](test_ts2vec.py)
[![Checks](https://img.shields.io/badge/component%20checks-59%2F59%20passing-2ea44f)](verify_components.py)
[![Replication](https://img.shields.io/badge/reported%20results-9%2F9%20reproduced-2ea44f)](results/summary.md)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2106.10466-b31b1b)](https://arxiv.org/abs/2106.10466)

*Yue, Wang, Duan, Yang, Huang, Tong, Xu — **AAAI 2022***

**Group G-13** · Pradyuman Singh `2021B5A71204P` · Arnav Garg `2023A7PS0638P` · Dhrubajyoti B. `2022A7PS1172P`

</div>

---

## ✨ The one-line pitch

Learn a time series representation **once, without a single label** — then reuse
that frozen encoder for classification *and* forecasting. This repo rebuilds
TS2Vec from the paper, reruns every number on our slides, and **diffs the
results automatically** so nothing rests on "trust me, it worked."

```bash
pip install -r requirements.txt && python replicate.py
```

That one command retrains 12 models and prints a reported-vs-replicated table.
It exits non-zero if any number drifts — so it doubles as CI.

---

## 🎯 Results at a glance

<img src="assets/results.svg" alt="Nine of nine reported accuracies reproduced, mean absolute deviation 0.0088" width="100%">

### Classification — 9/9 reproduced

Four UCR datasets × three batch sizes. Mean absolute deviation from our slides: **0.0088**.

| Batch | Dataset | Reported | Replicated | Δ | Status |
|:-----:|:--------|:--------:|:----------:|:-------:|:------:|
| 4 | ArrowHead | 0.805 | 0.811 | `+0.006` | ✅ |
| 4 | GunPoint | 0.986 | 0.987 | `+0.001` | ✅ |
| 4 | Coffee | – | 1.000 | – | 🆕 |
| 4 | ECG200 | 0.860 | 0.890 | `+0.030` | ✅ |
| 8 | ArrowHead | 0.857 | 0.846 | `−0.011` | ✅ |
| 8 | GunPoint | 0.980 | **0.980** | `±0.000` | 🎯 |
| 8 | Coffee | – | 1.000 | – | 🆕 |
| 8 | ECG200 | 0.880 | 0.860 | `−0.020` | ✅ |
| 16 | ArrowHead | 0.805 | 0.806 | `+0.001` | ✅ |
| 16 | GunPoint | 0.973 | **0.973** | `±0.000` | 🎯 |
| 16 | Coffee | – | 1.000 | – | 🆕 |
| 16 | ECG200 | 0.900 | 0.890 | `−0.010` | ✅ |

> 🎯 **GunPoint lands exactly on the reported value at all three batch sizes.**
> Everything else is within one to three test items — on ECG200, a single
> flipped prediction is worth 0.010, so ±0.030 is three series out of 100.

<div align="center"><img src="results/loss_curves.png" alt="Stage 1 training loss on all four datasets" width="100%"></div>

### Forecasting — reproduces the paper's own Table 2

Univariate MSE, **paper → ours**. This is the strongest possible check, because
these exact values are published:

| H | ETTh1 | ETTh2 | | H | ETTm1 |
|:--:|:--|:--|:--:|:--:|:--|
| 24 | 0.039 → **0.041** | 0.090 → **0.093** | | 24 | 0.015 → **0.016** |
| 48 | 0.062 → **0.068** | 0.124 → **0.125** | | 48 | 0.027 → **0.029** |
| 168 | 0.134 → **0.130** | 0.208 → **0.190** | | 96 | 0.044 → **0.050** |
| 336 | 0.154 → **0.169** | 0.213 → **0.200** | | 288 | 0.103 → **0.092** |
| 720 | 0.163 → **0.170** | 0.214 → **0.211** | | 672 | 0.156 → **0.131** |

### 🔍 A finding about our own slides

Slide 16 reports one MSE/MAE pair per dataset — but never says *which* setting,
scale, or horizon. So instead of assuming, `replicate_forecast.py` scores each
reported pair against **all 60 replicated cells** (2 settings × 2 scales ×
5 horizons + averages) and reports the closest match:

| Dataset | Slide 16 | Closest cell → `multivariate · normalized · H=24` | Abs. diff |
|:--|:--:|:--:|:--:|
| ETTh1 | 0.520 / 0.503 | **0.5188 / 0.4974** | `0.0068` |
| ETTh2 | 0.392 / 0.463 | **0.3827 / 0.4606** | `0.0117` |
| ETTm1 | 0.423 / 0.431 | **0.4700 / 0.4548** | `0.0708` |

**All three datasets select the same cell.** Our forecasting numbers are
**single-horizon (H=24), not averages over horizons** — worth stating on the
slide, since an unqualified "ETTh1 MSE = 0.52" is ~7× the univariate figure on
the same data and would read as a failed replication to anyone checking against
the paper.

Full per-horizon results → [`results/forecasting.md`](results/forecasting.md)

---

## 🧠 How TS2Vec actually works

The problem: most representation learners produce **one vector per series**.
Great for classification, useless for forecasting or anomaly detection, which
need to reason about *specific timestamps*. TS2Vec produces a vector **per
timestamp**, at every semantic scale, with no labels.

<img src="assets/architecture.svg" alt="Encoder: raw series, input projection, timestamp masking, dilated CNN with doubling dilation, timestamp-level representations" width="100%">

Three ideas carry the whole method.

### 1 · Contextual consistency

Two augmented *views* of the same series are built by random cropping plus
timestamp masking. The same timestamp seen in two different contexts must
produce the same representation. Crucially, neither augmentation changes the
*magnitude* of the signal — unlike scaling or permutation, which break time
series semantics.

<img src="assets/contrastive.svg" alt="Two overlapping crops produce two views; the same timestamp in both is a positive pair, other timestamps and other series are negatives" width="100%">

### 2 · Hierarchical contrasting

The loss isn't computed once. Representations are max-pooled along time, the
loss is recomputed, and this repeats until one vector remains — so the model
learns features that survive at every scale, from individual timestamps up to
whole-series identity.

<img src="assets/hierarchical.svg" alt="The contrastive loss recomputed at each max-pooling level, from 16 timestamps down to one" width="100%">

### 3 · Two complementary negatives

*Temporal* negatives are other timestamps in the same series (learns dynamics).
*Instance* negatives are other series in the batch at the same timestamp
(learns identity). Together they're discriminative **and** generalizable.

Then the encoder is **frozen forever**. Classification max-pools to one 320-d
vector and fits an SVM. Forecasting takes the last timestamp's vector and fits
a ridge regression. Anomaly detection compares masked against unmasked. Same
weights, no fine-tuning.

---

## 🚀 Quick start

```bash
pip install -r requirements.txt
```

```bash
python verify_components.py
```

```bash
python replicate.py
```

<details>
<summary><b>What each command does</b></summary>

| Command | What happens |
|:--|:--|
| `python verify_components.py` | 49 health checks across every component — prints filter shapes, dilations, receptive field, mask rates, loss values. Proof the machinery is wired up. |
| `python test_ts2vec.py` | 24 unit tests. Assertions only, fast. |
| `python replicate.py` | The headline run: 12 models trained + evaluated, diffed against the slides. ~7 min on CPU. |
| `python replicate_forecast.py --setting both` | ETT forecasting. Needs the CSVs (see below). Slow — hours on CPU. |
| `python show_forecast.py` | Pretty-print per-horizon metrics for finished runs. |

</details>

Single run, using the exact CLI from our original `ucr_*.sh` scripts:

```bash
python -u train.py ArrowHead UCR --loader UCR --batch-size 8 --repr-dims 320 --max-threads 8 --seed 42 --eval
```

<details>
<summary><b>Handy flags</b></summary>

```bash
python replicate.py --datasets ECG200 --batch-sizes 8      # one cell
python replicate.py --report-only                          # rebuild report, no training
python replicate.py --tolerance 0.02                       # stricter check
python -u train.py GunPoint UCR --loader UCR --eval --eval-protocol linear --seed 42
python -u train.py ECG200 UCR --loader UCR --eval --seed 42 --irregular 0.5
```

`--irregular p` randomly drops a fraction `p` of observations, reproducing the
paper's missing-data robustness analysis.

</details>

---

## 📐 Faithfulness to the paper

Every hyper-parameter is the paper's default (Appendix C.2). **Nothing is tuned
per dataset** — that's the paper's own protocol, since tuning would require the
labels stage 1 is supposed to do without.

<table>
<tr><td>

| Setting | Value |
|:--|:--|
| Representation dim `K` | 320 |
| Hidden channels | 64 |
| Depth | 10 blocks + output block |
| Kernel size | 3 |

</td><td>

| Setting | Value |
|:--|:--|
| Optimizer | AdamW, lr `1e-3` |
| Iterations | 200 (`<`100k values), else 600 |
| Max train length | 3000 |
| Seed | 42 |

</td></tr>
</table>

### Paper → code map

| Paper | File |
|:--|:--|
| Encoder: projection → masking → dilated CNN *(Sec. 2.2)* | [`models/encoder.py`](models/encoder.py) |
| 10 residual blocks, dilation 2ⁱ, kernel 3, 64 ch *(App. C.2)* | [`models/dilated_conv.py`](models/dilated_conv.py) |
| Timestamp masking, Bernoulli(0.5), latent space *(Sec. 2.3)* | [`models/encoder.py`](models/encoder.py) |
| Random cropping, `0 < a₁ ≤ a₂ ≤ b₁ ≤ b₂ ≤ T` *(Sec. 2.3, App. B.2)* | [`ts2vec.py`](ts2vec.py) → `fit()` |
| Temporal contrastive loss *(Eq. 1)* | [`models/losses.py`](models/losses.py) |
| Instance-wise contrastive loss *(Eq. 2)* | [`models/losses.py`](models/losses.py) |
| Hierarchical contrasting *(Algorithm 1, Eq. 3)* | [`models/losses.py`](models/losses.py) |
| Instance repr. by max pooling *(Sec. 3.1)* | [`tasks/classification.py`](tasks/classification.py) |
| SVM, `C ∈ {10ⁱ} ∪ {∞}` *(App. C.4)* | [`tasks/_eval_protocols.py`](tasks/_eval_protocols.py) |
| Ridge on last timestamp, α on validation *(Sec. 3.2)* | [`tasks/forecasting.py`](tasks/forecasting.py) |

> ⚠️ **One detail that matters more than it looks.** The evaluated encoder is
> the **running average of weights over every optimization step**
> (`swa_utils.AveragedModel`), not the final iterate. Drop it and accuracies
> move by several points.

---

## 📦 Data

The four UCR datasets ship with this repo — they're tiny:

| Dataset | Train | Test | Length | Classes | Domain |
|:--|:--:|:--:|:--:|:--:|:--|
| ArrowHead | 36 | 175 | 251 | 3 | Arrowhead outlines → anthropology |
| GunPoint | 50 | 150 | 150 | 2 | Hand motion → gun vs. point |
| Coffee | 28 | 28 | 286 | 2 | Spectrograms → Arabica vs. Robusta |
| ECG200 | 100 | 100 | 96 | 2 | Heartbeat → normal vs. infarction |

All four are already z-normalized in the UCR archive, so no rescaling is applied.

**ETT forecasting data is *not* committed** (~15 MB, not ours to redistribute).
Grab `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv` from
[zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset) → `datasets/forecasting/`.
Splits follow the paper: 12 months train / 4 valid / 4 test, scaler fit on train
only, 7 calendar covariates appended.

---

## 🗂️ Repository layout

```
├── ts2vec.py                 ← the model: fit() and encode()
├── models/
│   ├── encoder.py            ← projection + timestamp masking + dilated CNN
│   ├── dilated_conv.py       ← SamePadConv, residual blocks, the 22 filters
│   └── losses.py             ← temporal / instance / hierarchical losses
├── tasks/
│   ├── classification.py     ← frozen encoder → max-pool → SVM
│   ├── forecasting.py        ← frozen encoder → ridge → per-horizon metrics
│   └── _eval_protocols.py    ← SVM / logistic / kNN / ridge fitting
├── autots2vec/               ← the self-configuring layer
│   ├── profiler.py           ← label-free dataset statistics
│   ├── config.py             ← profile → configuration, with reasons
│   ├── metrics.py            ← representation quality without labels
│   ├── zoo.py                ← profile-indexed encoder library / transfer
│   └── model.py              ← AutoTS2Vec orchestrator
├── automl.py                 ← one command for any dataset
├── scan_datasets.py          ← 18 datasets, branch-coverage matrix
├── benchmark_auto.py         ← the ablation behind the honest table above
├── train.py                  ← Stage 1 + Stage 2 for one config
├── replicate.py              ← classification grid, auto-diffed
├── replicate_forecast.py     ← forecasting grid, identifies the deck's setting
├── verify_components.py      ← 59 component health checks
├── test_ts2vec.py            ← 24 unit tests (replication)
├── test_auto.py              ← 45 unit tests (auto layer, extensions, tasks)
├── datautils.py · utils.py   ← loaders, seeding, NaN-safe helpers
├── scripts/                  ← the original ucr_4/8/16.sh + Windows equivalents
├── datasets/UCR/             ← ArrowHead · GunPoint · Coffee · ECG200
└── results/                  ← summary.md · forecasting.md · loss_curves.png
```

---

## 🔬 On reproducibility

Seed 42 is set for `random`, `numpy` and `torch` before anything else runs, and
each grid cell is a **fresh subprocess** — so repeated runs on the same machine
are *bit-identical* (verified: max elementwise difference `0.0e+00`).

Across machines they won't be. Convolution kernel selection, thread count and
CPU-vs-GPU all perturb floating-point accumulation, and with test splits of
28–175 items one flipped prediction moves accuracy by 0.6–3.6 points. Hence the
±0.05 tolerance. A cell drifting by more than two or three test items is a real
discrepancy, not noise.

<details>
<summary><b>🐛 A bug this harness caught</b></summary>

`StandardScaler.inverse_transform` **crashes** on the 4-D
`(instance, sample, horizon, feature)` prediction tensor in scikit-learn ≥ 1.1 —
older versions broadcast silently, which is why reference implementations get
away with it. Replaced with an explicit affine broadcast in
[`tasks/forecasting.py`](tasks/forecasting.py), verified identical to sklearn in
2-D and round-tripping to `7e-15` in 4-D.

It only surfaced once real ETT data was in place. Structural checks alone would
never have found it.

</details>

---

## 🤖 AutoTS2Vec — the self-configuring layer

Beyond replication: hand it *any* time series and it profiles the data,
derives its own configuration, trains without labels, and routes to the right
downstream task.

<img src="assets/autopipeline.svg" alt="AutoTS2Vec pipeline: profile, configure with reasons, train unsupervised, route to classification, forecasting, anomaly detection or raw representations" width="100%">

```bash
python automl.py --ucr ECG200
python automl.py --csv mydata.csv --label-col 0
python automl.py --npz mydata.npz
```

```
── Dataset profile ──────────────────────────────────────────────────
shape          100 x 96 x 1  (9,600 values)
task           classification, 2 classes, balance 0.45, smallest class 31
quality        missing 0.0%, pre-normalized
note           class imbalance 0.45 - accuracy alone will be misleading

── Derived configuration ────────────────────────────────────────────
  depth      4    receptive field 125 >= series length 96 (paper uses 10 -> 8189)
  batch_size 8    100 instances -> enough batches while retaining negatives
  n_iters    200  paper rule on dataset size (9,600 values)
```

**Every decision carries its reason**, so the configuration is auditable rather
than magic. Nothing consults labels or the test split.

| Component | What it does |
|:--|:--|
| `autots2vec/profiler.py` | Label-free statistics: length, coupling, periodicity, trend, noise, missingness, imbalance |
| `autots2vec/config.py` | Profile → configuration, with a written justification per decision |
| `autots2vec/metrics.py` | Alignment, uniformity, dispersion, effective rank — judges representation quality **with no labels** |
| `autots2vec/zoo.py` | Profile-indexed encoder library; transfers the most similar cached encoder to a new dataset |
| `tasks/anomaly.py` | Paper Sec. 3.3, Eq. 4 — masked-vs-unmasked representation distance |

### Dataset coverage

17 datasets, 3 to 7,200 instances, 24 to 2,844 timesteps, 1 to 24 variables:

```bash
python scan_datasets.py --md results/dataset_scan.md
```

**17/18 configuration branches are exercised by real data.** The one gap is
informative rather than a defect: depth 10 is never selected, because depth 9
already gives a receptive field of 4093 — larger than any series in the UCR
archive. *The paper's fixed depth of 10 is over-provisioned for every dataset
it was evaluated on.*

### 📉 Honest ablation

<img src="assets/ablation.svg" alt="The extensions do not beat the paper baseline: paper 0.9424, auto 0.9379, auto+all 0.9364. Variable attention won on one of three real multivariate datasets." width="100%">

7 real datasets × 3 seeds ([`results/ablation.json`](results/ablation.json)):

| Variant | Mean accuracy | Params | Time |
|:--|:--:|:--:|:--:|
| `paper` | **0.9424** | 637,248 | 24.6s |
| `auto` | 0.9379 | 436,784 | 13.6s |
| `auto+all` | 0.9364 | 436,784 | 13.5s |

**The architectural extensions do not beat the paper baseline, so they ship
disabled.** Variable attention helped on exactly one of three real multivariate
datasets:

| Dataset | Variables | paper | auto | auto+all |
|:--|:--:|:--:|:--:|:--:|
| BasicMotions | 6 | 0.9833 | 0.9750 | **1.0000** |
| NATOPS | 24 | 0.9148 | **0.9444** | 0.9037 |
| ArticularyWordRecognition | 9 | 0.9833 | **0.9856** | 0.9778 |

One win in three is not a result. Enable them explicitly with
`--extensions` if you want to experiment; the default follows the evidence.

What auto-configuration *does* buy is **parity at ~30% fewer parameters and
~45% less compute** — the −0.005 accuracy difference is inside seed noise.

<details>
<summary><b>Two bugs this benchmark caught</b></summary>

**Phantom seasonality.** The profiler reported "period 2" for all 15 datasets.
Taking the argmax of the autocorrelation always returns the smallest lag,
because any smooth series is self-similar at lag 2 — that is smoothness, not
seasonality. Fixed with the first-zero-crossing method; now recovers 7, 24 and
32 exactly and returns `None` for random walks and white noise.

**NaN poisoning via `torch.std`.** `torch.std` defaults to *unbiased* (÷ n−1),
which is NaN for a single element. Random cropping routinely produces length-2
crops whose lag-1 slice has exactly one element, so variable attention silently
filled the encoder with NaNs. Only surfaced on real multivariate data; unit
tests with T=30 never hit it. Both now have regression guards.

</details>

## 🏁 Conclusion

> The primary innovation of this project is proving that we can learn an
> effective time series representation **once, unsupervised**, and reuse it for
> multiple downstream applications.

- **🔮 Forecasting & Anomaly Detection** — use the fine-grained,
  *timestamp-level* representations to build accurate prediction and outlier
  detection systems, rather than a single coarse vector per series.

- **🌍 Domain Transfer** — apply the frozen encoder immediately to novel,
  unlabeled datasets (finance, industrial IoT) for strong baseline performance
  **without costly manual labeling**.

- **🧬 Multivariate Deep Dive** — extend the architecture to explicitly address
  the *inter-variable* gaps in the literature, particularly for complex,
  multi-dimensional sensor data.

And the replication itself bears this out: one unsupervised encoder per dataset,
never fine-tuned, reproduced **9/9 of our classification results** and matched
**the paper's own published forecasting table** — from the same frozen weights.

### 🔭 Gaps we'd chase next

| Gap | Why it matters |
|:--|:--|
| **Inter-variable relationships** | TS2Vec models context along the time axis `T`, but is far less explicit about how variables in the `F` dimension influence each other. How does heart rate condition blood pressure *while being encoded*? |
| **Irregular sampling & large gaps** | The method assumes roughly evenly sampled series. Its masking is rudimentary for genuinely irregular data — explicit time-embeddings are the obvious next step. |
| **Easy negatives** | Every other timestamp in the batch is a negative. But time series are *locally smooth*, so many negatives are trivially easy, and learning from easy negatives is weak signal. |

---

<div align="center">

**Paper** · [arXiv:2106.10466](https://arxiv.org/abs/2106.10466) — Yue et al., AAAI 2022
**Original implementation** · [yuezhihan/ts2vec](https://github.com/yuezhihan/ts2vec)

*Datasets from the [UCR Time Series Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) and [ETDataset](https://github.com/zhouhaoyi/ETDataset), credited to their original authors.*

</div>
