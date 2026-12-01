# causal-change-points

**Learning causal representations from interventions in multivariate time series: change points as interventions.**

![Demo: data and scores](docs/demo_overview.png)

When a multivariate time series changes behaviour, the change is often an *intervention* on one hidden cause.
This project asks: if we treat each change point as an intervention, can a representation learner recover the
hidden causal variables, and tell which one was intervened on?

It builds on two lines of work:

- **Change-point detection with contrastive encoders** (my MSc thesis, and the open-source toolkit
  [explainable-change-detection](https://github.com/jony-coder/explainable-change-detection)), where an encoder learns to
  separate data from before and after a change.
- **Causal representation learning from interventions**, in particular Buchholz et al. (2023),
  *Learning Linear Causal Representations from Interventions under General Nonlinear Mixing*, where a contrastive
  classifier that separates observational from interventional data recovers the latent causal variables.

## Setup

1. **Latents.** `d` hidden variables follow a linear Gaussian structural causal model over a random DAG.
2. **Mixing.** Observations are `x = f(z) + noise`, where `f` is a random injective neural network (`d` → `D` channels).
3. **Time series.** An observational segment, then segments that each start at a change point where one latent
   is intervened on (a *perfect* intervention: its parents are cut and its mean and variance change).
4. **Ground truth** (latents, intervention targets, change points) is kept for scoring.

## Methods

| Method | Idea |
|---|---|
| `pca` | Linear baseline. |
| `tcl` | Time-contrastive learning (Hyvärinen & Morioka, 2016): classify which environment a sample came from. |
| `interventional` | Buchholz-style: one observational-vs-interventional classifier per environment, with log-odds of the single-node form a linear Gaussian SCM implies, `-(h_k-η)²/2τ² + (h_k - v_k·h)²/2σ_k² + log(σ_k/τ)`. The target `k` of each environment is learned. |

Everything is plain NumPy with hand-written backpropagation (gradients are checked against finite differences in the tests).
The interventional learner also uses two small regularisers on the learned targets (spread targets over all latents, prefer one
target per environment) and a cosine learning-rate decay.

## Metrics

- **MCC**: mean absolute correlation between true and learned latents after the best one-to-one matching
  (1.0 = identified up to permutation and scaling).
- **R²**: how well a *linear* map of the learned representation predicts the true latents
  (high R² but low MCC = recovered only up to mixing).
- **Target accuracy**: share of interventions whose target latent shows the largest shift in the learned representation.

## Stress tests

What happens when the identifiability assumptions break:

| Setting | Assumption broken |
|---|---|
| two targets per intervention | single-node interventions |
| one latent never intervened | every latent is intervened on |
| nonlinear causal mechanisms | linear SCM |
| soft interventions | perfect interventions |
| autocorrelated noise (AR 0.9) | i.i.d. samples within a segment |

## Usage

```bash
pip install -e ".[dev]"
pytest -q
python scripts/run_benchmark.py --seeds 1 --quick
python scripts/run_benchmark.py --seeds 3
```

`pytest` runs 14 tests in under 5 s. The `--quick` run is a smoke test (about 1 min). The full benchmark
(6 settings × 3 seeds × 3 methods) takes about 15 minutes on a MacBook Air CPU and writes `results/summary.md`.

### Interactive demo

```bash
pip install streamlit
streamlit run app.py
```

Pick a setting, seed and number of training steps, then compare the methods. The app shows the time series with its
change points and interventions, the true causal graph, the scores, and a heatmap of true vs. learned variables.

## Results

Full benchmark: 3 seeds, d = 4 latents, D = 20 channels, 2 interventions per latent, 2,000 samples per segment.
Mean ± std over seeds.

| Setting | Model | MCC | R² | Target accuracy |
|---|---|---|---|---|
| default (assumptions hold) | pca | 0.66 ± 0.03 | 0.79 ± 0.04 | 0.83 ± 0.12 |
| default (assumptions hold) | tcl | 0.67 ± 0.05 | 0.80 ± 0.06 | 0.50 ± 0.18 |
| default (assumptions hold) | interventional | **0.82 ± 0.09** | **0.82 ± 0.07** | 0.71 ± 0.26 |
| two targets per intervention | pca | 0.69 ± 0.04 | 0.80 ± 0.06 | 0.67 ± 0.21 |
| two targets per intervention | tcl | 0.67 ± 0.06 | 0.74 ± 0.06 | 0.71 ± 0.21 |
| two targets per intervention | interventional | 0.67 ± 0.09 | 0.70 ± 0.07 | 0.58 ± 0.21 |
| one latent never intervened | pca | 0.64 ± 0.04 | 0.80 ± 0.06 | 0.78 ± 0.16 |
| one latent never intervened | tcl | 0.67 ± 0.09 | 0.77 ± 0.07 | 0.72 ± 0.21 |
| one latent never intervened | interventional | 0.72 ± 0.04 | 0.78 ± 0.10 | 0.61 ± 0.21 |
| nonlinear causal mechanisms | pca | 0.64 ± 0.04 | 0.79 ± 0.04 | 0.75 ± 0.18 |
| nonlinear causal mechanisms | tcl | 0.74 ± 0.04 | 0.84 ± 0.03 | 0.75 ± 0.20 |
| nonlinear causal mechanisms | interventional | **0.80 ± 0.12** | 0.83 ± 0.06 | **0.88 ± 0.10** |
| soft interventions | pca | 0.65 ± 0.03 | 0.80 ± 0.04 | 0.83 ± 0.12 |
| soft interventions | tcl | 0.71 ± 0.08 | 0.79 ± 0.06 | 0.83 ± 0.12 |
| soft interventions | interventional | **0.77 ± 0.05** | **0.86 ± 0.03** | 0.83 ± 0.12 |
| autocorrelated noise (AR 0.9) | pca | 0.66 ± 0.03 | 0.79 ± 0.04 | 0.75 ± 0.18 |
| autocorrelated noise (AR 0.9) | tcl | 0.67 ± 0.02 | 0.77 ± 0.07 | 0.50 ± 0.27 |
| autocorrelated noise (AR 0.9) | interventional | 0.72 ± 0.12 | 0.81 ± 0.02 | 0.62 ± 0.31 |

### Example run (default setting, seed 1, 10,000 steps)

![True vs. learned variables](docs/demo_heatmaps.png)

On this run the interventional learner reaches MCC 0.95 and names the intervened latent correctly in every
environment, while PCA and TCL stay at about 0.66. Each heatmap cell is the absolute correlation between a true latent
(row) and a learned coordinate (column), after matching. The interventional learner shows a bright diagonal; PCA and TCL
spread each latent over several coordinates. Its remaining off-diagonal values (z0 with learned 3, z3 with learned 0,
z1 with learned 2, z2 with learned 1) follow the true causal edges z0 → z3 and z1 → z2: those latents are correlated
in the data itself, so a correct representation also shows them. Seed 1 is the best of the three seeds; the average
across seeds is 0.82 ± 0.09.

### Findings

- **When the assumptions hold, the interventional learner recovers the latents best:** MCC 0.82 vs. 0.66–0.67 for PCA and TCL.
- **Its advantage disappears when an intervention hits two latents at once** (MCC 0.67, level with the baselines), as the
  single-node identifiability theory predicts.
- **It stays fairly strong under nonlinear causal mechanisms** (MCC 0.80), a case the linear theory does not cover.
- **Missing interventions and autocorrelated noise reduce recovery** (MCC 0.72 in both).
- **Target accuracy is not a reliable signal yet.** It varies strongly across seeds, and in the default setting PCA scores
  higher (0.83) than the interventional learner (0.71), even though PCA recovers the latents worse. Large mean shifts are
  visible even in a mixed representation, so this metric rewards finding *a* shifted direction rather than the right latent.

## Limitations and next steps

- Change points are given (oracle segmentation). Next: detect them with
  [explainable-change-detection](https://github.com/jony-coder/explainable-change-detection) and measure how detection errors propagate.
- Synthetic data only; small `d` (default 4).
- Recovery varies between random initialisations (std up to 0.12 MCC). Next: more seeds, restarts, and longer training.
- Target accuracy needs a stricter definition (for example, require the shift to be concentrated in one coordinate).

## License

MIT