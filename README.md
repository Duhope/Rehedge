# ReHedge: Replay-Enhanced Hedge for Active Learning Under Audited Annotation Budgets on Imbalanced Drifting Streams

Official PyTorch implementation, benchmark data streams, and evaluation scripts for **ReHedge**, an online active learning system that couples multi-depth Hedge prediction, bounded class-balanced SMOTE replay, candidate-level inverse-propensity class-composition tracking, prior-safe candidate generation, and one-label-tight token-gated budget settlement within a strict prequential loop.

## Repository Structure

```text
.
├── main_al.py                          # Core ReHedge implementation & ablation configurations
├── configs/
│   ├── protocol.py                     # 14-stream benchmark mapping, budgets, seeds & fixed hyperparameters
│   └── matched_cost_targets.csv        # Target annotation allocations for matched-cost control runs (Table 2)
├── datasets/                           # Temporally ordered binary stream CSVs & SHA-256 manifest
│   └── dataset_manifest.csv
├── scripts/
│   ├── run_experiments.py              # Unified parallel runner for all ReHedge experiments in paper & appendix
│   └── statistical_tests_and_tables.py # Paired Wilcoxon + Holm correction, Friedman tests & paper summary tables
├── baselines/                          # Strict-protocol adapters for BOS, DBAL & Awesome-OL (pinned commits/SHA-256)
├── LICENSE                             # MIT License
├── requirements.txt
└── environment.yml
```

## Installation

```bash
pip install -r requirements.txt
```

Or via Conda:

```bash
conda env create -f environment.yml
conda activate rehedge
```

## Strict Prequential Protocol & Fixed Configuration

- **Causal order**: At each step $t$, pre-query class probabilities $p_t(c)$ and prediction $\hat{y}_t$ are recorded *before* making the query decision $Q_t \in \{0, 1\}$. A label $y_t$ is revealed and used for model adaptation only when $Q_t = 1$.
- **Charged initialization**: $n_{\mathrm{init}} = 20$ warm-start items, predicted prequentially before reveal and charged to the total budget $K = \lfloor BT \rfloor$.
- **One-label-tight settlement**: Token-gated settlement guarantees terminal spending $N_T \in \{K - 1, K\}$ on every sample path (`scripts/run_experiments.py` automatically verifies this invariant after every batch).
- **Fixed hyperparameters** (shared across all 14 streams and all budgets): $H = 20$ hidden layers of width $128$ with ReLU activations, heads attached from depth $d_0 = 1$ ($J = 20$), $\beta = 0.99$, $\gamma = 0.5$, $s = 0.2$, per-class FIFO buffer capacity $w = 10$, replay cap $m = 3$, AdamW learning rate $10^{-3}$ (weight decay $0.01$, gradient $\ell_2$-norm clipping at $5.0$), and causal standardization window of $100$ items.

## Data Streams

`datasets/` ships all **14 benchmark streams** (`6` fixed synthetic realizations + `8` real-world binary streams) evaluated in the main paper and appendix, together with the **2 controlled diagnostic streams** (`prior_shift_ag.csv` and `near_balanced_sine.csv`) used for trajectory analysis in Appendix Figure 1. Exact sample counts, feature dimensions, imbalance ratios (IR), and SHA-256 checksums are recorded in `datasets/dataset_manifest.csv`:

| Paper Stream        | CSV File (`datasets/`) |  Items | Features |    IR | Type      |
| :------------------ | :--------------------- | -----: | -------: | ----: | :-------- |
| `AGGradual`         | `aggradual.csv`        |  5,000 |        9 |  9.00 | Synthetic |
| `AGSudden`          | `agsudden.csv`         |  5,000 |        9 |  9.00 | Synthetic |
| `SineGradual`       | `sine_g.csv`           |  4,870 |        4 | 10.20 | Synthetic |
| `SineSudden`        | `sine_s.csv`           |  4,871 |        4 | 10.82 | Synthetic |
| `RandomTreeGradual` | `rt_gradual.csv`       |  5,000 |       20 | 10.36 | Synthetic |
| `RandomTreeSudden`  | `rt_sudden.csv`        |  5,000 |       20 |  8.94 | Synthetic |
| `Ozone`             | `ozone.csv`            |  2,533 |       72 | 14.83 | Real      |
| `GMSC`              | `gmsc5k.csv`           |  5,000 |       10 | 15.39 | Real      |
| `PAKDD`             | `pakdd5k.csv`          |  5,055 |       35 |  3.94 | Real      |
| `Weather`           | `weather.csv`          | 18,159 |        8 |  2.19 | Real      |
| `Spam`              | `spam.csv`             |  6,213 |      499 |  2.00 | Real      |
| `Phishing`          | `phishing.csv`         | 11,055 |       46 |  1.26 | Real      |
| `Electricity`       | `elec.csv`             | 45,312 |        6 |  1.36 | Real      |
| `LUData`            | `ludata.csv`           |  1,901 |       31 |  1.06 | Real      |

## Reproducing Paper Experiments

All generated outputs default to `./results/` (excluded via `.gitignore`).

### 1. Quick Smoke Test (~10 seconds)

```bash
python scripts/run_experiments.py --suite main --datasets AGGradual,LUData --budgets 0.10 --seeds 0 --max_rows 400 --workers 2
```

### 2. Main & Restrictive-Budget Evaluation (Main Table 1, Figure 2, Appendix Tables 3–4)

Runs all 14 streams $\times$ 4 budgets (`3%, 5%, 10%, 20%`) $\times$ 5 seeds (`0..4`) = 280 runs:

```bash
python scripts/run_experiments.py --suite main --workers 8 --device cpu
```

### 3. Matched-Cost Control at Nominal 10% (Main Table 2)

Runs ReHedge matched to BOS and DBAL per run and to MTSGABL's 14-stream mean realized rate (`0.62%`):

```bash
python scripts/run_experiments.py --suite matched_cost --workers 8 --device cpu
```

### 4. Component, Replay, and Joint $2\times 2$ Ablations (Figure 3, Appendix Tables 5–7, Appendix Figure 1)

```bash
# Acquisition component & policy ablations (Figure 3a & Appendix Table 5)
python scripts/run_experiments.py --suite acquisition_ablation --workers 8 --device cpu

# Controlled trajectory diagnostics (Appendix Figure 1 & Section F.1)
python scripts/run_experiments.py --suite diagnostics --device cpu

# Shared purchase-sequence learner & fixed-uniform ablations (Figure 3b & Appendix Table 6)
python scripts/run_experiments.py --suite learner_ablation --workers 8 --device cpu

# End-to-end 2x2 Acquisition x Learner factorial ablation (Appendix Table 7)
python scripts/run_experiments.py --suite joint_ablation --workers 8 --device cpu
```

### 5. Full One-Click Reproduction & Direct Single-Stream CLI

```bash
# Run all paper & appendix ReHedge suites sequentially in one command:
python scripts/run_experiments.py --suite all --workers 8 --device cpu

# Or invoke main_al.py directly on any stream in datasets/:
python main_al.py --variant acq_full --datasets ludata --budgets 0.10 --seeds 0-4 --init_labels 20 --total_budget_includes_init --metrics_stride 100 --no_prediction_log --no_batch_timing --device cpu --output_dir results/single_run
```

### 6. Statistical Significance Tests & Summary Tables

After running experiments (and optionally external baselines via `baselines/`), generate stream-level means, average ranks, Friedman tests, and Holm-corrected two-sided Wilcoxon signed-rank tests (`n = 14` streams):

```bash
python scripts/statistical_tests_and_tables.py --results_dir results
```

## License

First-party code, configurations, and protocol adapters in this repository are released under the [MIT License](LICENSE). External baseline repositories (`DBAL` commit `1066823`, `BOS` commit `8e9a3d0`, and `Awesome-OL`) remain under their upstream GNU GPL v3.0 licenses and are fetched separately via `baselines/` (see `baselines/README.md`).
