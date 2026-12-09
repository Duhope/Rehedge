"""Canonical experimental protocol constants for ReHedge."""

from __future__ import annotations

# 14 temporally ordered binary streams evaluated in the paper:
# (Paper display name, dataset CSV stem in ./datasets/)
BENCHMARK_STREAMS_14: list[tuple[str, str]] = [
    ("AGGradual", "aggradual"),
    ("AGSudden", "agsudden"),
    ("SineGradual", "sine_g"),
    ("SineSudden", "sine_s"),
    ("RandomTreeGradual", "rt_gradual"),
    ("RandomTreeSudden", "rt_sudden"),
    ("Ozone", "ozone"),
    ("GMSC", "gmsc5k"),
    ("PAKDD", "pakdd5k"),
    ("Weather", "weather"),
    ("Spam", "spam"),
    ("Phishing", "phishing"),
    ("Electricity", "elec"),
    ("LUData", "ludata"),
]

# Controlled mechanism streams for single-seed trajectory diagnostics (Appendix Figure 1)
DIAGNOSTIC_STREAMS_2: list[str] = [
    "prior_shift_ag",
    "near_balanced_sine",
]

MAIN_BUDGETS: list[float] = [0.03, 0.05, 0.10, 0.20]
ABLATION_BUDGET: float = 0.10
SEEDS: list[int] = [0, 1, 2, 3, 4]

# Fixed ReHedge hyperparameters shared across all streams and budgets (Appendix C.2)
FIXED_HYPERPARAMETERS: dict[str, object] = {
    "init_labels": 20,
    "total_budget_includes_init": True,
    "hidden_layers": 20,
    "hidden_size": 128,
    "attach_from": 1,
    "beta": 0.99,
    "penalty_gamma": 0.5,
    "smoothing_s": 0.2,
    "window_size": 10,
    "smote_n": 3,
    "lr": 1e-3,
}

ACQUISITION_ABLATION_VARIANTS: list[tuple[str, str]] = [
    ("acq_full", "Full ReHedge acquisition"),
    ("acq_no_ipw", "Without IPW"),
    ("acq_no_balanced_utility", "Without class-balanced utility"),
    ("acq_no_prior_safe", "Without prior-safe exploration"),
    ("acq_random_tokens", "Random + tokens"),
    ("acq_uncertainty_tokens", "Uncertainty + tokens"),
]

LEARNER_ABLATION_PROFILES: list[tuple[str, str]] = [
    ("plain_single", "Single-head MLP"),
    ("multihead_hedge", "Multi-depth Hedge"),
    ("hedge_balanced_replay", "Hedge + replay"),
    ("hedge_minority_penalty", "Hedge + penalty"),
    ("fixed_uniform_heads", "Fixed-uniform heads"),
    ("full", "Full ReHedge learner"),
]
