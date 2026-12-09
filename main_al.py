# Paper-to-Code Reference Map:
#   - Strict causal prequential loop : active_prequential() (Appendix Alg. 1, lines 4-42)
#   - Charged init & active rate b   : Main Paper Eq. (1); Appendix Alg. 1, line 1
#   - Candidate-level IPW tracking   : Main Paper Eq. (2) & Prop. 1; Appendix Alg. 1, lines 11, 29-34
#   - Class-balanced risk utility U_t: compute_balanced_query_scores(), Main Paper Eq. (3); Appendix Alg. 1, lines 11-12
#   - Prior-safe candidate rho_t, Z_t: Main Paper Eq. (4); Appendix Alg. 1, lines 12-13
#   - Token-gated budget settlement  : Main Paper Eq. (5) & Prop. 2; Appendix Alg. 1, lines 8-14
#   - Multi-depth Hedge prediction   : HedgeMLPWithHeadRebirth.forward(), Main Paper Eq. (6); Appendix Alg. 1, line 6
#   - Class-balanced SMOTE replay    : smote_pair() & training_step(), Main Paper Eq. (7); Appendix Alg. 1, lines 21-26
#   - Minority-sensitive Hedge update: _update_alpha() & _normalize_alpha(), Main Paper Eq. (8); Appendix Alg. 1, lines 24, 27

import argparse
import math
import os
import random
import time
from collections import deque
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


TOKEN_GATE_EPS = 1e-9


BENCHMARK_DATASETS = [
    "aggradual",
    "agsudden",
    "sine_g",
    "sine_s",
    "rt_gradual",
    "rt_sudden",
    "ozone",
    "gmsc5k",
    "pakdd5k",
    "weather",
    "spam",
    "phishing",
    "elec",
    "ludata",
]

DATASETS = BENCHMARK_DATASETS + [
    "prior_shift_ag",
    "near_balanced_sine",
]

VARIANTS = [
    "rehedge",
    "learner_no_minpen",
    "learner_no_smote",
    "learner_no_la",
    "learner_single_head",
    "learner_plain_hedge",
    "learner_plain_single",
    "hbp",
    "no_minority_penalty",
    "no_risk_query",
    "no_logit_adjust",
    "no_smote",
    "random_query",
    "oracle_query",
    "oracle_greedy_query",
    "uncertainty_query",
    "variable_uncertainty_query",
    "randomized_variable_uncertainty_query",
    "balanced_bayes_query",
    "balanced_uncertainty_query",
    "balanced_gradient_query",
    "balanced_stochastic_query",
    "minority_miss_stochastic_query",
    "balanced_loss_stochastic_query",
    "prior_safe_stochastic_query",
    "ipw_prior_safe_query",
    "ipw_chi_safe_query",
    "ipw_balanced_loss_query",
    "budget_floor_query",
    "neff_safe_query",
    "cap_safe_query",
    # Task-C names are deliberately separate from historical query variants.
    # They share the current ReHedge learner and differ only in acquisition.
    "acq_full",
    "acq_no_ipw",
    "acq_no_ipw_no_prior_safe",
    "acq_no_balanced_utility",
    "acq_no_prior_safe",
    "acq_random_tokens",
    "acq_uncertainty_tokens",
]

# D/E ablations compose a fixed acquisition policy with a learner profile.
# ``native`` preserves the historical single-variant CLI behavior.
LEARNER_PROFILES = (
    "native",
    "full",
    "fixed_uniform_heads",
    "plain_single",
    "multihead_hedge",
    "hedge_balanced_replay",
    "hedge_minority_penalty",
)


# Appendix C.1 & Appendix Alg. 1, lines 5 & 41: Causal sliding-window feature standardization
class SlidingWindowStandardizer:
    def __init__(self, d: int, window_size: int = 500, eps: float = 1e-8, update_on: str = "seen"):
        assert update_on in ("seen", "labeled")
        self.buf = deque(maxlen=window_size)
        self._mu = None
        self._sg = None
        self._dirty = True
        self.d = d
        self.eps = eps
        self.update_on = update_on

    def _recompute(self):
        if len(self.buf) == 0:
            self._mu = np.zeros(self.d, dtype=np.float64)
            self._sg = np.ones(self.d, dtype=np.float64)
        else:
            x = np.vstack(self.buf)
            self._mu = x.mean(axis=0)
            sg = x.std(axis=0)
            sg[sg <= 0] = 1.0
            self._sg = sg + self.eps
        self._dirty = False

    def observe(self, x_np: np.ndarray):
        x = np.atleast_2d(x_np).astype(np.float64)
        for row in x:
            self.buf.append(row)
        self._dirty = True

    def to_torch(self, x_t: torch.Tensor) -> torch.Tensor:
        if self._dirty:
            self._recompute()
        mu = torch.from_numpy(self._mu).to(x_t.device, x_t.dtype)
        sg = torch.from_numpy(self._sg).to(x_t.device, x_t.dtype)
        return (x_t - mu) / sg


class CSVDatasetInMemory:
    def __init__(
        self,
        csv_path: str,
        batch_size: int = 1,
        shuffle: bool = False,
        standardize: bool = False,
        dtype=torch.float32,
        max_rows: Optional[int] = None,
    ):
        dataset_id = Path(csv_path).stem.lower()
        df = pd.read_csv(csv_path, header=None if dataset_id == "mirs" else "infer")
        if max_rows is not None:
            df = df.iloc[: int(max_rows)].copy()

        if ("yoga" in csv_path.lower()) or ("noaa" in csv_path.lower()) or ("ozone" in csv_path.lower()):
            x_df = df.iloc[:, :-1]
            y_raw = df.iloc[:, -1].replace({1: 0, 2: 1, 4: 1})
        else:
            x_df = df.iloc[:, :-1]
            y_raw = df.iloc[:, -1].replace({2: 0, -1: 0, 4: 1})

        num_cols = x_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) == 0:
            raise ValueError("No numeric feature columns were detected.")
        x_df = x_df[num_cols].astype(np.float32)

        # Keep this disabled by default for a faithful streaming protocol.
        if standardize:
            mu = x_df.mean(axis=0)
            sigma = x_df.std(axis=0).replace(0, 1.0)
            x_df = (x_df - mu) / sigma

        if pd.api.types.is_numeric_dtype(y_raw):
            y_orig = y_raw.astype(int).to_numpy()
            classes = sorted(np.unique(y_orig).tolist())
            cls2idx = {c: i for i, c in enumerate(classes)}
            y_enc = np.vectorize(cls2idx.get)(y_orig)
        else:
            y_orig = y_raw.astype(str).to_numpy()
            classes = sorted(y_raw.astype(str).unique().tolist())
            cls2idx = {c: i for i, c in enumerate(classes)}
            y_enc = y_raw.astype(str).map(cls2idx).to_numpy()

        self.classes_ = classes
        self.class_to_idx_ = cls2idx
        self.num_classes = len(np.unique(y_enc))
        self.input_dim = x_df.shape[1]
        self.X = torch.tensor(x_df.to_numpy(), dtype=dtype)
        self.y = torch.tensor(y_enc, dtype=torch.long)
        self.N = self.X.shape[0]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._order = torch.arange(self.N)

    def stream(self, epochs: int = 1, return_index: bool = True):
        for _ in range(epochs):
            if self.shuffle:
                self._order = self._order[torch.randperm(self.N)]
            for i in range(0, self.N, self.batch_size):
                idx = self._order[i : i + self.batch_size]
                if return_index:
                    yield self.X[idx], self.y[idx], idx.clone()
                else:
                    yield self.X[idx], self.y[idx]


class HedgeMLPWithHeadRebirth(nn.Module):
    """Multi-head Hedge learner used by ReHedge."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_sizes: List[int],
        attach_from: int = 1,
        beta: float = 0.99,
        hedge_eta: Optional[float] = None,
        smoothing_s: float = 0.2,
        penalty_gamma: float = 0.5,
        adaptive_hedge: bool = True,
    ):
        super().__init__()
        assert 0 <= attach_from <= len(hidden_sizes)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_sizes = hidden_sizes
        self.L = len(hidden_sizes)
        self.attach_from = attach_from
        self.L_eff = self.L - self.attach_from + 1
        assert self.L_eff >= 1

        layers = []
        prev = input_dim
        for hs in hidden_sizes:
            layers.append(nn.Linear(prev, hs))
            prev = hs
        self.hidden_layers = nn.ModuleList(layers)

        heads = []
        for li in range(self.attach_from, self.L + 1):
            in_dim = hidden_sizes[li - 1] if li > 0 else input_dim
            heads.append(nn.Linear(in_dim, num_classes))
        self.classifiers = nn.ModuleList(heads)

        alpha_init = torch.full((self.L_eff,), 1.0 / self.L_eff)
        self.register_buffer("alpha", alpha_init.clone())
        self.register_buffer("alpha_init", alpha_init.clone())

        self.beta = beta
        self.hedge_eta = float(-math.log(beta) if hedge_eta is None else hedge_eta)
        self.smoothing_s = float(smoothing_s)
        self.penalty_gamma = float(penalty_gamma)
        self.adaptive_hedge = bool(adaptive_hedge)
        self.register_buffer("seen_steps", torch.tensor(0, dtype=torch.long))

    def _live_mask(self) -> torch.Tensor:
        return torch.ones(self.L_eff, dtype=torch.bool, device=self.alpha.device)

    # Main Paper Eq. (8) & Appendix Alg. 1, line 27: Pre-normalization floor s/J and simplex normalization
    @torch.no_grad()
    def _normalize_alpha(self):
        new_alpha = self.alpha.clone()
        min_w = self.smoothing_s / float(self.L_eff)
        for i in range(self.L_eff):
            new_alpha[i] = max(float(new_alpha[i].item()), min_w)
        denom = new_alpha.sum()
        if denom <= 0:
            new_alpha.copy_(self.alpha_init.clone())
        else:
            new_alpha[:] = new_alpha / denom
        self.alpha.copy_(new_alpha)

    def forward(self, x: torch.Tensor, return_head_probs: bool = False):
        logits_list = []
        h = x
        head_offset = 0
        if self.attach_from == 0:
            logits_list.append(self.classifiers[0](h))
            head_offset = 1
        for li, layer in enumerate(self.hidden_layers, start=1):
            h = torch.relu(layer(h))
            if li >= self.attach_from:
                head_idx = head_offset + (li - self.attach_from)
                logits_list.append(self.classifiers[head_idx](h))

        live = self._live_mask()
        alpha = self.alpha.clone()
        alpha[~live] = 0.0
        denom = alpha.sum()
        if denom <= 0:
            alpha = self.alpha_init.to(x.device, x.dtype)
        else:
            alpha = alpha / denom
        alpha = alpha.to(x.device, x.dtype).view(-1, 1, 1)
        # Main Paper Eq. (6) & Appendix Alg. 1, line 6: p_t(c) = sum_{j=1}^J alpha_{t,j} softmax(z_t^(j))(c)
        probs_stack = torch.stack([torch.softmax(z, dim=1) for z in logits_list], dim=0)
        p_mix = (alpha * probs_stack).sum(dim=0)
        if return_head_probs:
            return logits_list, p_mix, probs_stack
        return logits_list, p_mix

    # Main Paper Eq. (8) & Appendix Alg. 1, lines 24 & 27: Bounded pre-update loss l_{t,j} and minority-miss penalty
    @torch.no_grad()
    def _update_alpha(
        self,
        logits_list: List[torch.Tensor],
        y: torch.Tensor,
        minority_cls: Optional[int] = None,
        enable_minority_penalty: bool = True,
    ) -> None:
        if not self.adaptive_hedge:
            self.alpha.copy_(self.alpha_init)
            return
        new_alpha = self.alpha.clone()
        y0 = int(y[0].item()) if y.numel() > 0 else -1
        is_minority_sample = minority_cls is not None and y0 == int(minority_cls)

        for i, logits in enumerate(logits_list):
            probs = torch.softmax(logits.detach(), dim=1)
            p_true = probs.gather(1, y.view(-1, 1)).mean().clamp(0.0, 1.0)
            hedge_loss = 1.0 - float(p_true.item())
            pred_i = int(torch.argmax(logits[0], dim=0).item())
            minority_error = 1.0 if (is_minority_sample and pred_i != y0) else 0.0
            exponent = -self.hedge_eta * hedge_loss
            if enable_minority_penalty:
                exponent -= self.penalty_gamma * minority_error
            new_alpha[i] = new_alpha[i] * math.exp(exponent)

        self.alpha.copy_(new_alpha)
        self._normalize_alpha()

    # Main Paper Eq. (7) & Appendix Alg. 1, lines 24-27: Alpha-weighted replay cross-entropy, AdamW step & grad clip
    def training_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        minority_cls: Optional[int] = None,
        enable_minority_penalty: bool = True,
    ):
        self.train()
        logits_list, _ = self.forward(x)
        live = self._live_mask().to(x.device)
        ce_list = []
        for z in logits_list:
            ce_list.append(F.cross_entropy(z, y, reduction="mean"))
        ce_tensor = torch.stack(ce_list)
        alpha = self.alpha.to(x.device, x.dtype)
        alpha = alpha * live.to(x.dtype)
        denom = alpha.sum().clamp_min(1e-12)
        total_loss = (ce_tensor * alpha).sum() / denom

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        optimizer.step()

        self._update_alpha(
            logits_list,
            y,
            minority_cls=minority_cls,
            enable_minority_penalty=enable_minority_penalty,
        )
        self.seen_steps += 1

        with torch.no_grad():
            _, mix_prob = self.forward(x)
            pred = mix_prob.argmax(dim=1)
            acc = (pred == y).float().mean()
            mix_nll = F.nll_loss((mix_prob + 1e-12).log(), y, reduction="mean")

        return {
            "loss": float(total_loss.detach().cpu()),
            "mix_nll": float(mix_nll.detach().cpu()),
            "acc": float(acc.detach().cpu()),
            "alpha": self.alpha.detach().cpu().tolist(),
        }

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        self.eval()
        _, p_mix = self.forward(x)
        return p_mix.argmax(dim=1), p_mix

    def dormant_indices(self) -> List[int]:
        return []

ReHedgeMLP = HedgeMLPWithHeadRebirth


def make_step_rng(base_seed: int, idx: int, cls: int) -> np.random.Generator:
    ss = np.random.SeedSequence([int(base_seed), int(idx), int(cls)])
    return np.random.default_rng(ss)


# Main Paper Section 'Class-Balanced Replay' & Appendix Alg. 1, line 23: SMOTE interpolation between purchased items
@torch.no_grad()
def smote_pair(xi: torch.Tensor, xj: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, float]:
    lam = float(rng.random())
    return xi + lam * (xj - xi), lam


@torch.no_grad()
def smote_from_indices(pool: List[int], dataset_x: torch.Tensor, device, k: int, rng: np.random.Generator):
    if len(pool) < 2 or k <= 0:
        return [], []
    xs, lams = [], []
    pool_np = np.asarray(pool, dtype=np.int64)
    for _ in range(k):
        if len(pool) == 2:
            i, j = pool_np[0], pool_np[1]
        else:
            i, j = rng.choice(pool_np, size=2, replace=False)
        xi = dataset_x[int(i)].to(device).unsqueeze(0)
        xj = dataset_x[int(j)].to(device).unsqueeze(0)
        x_syn, lam = smote_pair(xi, xj, rng)
        xs.append(x_syn)
        lams.append(lam)
    return xs, lams


@torch.no_grad()
def smote_from_anchor(anchor: torch.Tensor, pool: List[int], dataset_x: torch.Tensor, device, k: int, rng: np.random.Generator):
    if len(pool) < 1 or k <= 0:
        return [], []
    xs, lams = [], []
    pool_np = np.asarray(pool, dtype=np.int64)
    for _ in range(k):
        j = int(rng.choice(pool_np))
        xj = dataset_x[j].to(device).unsqueeze(0)
        x_syn, lam = smote_pair(anchor, xj, rng)
        xs.append(x_syn)
        lams.append(lam)
    return xs, lams


@torch.no_grad()
def backfill_real_from_pool(pool: List[int], dataset_x: torch.Tensor, device, k: int, rng: np.random.Generator):
    if len(pool) == 0 or k <= 0:
        return []
    xs = []
    pool_np = np.asarray(pool, dtype=np.int64)
    for _ in range(k):
        i = int(rng.choice(pool_np))
        xs.append(dataset_x[i].to(device).unsqueeze(0))
    return xs


def safe_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    return float(roc_auc_score(y_true, scores)) if len(set(y_true)) >= 2 else float("nan")


def cumulative_metrics(y_true: Sequence[int], y_pred: Sequence[int], scores: Optional[Sequence[float]] = None) -> Dict[str, float]:
    if len(y_true) == 0:
        return {
            "acc": 0.0,
            "macro_f1": 0.0,
            "minority_f1": 0.0,
            "minority_recall": 0.0,
            "balanced_acc": 0.0,
            "auc": float("nan"),
            "pr_auc": float("nan"),
            "minority_class": 1,
        }
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    counts = np.bincount(yt, minlength=2)
    if counts[0] == counts[1]:
        minority_cls = 1
    else:
        minority_cls = int(np.argmin(counts[:2]))
    acc = float((yt == yp).mean())
    macro_f1 = float(f1_score(yt, yp, average="macro", labels=[0, 1], zero_division=0))
    per_f1 = f1_score(yt, yp, average=None, labels=[0, 1], zero_division=0)
    recalls = []
    for cls in [0, 1]:
        denom = float((yt == cls).sum())
        recalls.append(float(((yt == cls) & (yp == cls)).sum() / denom) if denom > 0 else 0.0)
    auc = safe_auc(y_true, scores) if scores is not None else float("nan")
    if scores is not None and len(np.unique(yt)) >= 2:
        score_arr = np.asarray(scores, dtype=float)
        minority_score = score_arr if minority_cls == 1 else (1.0 - score_arr)
        pr_auc = float(average_precision_score((yt == minority_cls).astype(int), minority_score))
    else:
        pr_auc = float("nan")
    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "minority_f1": float(per_f1[minority_cls]),
        "minority_recall": float(recalls[minority_cls]),
        "balanced_acc": float(np.mean(recalls)),
        "auc": auc,
        "pr_auc": pr_auc,
        "minority_class": minority_cls,
    }


def normalized_entropy(prob: torch.Tensor) -> float:
    p = prob.detach().float().clamp_min(1e-12)
    ent = float(-(p * p.log()).sum().item())
    return float(np.clip(ent / math.log(float(p.numel())), 0.0, 1.0))


def compute_head_disagreement(probs_stack: torch.Tensor, p_mix: torch.Tensor, live_mask: torch.Tensor) -> float:
    live_idx = torch.where(live_mask.detach().cpu())[0].tolist()
    if len(live_idx) <= 1:
        return 0.0
    eps = 1e-12
    mix = p_mix.detach().clamp_min(eps)
    vals = []
    for i in live_idx:
        pi = probs_stack[i, 0, :].detach().clamp_min(eps)
        vals.append(float((pi * (pi.log() - mix.log())).sum().item()))
    js_like = float(np.mean(vals)) if vals else 0.0
    return float(np.clip(js_like / math.log(float(p_mix.numel())), 0.0, 1.0))


def compute_query_scores(
    p_mix: torch.Tensor,
    probs_stack: torch.Tensor,
    live_mask: torch.Tensor,
    minority_cls: Optional[int],
    labeled_counts: Dict[int, int],
    drift_risk: float,
    weights: Tuple[float, float, float, float],
) -> Dict[str, float]:
    p0 = float(p_mix[0].item())
    p1 = float(p_mix[1].item())
    uncertainty = normalized_entropy(p_mix)
    disagreement = compute_head_disagreement(probs_stack, p_mix, live_mask)
    total_lab = max(labeled_counts.get(0, 0) + labeled_counts.get(1, 0), 1)
    if minority_cls is None:
        minority_value = 0.0
    else:
        prior_min = labeled_counts.get(minority_cls, 0) / float(total_lab)
        p_min = p1 if minority_cls == 1 else p0
        minority_value = float(np.clip(2.0 * (1.0 - prior_min) * p_min, 0.0, 1.0))
    drift = float(np.clip(drift_risk, 0.0, 1.0))
    w_u, w_d, w_m, w_r = weights
    denom = max(w_u + w_d + w_m + w_r, 1e-12)
    query_score = (w_u * uncertainty + w_d * disagreement + w_m * minority_value + w_r * drift) / denom
    return {
        "query_score": float(np.clip(query_score, 0.0, 1.0)),
        "uncertainty_score": float(np.clip(uncertainty, 0.0, 1.0)),
        "disagreement_score": float(np.clip(disagreement, 0.0, 1.0)),
        "minority_value_score": float(np.clip(minority_value, 0.0, 1.0)),
        "drift_risk_score": drift,
    }


# Main Paper Eqs. (2)-(3) & Appendix Alg. 1, lines 11-12: Tracked composition hat{pi}_{t,c}, rarity weights w_{t,c}, utility U_t
def compute_balanced_query_scores(
    p_mix: torch.Tensor,
    prior_mass: torch.Tensor,
) -> Dict[str, float]:
    """Parameter-free utilities derived from class-balanced predictive risk."""
    priors = prior_mass.to(device=p_mix.device, dtype=p_mix.dtype)
    priors = priors / priors.sum().clamp_min(1e-12)
    probs = p_mix.detach().clamp_min(1e-12)
    balanced_mass = probs / priors.clamp_min(1e-12)
    pred_idx = int(torch.argmax(p_mix).item())
    denom = balanced_mass.sum().clamp_min(1e-12)
    balanced_posterior = balanced_mass / denom

    conditional_error = 1.0 - balanced_posterior[pred_idx]
    bayes_risk = 1.0 - balanced_posterior.max()

    rarity_weights = priors.min() / priors.clamp_min(1e-12)
    expected_importance = (probs * rarity_weights).sum()
    balanced_uncertainty = normalized_entropy(probs) * float(expected_importance.item())
    balanced_loss = torch.sum(probs * rarity_weights) - probs[pred_idx] * rarity_weights[pred_idx]

    grad_score = torch.zeros((), dtype=probs.dtype, device=probs.device)
    for cls in range(int(probs.numel())):
        target = torch.zeros_like(probs)
        target[cls] = 1.0
        normalized_grad_sq = 0.5 * torch.sum((probs - target) ** 2)
        grad_score = grad_score + probs[cls] * (rarity_weights[cls] ** 2) * normalized_grad_sq

    return {
        "balanced_risk_score": float(conditional_error.clamp(0.0, 1.0).item()),
        "balanced_bayes_score": float(bayes_risk.clamp(0.0, 1.0).item()),
        "balanced_uncertainty_score": float(np.clip(balanced_uncertainty, 0.0, 1.0)),
        "balanced_gradient_score": float(grad_score.clamp(0.0, 1.0).item()),
        "balanced_loss_score": float(balanced_loss.clamp(0.0, 1.0).item()),
        "prior_hat_0": float(priors[0].item()),
        "prior_hat_1": float(priors[1].item()),
    }


def compute_balanced_conditional_risk(
    p_mix: torch.Tensor,
    prior_mass: torch.Tensor,
) -> Tuple[float, Tuple[float, float]]:
    """Compatibility wrapper for the original balanced-risk candidate."""
    scores = compute_balanced_query_scores(p_mix, prior_mass)
    return scores["balanced_risk_score"], (scores["prior_hat_0"], scores["prior_hat_1"])


class OnlineBudgetQuantile:
    """Parameter-free stochastic quantile tracker for a target query rate."""

    def __init__(self, target_rate: float):
        if not 0.0 < float(target_rate) <= 1.0:
            raise ValueError("target_rate must be in (0, 1].")
        self.target_rate = float(target_rate)
        self.threshold: Optional[float] = None
        self.steps = 0

    def observe(self, score: float) -> Tuple[bool, float]:
        score = float(np.clip(score, 0.0, 1.0))
        if self.threshold is None:
            self.threshold = score
        threshold_used = float(self.threshold)
        candidate = score >= threshold_used
        self.steps += 1
        step_size = 1.0 / math.sqrt(float(self.steps))
        exceedance_error = float(candidate) - self.target_rate
        self.threshold = float(threshold_used + step_size * exceedance_error)
        return candidate, threshold_used


class VariableUncertaintyThreshold:
    """Canonical stream-AL threshold update from Zliobaite et al. (2014)."""

    def __init__(self, step: float = 0.01, randomization_std: Optional[float] = None):
        if not 0.0 < float(step) <= 1.0:
            raise ValueError("variable uncertainty step must be in (0, 1].")
        if randomization_std is not None and float(randomization_std) < 0.0:
            raise ValueError("variable uncertainty randomization std must be non-negative.")
        self.step = float(step)
        self.randomization_std = (
            None if randomization_std is None else float(randomization_std)
        )
        self.threshold = 1.0

    def observe(
        self, certainty: float, rng: np.random.Generator
    ) -> Tuple[bool, float, float, float]:
        threshold_before = float(self.threshold)
        multiplier = (
            1.0
            if self.randomization_std is None
            else float(rng.normal(1.0, self.randomization_std))
        )
        randomized_threshold = threshold_before * multiplier
        candidate = float(certainty) < randomized_threshold
        update = 1.0 - self.step if candidate else 1.0 + self.step
        self.threshold = float(np.clip(threshold_before * update, 1e-12, 1e12))
        return candidate, threshold_before, randomized_threshold, multiplier


def parse_range_list(text: str, cast=float) -> List:
    items = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and cast is int:
            a, b = part.split("-", 1)
            items.extend(list(range(int(a), int(b) + 1)))
        else:
            items.append(cast(part))
    return items


def budget_name(budget: float) -> str:
    return f"{budget:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def variant_config(variant: str, hidden_layers: Optional[int] = None) -> Dict[str, object]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    cfg = {
        "query_policy": "balanced_stochastic",
        "query_score": "balanced_loss_score",
        "query_probability_scale": 2.0,
        "query_probability_mode": "prior_safe",
        "prior_update_mode": "ipw",
        "enable_minority_penalty": True,
        "enable_smote": True,
    }
    if variant == "acq_full":
        # Exact current ReHedge acquisition: IPW + balanced utility + prior-safe floor.
        pass
    elif variant == "acq_no_ipw":
        # Labeled observations receive unit mass; unqueried examples do not update the prior.
        cfg["prior_update_mode"] = "count"
    elif variant == "acq_no_ipw_no_prior_safe":
        # Missing cell of the IPW x prior-safe acquisition factorial.
        cfg["prior_update_mode"] = "count"
        cfg["query_probability_mode"] = "scaled_score"
    elif variant == "acq_no_balanced_utility":
        cfg["query_score"] = "least_confidence_score"
    elif variant == "acq_no_prior_safe":
        cfg["query_probability_mode"] = "scaled_score"
    elif variant == "acq_random_tokens":
        cfg["query_policy"] = "random"
    elif variant == "acq_uncertainty_tokens":
        cfg["query_score"] = "least_confidence_score"
        cfg["query_probability_mode"] = "scaled_score"
    elif variant == "learner_no_minpen":
        cfg["penalty_gamma_override"] = 0.0
    elif variant == "learner_no_smote":
        cfg["enable_smote"] = False
    elif variant in ("learner_no_la", "no_logit_adjust"):
        pass
    elif variant == "learner_single_head":
        if hidden_layers is not None:
            cfg["attach_from_override"] = int(hidden_layers)
    elif variant == "learner_plain_hedge":
        cfg["penalty_gamma_override"] = 0.0
        cfg["enable_smote"] = False
    elif variant == "learner_plain_single":
        if hidden_layers is not None:
            cfg["attach_from_override"] = int(hidden_layers)
        cfg["penalty_gamma_override"] = 0.0
        cfg["enable_smote"] = False
    elif variant == "hbp":
        cfg["query_policy"] = "legacy"
        cfg["query_probability_mode"] = "scaled_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "no_minority_penalty":
        cfg["enable_minority_penalty"] = False
    elif variant == "no_risk_query":
        cfg["query_policy"] = "uncertainty_quantile"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "no_smote":
        cfg["enable_smote"] = False
    elif variant == "random_query":
        cfg["query_policy"] = "random"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "oracle_query":
        cfg["query_policy"] = "oracle"
    elif variant == "oracle_greedy_query":
        cfg["query_policy"] = "oracle_greedy"
    elif variant == "uncertainty_query":
        cfg["query_policy"] = "uncertainty_quantile"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "variable_uncertainty_query":
        cfg["query_policy"] = "variable_uncertainty"
        cfg["query_score"] = "least_confidence_score"
        cfg["query_probability_mode"] = "variable_threshold"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "randomized_variable_uncertainty_query":
        cfg["query_policy"] = "randomized_variable_uncertainty"
        cfg["query_score"] = "least_confidence_score"
        cfg["query_probability_mode"] = "randomized_variable_threshold"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "balanced_bayes_query":
        cfg["query_policy"] = "balanced_quantile"
        cfg["query_score"] = "balanced_bayes_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "balanced_uncertainty_query":
        cfg["query_policy"] = "balanced_quantile"
        cfg["query_score"] = "balanced_uncertainty_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "balanced_gradient_query":
        cfg["query_policy"] = "balanced_quantile"
        cfg["query_score"] = "balanced_gradient_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "balanced_stochastic_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_bayes_score"
        cfg["query_probability_scale"] = 2.0
        cfg["query_probability_mode"] = "scaled_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "minority_miss_stochastic_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_risk_score"
        cfg["query_probability_mode"] = "scaled_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "balanced_loss_stochastic_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_loss_score"
        cfg["query_probability_scale"] = 2.0
        cfg["query_probability_mode"] = "scaled_score"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "prior_safe_stochastic_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_loss_score"
        cfg["query_probability_scale"] = 2.0
        cfg["query_probability_mode"] = "prior_safe"
        cfg["prior_update_mode"] = "soft_all"
    elif variant == "ipw_prior_safe_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_loss_score"
        cfg["query_probability_scale"] = 2.0
        cfg["query_probability_mode"] = "prior_safe"
        cfg["prior_update_mode"] = "ipw"
    elif variant == "ipw_chi_safe_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_loss_score"
        cfg["query_probability_scale"] = 2.0
        cfg["query_probability_mode"] = "prior_chi_safe"
        cfg["prior_update_mode"] = "ipw"
    elif variant == "ipw_balanced_loss_query":
        cfg["query_policy"] = "balanced_stochastic"
        cfg["query_score"] = "balanced_loss_score"
        cfg["query_probability_scale"] = 2.0
        cfg["query_probability_mode"] = "scaled_score"
        cfg["prior_update_mode"] = "ipw"
    elif variant == "budget_floor_query":
        cfg["query_probability_mode"] = "budget_floor"
    elif variant == "neff_safe_query":
        cfg["query_probability_mode"] = "prior_neff_safe"
    elif variant == "cap_safe_query":
        cfg["query_probability_mode"] = "prior_cap_safe"
    return cfg


def composed_variant_config(
    acquisition_variant: str,
    learner_profile: str = "native",
    hidden_layers: Optional[int] = None,
) -> Dict[str, object]:
    """Combine an existing acquisition policy with a D/E learner profile."""
    cfg = variant_config(acquisition_variant, hidden_layers=hidden_layers)
    if learner_profile in ("native", "full"):
        return cfg
    if learner_profile == "fixed_uniform_heads":
        cfg["adaptive_hedge_override"] = False
    elif learner_profile == "plain_single":
        if hidden_layers is None:
            raise ValueError("plain_single requires hidden_layers to select the final head.")
        cfg["attach_from_override"] = int(hidden_layers)
        cfg["penalty_gamma_override"] = 0.0
        cfg["enable_smote"] = False
    elif learner_profile == "multihead_hedge":
        cfg["penalty_gamma_override"] = 0.0
        cfg["enable_smote"] = False
    elif learner_profile == "hedge_balanced_replay":
        cfg["penalty_gamma_override"] = 0.0
    elif learner_profile == "hedge_minority_penalty":
        cfg["enable_smote"] = False
    else:
        raise ValueError(f"Unknown learner profile: {learner_profile}. Valid profiles: {LEARNER_PROFILES}")
    return cfg


def active_prequential(
    model: HedgeMLPWithHeadRebirth,
    dataset: CSVDatasetInMemory,
    lr: float = 1e-3,
    device: Optional[str] = None,
    variant: str = "rehedge",
    init_labels: int = 100,
    window_size: int = 10,
    rand_thresh_max: float = 1.0,
    budget_ratio: float = 0.1,
    steps_per_update: int = 1,
    log_predictions: bool = True,
    log_path: str = "al_predictions.csv",
    metrics_path: str = "al_metrics.csv",
    acquisitions_path: str = "al_acquisitions.csv",
    timing_path: str = "al_timing.csv",
    record_batch_time: bool = True,
    batch_timing_path: str = "al_batch_times.csv",
    metrics_stride: int = 1,
    ss_init: float = 0.5,
    ss_floor: float = 0.0,
    ss_ceil: float = 1.0,
    disagree_vote_entropy_thresh: float = 0.5,
    disagree_js_thresh: float = 0.05,
    smote_n: int = 3,
    smote_seed: int = 0,
    smote_enable: Optional[bool] = None,
    token_cap: float = float("inf"),
    query_threshold: float = 0.5,
    query_weights: Tuple[float, float, float, float] = (0.35, 0.25, 0.25, 0.15),
    drift_ema_momentum: float = 0.95,
    variable_uncertainty_step: float = 0.01,
    variable_uncertainty_delta: float = 1.0,
    delta_cap: float = 0.5,
    neff_scale: float = 30.0,
    oracle_reserve_tokens: float = 2.0,
    total_budget_includes_init: bool = False,
    config_override: Optional[Dict[str, object]] = None,
    query_replay_indices: Optional[Iterable[int]] = None,
):
    assert dataset.num_classes == 2, "Current implementation supports binary classification only."
    cfg = dict(config_override) if config_override is not None else variant_config(variant)
    enable_minority_penalty = bool(cfg["enable_minority_penalty"])
    enable_smote = bool(cfg["enable_smote"]) if smote_enable is None else bool(smote_enable)
    query_policy = str(cfg["query_policy"])
    query_score_name = str(cfg["query_score"])
    query_probability_scale = float(cfg["query_probability_scale"])
    query_probability_mode = str(cfg["query_probability_mode"])
    prior_update_mode = str(cfg["prior_update_mode"])

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    use_cuda = isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available()

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = SlidingWindowStandardizer(d=dataset.input_dim, window_size=100, update_on="seen")
    windows = {0: deque(maxlen=window_size), 1: deque(maxlen=window_size)}
    labels_acquired = 0
    tokens = 0.0
    labeled_counts: Dict[int, int] = {0: 0, 1: 0}
    stream_prior_mass = torch.ones(dataset.num_classes, dtype=torch.float32, device=device)
    ss_per_class = {0: ss_init, 1: ss_init}
    drift_risk = 0.0
    requested_init_labels = int(init_labels)
    target_total_labels: Optional[int] = None
    effective_init_labels = min(requested_init_labels, dataset.N)
    active_budget_ratio = float(budget_ratio)
    # Main Paper Eq. (1) & Appendix Alg. 1, line 1: K = floor(B*T), n_0 = min(n_init, K), b = (K - n_0) / (T - n_0)
    if total_budget_includes_init:
        target_total_labels = int(math.floor(float(budget_ratio) * dataset.N + 1e-12))
        target_total_labels = int(np.clip(target_total_labels, 0, dataset.N))
        effective_init_labels = min(effective_init_labels, target_total_labels)
        active_horizon = max(dataset.N - effective_init_labels, 1)
        remaining_labels = max(target_total_labels - effective_init_labels, 0)
        active_budget_ratio = remaining_labels / float(active_horizon)
    replay_index_set: Optional[set[int]] = None
    if query_replay_indices is not None:
        replay_values = [int(value) for value in query_replay_indices]
        replay_index_set = set(replay_values)
        if len(replay_index_set) != len(replay_values):
            raise ValueError("Query replay indices must be unique.")
        invalid_indices = [value for value in replay_index_set if value < 0 or value >= dataset.N]
        if invalid_indices:
            raise ValueError(f"Query replay contains out-of-range row indices: {invalid_indices[:5]}")
        required_init = set(range(effective_init_labels))
        if not required_init.issubset(replay_index_set):
            raise ValueError("Query replay must include every charged initialization index.")
    oracle_true_counts = np.zeros(dataset.num_classes, dtype=np.int64)
    oracle_active_steps = 0
    oracle_gain = float(np.clip(active_budget_ratio / 0.1, 1e-4, 100.0))
    oracle_eta_ctrl = 0.05
    candidate_rate_target = (
        math.sqrt(float(active_budget_ratio))
        if query_policy in ("balanced_quantile", "uncertainty_quantile")
        and active_budget_ratio > 0.0
        else None
    )
    budget_quantile = (
        OnlineBudgetQuantile(candidate_rate_target)
        if candidate_rate_target is not None
        else None
    )
    variable_uncertainty = None
    if query_policy == "variable_uncertainty":
        variable_uncertainty = VariableUncertaintyThreshold(
            step=variable_uncertainty_step,
        )
    elif query_policy == "randomized_variable_uncertainty":
        variable_uncertainty = VariableUncertaintyThreshold(
            step=variable_uncertainty_step,
            randomization_std=variable_uncertainty_delta,
        )

    pred_records, metric_records, acq_records, batch_time_rows = [], [], [], []
    cum_y_true, cum_y_pred, cum_scores = [], [], []
    run_start_wall = time.strftime("%Y-%m-%d %H:%M:%S")
    if use_cuda:
        torch.cuda.synchronize()
    t0 = perf_counter()

    for x_raw, y, idx in dataset.stream(epochs=1, return_index=True):
        batch_t0 = perf_counter() if record_batch_time else None
        in_init = labels_acquired < effective_init_labels
        if not in_init:
            tokens = min(tokens + active_budget_ratio, token_cap)
        y = y.to(device, non_blocking=use_cuda)
        x = scaler.to_torch(x_raw.to(device, non_blocking=use_cuda))

        need_head_diagnostics = query_policy == "legacy" or log_predictions
        with torch.no_grad():
            if need_head_diagnostics:
                logits_list, p_mix_batch, probs_stack = model.forward(x, return_head_probs=True)
            else:
                logits_list, p_mix_batch = model.forward(x)
                probs_stack = None
            p_mix = p_mix_batch[0]
            pred = p_mix_batch.argmax(dim=1)
            pred_np = int(pred.item())
            y_np = int(y.item())
            idx_np = int(idx.item())
            p0 = float(p_mix[0].item())
            p1 = float(p_mix[1].item())

        if need_head_diagnostics:
            live_mask = model._live_mask().detach().cpu()
        else:
            probs_stack = None
            live_mask = None

        total_lab = labeled_counts[0] + labeled_counts[1]
        if total_lab > 0:
            cnts = [labeled_counts[0], labeled_counts[1]]
            minority_cls = int(np.argmin(cnts)) if cnts[0] != cnts[1] else None
            imbalance_rate = min(cnts) / float(total_lab)
        else:
            minority_cls = None
            imbalance_rate = None

        if need_head_diagnostics:
            scores = compute_query_scores(
                p_mix=p_mix,
                probs_stack=probs_stack,
                live_mask=live_mask,
                minority_cls=minority_cls,
                labeled_counts=labeled_counts,
                drift_risk=drift_risk,
                weights=query_weights,
            )
        else:
            total_lab_safe = max(labeled_counts[0] + labeled_counts[1], 1)
            if minority_cls is None:
                minority_value = 0.0
            else:
                prior_min = labeled_counts[minority_cls] / float(total_lab_safe)
                p_min = p1 if minority_cls == 1 else p0
                minority_value = float(np.clip(2.0 * (1.0 - prior_min) * p_min, 0.0, 1.0))
            scores = {
                "query_score": 0.0,
                "uncertainty_score": normalized_entropy(p_mix),
                "disagreement_score": 0.0,
                "minority_value_score": minority_value,
                "drift_risk_score": float(np.clip(drift_risk, 0.0, 1.0)),
            }
        scores.update(compute_balanced_query_scores(p_mix, stream_prior_mass))
        certainty = float(max(p0, p1))
        scores["least_confidence_score"] = float(np.clip(1.0 - certainty, 0.0, 1.0))
        scores["variable_uncertainty_threshold"] = (
            float(variable_uncertainty.threshold)
            if variable_uncertainty is not None
            else None
        )
        scores["randomized_variable_threshold"] = None
        scores["variable_threshold_multiplier"] = None
        if variable_uncertainty is not None:
            scores["query_score"] = scores["least_confidence_score"]

        budget_candidate = False
        query_probability = 0.0
        active_probability = 0.0
        exploration_probability = 0.0
        oracle_tier: Optional[int] = None
        oracle_true_minority: Optional[int] = None
        oracle_spend_rate: Optional[float] = None
        oracle_gain_used: Optional[float] = None
        budget_quantile_threshold: Optional[float] = None
        if budget_quantile is not None:
            if query_policy == "balanced_quantile":
                decision_score = scores[query_score_name]
            else:
                decision_score = scores["uncertainty_score"]
            scores["query_score"] = float(decision_score)
            budget_candidate, budget_quantile_threshold = budget_quantile.observe(decision_score)
        # Main Paper Eq. (4) & Appendix Alg. 1, lines 12-13: a_t = min(1, 2*U_t), delta_t = |hat{pi}_0 - hat{pi}_1|, rho_t, Z_t ~ Bernoulli(rho_t)
        elif query_policy == "balanced_stochastic":
            decision_score = scores[query_score_name]
            scores["query_score"] = float(decision_score)
            active_probability = float(np.clip(query_probability_scale * decision_score, 0.0, 1.0))
            floor_modes = (
                "prior_safe", "prior_chi_safe",
                "prior_cap_safe", "prior_neff_safe", "budget_floor",
            )
            if query_probability_mode in floor_modes:
                prior_gap = abs(scores["prior_hat_0"] - scores["prior_hat_1"])
                if query_probability_mode == "prior_chi_safe":
                    exploration_probability = prior_gap ** 2
                elif query_probability_mode == "prior_cap_safe":
                    # Bound random exploration so the risk signal retains control.
                    exploration_probability = min(prior_gap, float(delta_cap))
                elif query_probability_mode == "prior_neff_safe":
                    # Decay exploration once the minority prior is well observed.
                    n_min = min(labeled_counts[0], labeled_counts[1])
                    g = 1.0 / (1.0 + n_min / max(float(neff_scale), 1e-12))
                    exploration_probability = prior_gap * g
                elif query_probability_mode == "budget_floor":
                    # Delta-free kill-switch: use only the budget rate as a floor.
                    exploration_probability = float(active_budget_ratio)
                else:
                    exploration_probability = prior_gap
                query_probability = float(
                    exploration_probability
                    + (1.0 - exploration_probability) * active_probability
                )
            else:
                query_probability = active_probability
            query_rng = make_step_rng(smote_seed + 1_000_003, idx_np, 0)
            budget_candidate = bool(query_rng.random() < query_probability)
        elif query_policy in ("oracle", "oracle_greedy"):
            oracle_true_counts[y_np] += 1
            oracle_true_minority = int(np.argmin(oracle_true_counts))
            is_true_minority = y_np == oracle_true_minority
            is_error = pred_np != y_np
            if is_true_minority and is_error:
                oracle_tier = 1
                oracle_weight = 1.0
            elif is_true_minority:
                oracle_tier = 2
                oracle_weight = 0.5
            elif is_error:
                oracle_tier = 3
                oracle_weight = 0.5
            else:
                oracle_tier = 4
                oracle_weight = 0.02
            if in_init:
                query_probability = 1.0
                budget_candidate = True
                oracle_spend_rate = 0.0
            elif query_policy == "oracle":
                oracle_active_steps += 1
                active_labels_acquired = max(labels_acquired - effective_init_labels, 0)
                oracle_spend_rate = active_labels_acquired / float(max(1, oracle_active_steps))
                oracle_gain *= math.exp(oracle_eta_ctrl * (active_budget_ratio - oracle_spend_rate))
                oracle_gain = float(np.clip(oracle_gain, 1e-4, 100.0))
                query_probability = float(np.clip(oracle_weight * oracle_gain, 0.0, 1.0))
                query_rng = make_step_rng(smote_seed + 5_000_003, idx_np, 0)
                budget_candidate = bool(query_rng.random() < query_probability)
            else:
                oracle_active_steps += 1
                active_labels_acquired = max(labels_acquired - effective_init_labels, 0)
                oracle_spend_rate = active_labels_acquired / float(max(1, oracle_active_steps))
                if oracle_tier == 1:
                    budget_candidate = tokens >= 1.0
                elif oracle_tier in (2, 3):
                    budget_candidate = tokens >= float(oracle_reserve_tokens)
                else:
                    budget_candidate = False
                query_probability = 1.0 if budget_candidate else 0.0
            oracle_gain_used = oracle_gain
            scores["query_score"] = float(oracle_weight)
        elif variable_uncertainty is not None and not in_init:
            threshold_rng = make_step_rng(smote_seed + 4_000_003, idx_np, 0)
            (
                budget_candidate,
                threshold_before,
                randomized_threshold,
                threshold_multiplier,
            ) = variable_uncertainty.observe(certainty, threshold_rng)
            scores["variable_uncertainty_threshold"] = threshold_before
            scores["randomized_variable_threshold"] = randomized_threshold
            scores["variable_threshold_multiplier"] = threshold_multiplier
            query_probability = float(budget_candidate)

        # Rates such as 4511 / 45292 are not exactly representable.  A small
        # tolerance preserves the integer-token settlement invariant at the
        # final stream item without changing the nominal budget protocol.
        # Main Paper Eq. (5), Proposition 2 & Appendix Alg. 1, lines 8-14: Token-gated budget settlement (N_T in {K - 1, K})
        budget_open = in_init or (tokens >= 1.0 - TOKEN_GATE_EPS)
        force_budget_spend = (not in_init) and (tokens >= 2.0 - TOKEN_GATE_EPS)

        need_query = False
        reason = ""
        minority_at_query = None
        p_min_at_decision = None

        if budget_open and in_init:
            need_query, reason = True, "init_firstN"
            minority_at_query = minority_cls
        elif (
            budget_open
            and query_policy == "legacy"
            and (len(windows[0]) < window_size or len(windows[1]) < window_size)
        ):
            need_query, reason = True, "init_fill_windows"
            minority_at_query = minority_cls
        elif budget_open:
            if query_policy == "balanced_quantile":
                need_query = budget_candidate
                reason = f"{query_score_name}_quantile" if need_query else ""
            elif query_policy == "balanced_stochastic":
                need_query = budget_candidate
                reason = f"{query_score_name}_stochastic" if need_query else ""
            elif query_policy == "oracle":
                need_query = budget_candidate
                reason = "oracle_stochastic" if need_query else ""
            elif query_policy == "oracle_greedy":
                need_query = budget_candidate
                reason = "oracle_greedy" if need_query else ""
            elif query_policy == "uncertainty_quantile":
                need_query = budget_candidate
                reason = "uncertainty_quantile" if need_query else ""
            elif query_policy in (
                "variable_uncertainty",
                "randomized_variable_uncertainty",
            ):
                need_query = budget_candidate
                reason = query_policy if need_query else ""
            elif query_policy == "random":
                need_query = True
                reason = "random_budget"
                scores["query_score"] = 1.0
            else:
                margin = abs(p1 - p0)
                u = float(torch.rand(1).item()) * rand_thresh_max
                if margin < u:
                    need_query, reason = True, "uncertainty"
                    if minority_cls is not None:
                        p_min_at_decision = p1 if minority_cls == 1 else p0
                elif scores["disagreement_score"] > disagree_js_thresh:
                    need_query, reason = True, "multihead_disagree"
                    if minority_cls is not None:
                        p_min_at_decision = p1 if minority_cls == 1 else p0
                elif minority_cls is not None:
                    p_min = p1 if minority_cls == 1 else p0
                    p_min_at_decision = p_min
                    if p_min > ss_per_class[minority_cls]:
                        need_query, reason = True, "minority_ss"

        if replay_index_set is not None:
            replay_query = idx_np in replay_index_set
            if replay_query and not budget_open:
                raise RuntimeError(
                    f"Replay selected row {idx_np} while the token gate is closed; source sequence is incompatible."
                )
            need_query = replay_query
            reason = "replay" if replay_query else ""
            budget_candidate = replay_query
            if replay_query:
                query_probability = 1.0
                exploration_probability = 0.0
        elif budget_open and not need_query and force_budget_spend:
            need_query, reason = True, "budget_catchup"

        prior_update_propensity = None
        if need_query:
            # At the catch-up boundary the current item is purchased
            # regardless of the Bernoulli candidate, so P(Q_t=1 | state)=1.
            selective_candidate = (
                reason.endswith("_stochastic") and not force_budget_spend
            )
            prior_update_propensity = (
                float(query_probability) if selective_candidate else 1.0
            )
        if need_query:
            minority_at_query = minority_cls
            if minority_cls is not None and p_min_at_decision is None:
                p_min_at_decision = p1 if minority_cls == 1 else p0
            if probs_stack is None:
                probs_stack = torch.stack([torch.softmax(z, dim=1) for z in logits_list], dim=0)
                live_mask = model._live_mask().detach().cpu()
                scores["disagreement_score"] = compute_head_disagreement(
                    probs_stack,
                    p_mix,
                    live_mask,
                )

        if log_predictions:
            pred_rec = {
                    "row_index": idx_np,
                    "y_true": y_np,
                    "pred": pred_np,
                    "prob_0": p0,
                    "prob_1": p1,
                    "queried": int(need_query),
                    "reason": reason,
                    "variant": variant,
                    "budget_ratio": budget_ratio,
                    "active_budget_ratio": active_budget_ratio,
                    "total_budget_includes_init": int(total_budget_includes_init),
                    "target_total_labels": target_total_labels,
                    "query_policy": query_policy,
                    "query_score_name": query_score_name,
                    "query_threshold": budget_quantile_threshold
                    if budget_quantile_threshold is not None
                    else query_threshold,
                    "budget_quantile_threshold": budget_quantile_threshold,
                    "budget_candidate": int(budget_candidate),
                    "query_probability": query_probability,
                    "exploration_probability": exploration_probability,
                    "query_probability_mode": query_probability_mode,
                    "candidate_rate_target": candidate_rate_target,
                    "budget_catchup": int(force_budget_spend and reason == "budget_catchup"),
                    "purchase_certain_by_tokens": int(force_budget_spend),
                    "prior_update_propensity": prior_update_propensity,
                    "query_replay": int(replay_index_set is not None),
                    **scores,
                }
            if query_policy in ("oracle", "oracle_greedy"):
                pred_rec.update(
                    {
                        "oracle_tier": oracle_tier,
                        "oracle_true_minority": oracle_true_minority,
                        "oracle_spend_rate": oracle_spend_rate,
                        "oracle_gain": oracle_gain_used,
                    }
                )
            pred_records.append(pred_rec)

        smote_same_used = smote_same_num = smote_opp_used = smote_opp_num = 0
        smote_same_pool_len = smote_opp_pool_len = 0
        paired_opp_index = -1
        if need_query:
            tokens_before = tokens
            labels_acquired += 1
            if not in_init:
                tokens = max(tokens - 1.0, 0.0)
            tokens_after = tokens
            cls = y_np
            windows[cls].append(idx_np)
            is_init = in_init or reason in ("init_firstN", "init_fill_windows")

            if is_init or not enable_smote:
                x_batch_raw = dataset.X[idx_np].to(device, non_blocking=use_cuda).unsqueeze(0)
                y_batch = dataset.y[idx_np : idx_np + 1].to(device, non_blocking=use_cuda)
            else:
                rng_step = make_step_rng(smote_seed, idx_np, cls)
                opp = 1 - cls
                x_cur_raw = dataset.X[idx_np].to(device, non_blocking=use_cuda).unsqueeze(0)
                same_pool = [p for p in list(windows[cls]) if p != idx_np]
                smote_same_pool_len = len(same_pool)
                target_same = max(smote_n - 1, 0)
                same_syn, _ = smote_from_anchor(x_cur_raw, same_pool, dataset.X, device, target_same, rng_step)
                if len(same_syn) < target_same and len(same_pool) >= 2:
                    add_syn, _ = smote_from_indices(same_pool, dataset.X, device, target_same - len(same_syn), rng_step)
                    same_syn += add_syn
                smote_same_used = int(len(same_syn) > 0)
                smote_same_num = len(same_syn)

                opp_pool = list(windows[opp])
                smote_opp_pool_len = len(opp_pool)
                opp_syn, _ = smote_from_indices(opp_pool, dataset.X, device, smote_n, rng_step)
                if len(opp_syn) < smote_n:
                    opp_syn += backfill_real_from_pool(opp_pool, dataset.X, device, smote_n - len(opp_syn), rng_step)
                smote_opp_used = int(len(opp_syn) > 0)
                smote_opp_num = len(opp_syn)

                k = min(1 + smote_same_num, smote_opp_num)
                if k <= 0:
                    x_batch_raw = x_cur_raw
                    y_batch = torch.tensor([cls], dtype=torch.long, device=device)
                    paired_opp_index = -2
                else:
                    same_take = max(k - 1, 0)
                    x_list = [x_cur_raw] + same_syn[:same_take] + opp_syn[:k]
                    y_list = [torch.tensor([cls], dtype=torch.long, device=device)]
                    y_list += [torch.tensor([cls], dtype=torch.long, device=device) for _ in range(same_take)]
                    y_list += [torch.tensor([opp], dtype=torch.long, device=device) for _ in range(k)]
                    x_batch_raw = torch.cat(x_list, dim=0)
                    y_batch = torch.cat(y_list, dim=0)
                    paired_opp_index = -9

            x_batch = scaler.to_torch(x_batch_raw)
            for _ in range(steps_per_update):
                model.training_step(
                    x_batch,
                    y_batch,
                    opt,
                    minority_cls=minority_cls,
                    enable_minority_penalty=enable_minority_penalty,
                )

            ir_now = imbalance_rate if imbalance_rate is not None else 0.5
            if (minority_at_query is not None) and (p_min_at_decision is not None):
                if reason in ("uncertainty", "multihead_disagree", "risk_score"):
                    if (pred_np != y_np) and (y_np == minority_at_query):
                        ss_per_class[minority_at_query] = float(np.clip(p_min_at_decision * ir_now, ss_floor, ss_ceil))
                elif reason == "minority_ss" and y_np == minority_at_query:
                    ss_per_class[minority_at_query] = float(np.clip(p_min_at_decision * ir_now, ss_floor, ss_ceil))

            labeled_counts[cls] += 1
            alpha_now = model.alpha.detach().cpu().tolist()
            rec = {
                "row_index": idx_np,
                "y_true": y_np,
                "pred": pred_np,
                "reason": reason,
                "labels_acquired": labels_acquired,
                "tokens_before": float(tokens_before),
                "tokens_after": float(tokens_after),
                "token_cap": float(token_cap),
                "budget_ratio": float(budget_ratio),
                "active_budget_ratio": float(active_budget_ratio),
                "total_budget_includes_init": int(total_budget_includes_init),
                "target_total_labels": target_total_labels,
                "query_policy": query_policy,
                "query_score_name": query_score_name,
                "query_threshold": float(budget_quantile_threshold)
                if budget_quantile_threshold is not None
                else float(query_threshold),
                "budget_quantile_threshold": budget_quantile_threshold,
                "budget_candidate": int(budget_candidate),
                "query_probability": query_probability,
                "exploration_probability": exploration_probability,
                "query_probability_mode": query_probability_mode,
                "candidate_rate_target": candidate_rate_target,
                "budget_catchup": int(force_budget_spend and reason == "budget_catchup"),
                "purchase_certain_by_tokens": int(force_budget_spend),
                "prior_update_propensity": float(prior_update_propensity),
                "query_replay": int(replay_index_set is not None),
                "variant": variant,
                "p0": p0,
                "p1": p1,
                "margin": float(abs(p1 - p0)),
                "is_init": int(is_init),
                "paired_opp_index": paired_opp_index,
                "minority_at_query": int(minority_at_query) if minority_at_query is not None else -1,
                "p_min_at_decision": float(p_min_at_decision) if p_min_at_decision is not None else None,
                "IR_before": float(ir_now),
                "ss0_after": float(ss_per_class[0]),
                "ss1_after": float(ss_per_class[1]),
                "labeled_count_0": labeled_counts[0],
                "labeled_count_1": labeled_counts[1],
                "smote_n_req": smote_n,
                "smote_same_used": int(smote_same_used),
                "smote_same_num": int(smote_same_num),
                "smote_same_pool_len": int(smote_same_pool_len),
                "smote_opp_used": int(smote_opp_used),
                "smote_opp_num": int(smote_opp_num),
                "smote_opp_pool_len": int(smote_opp_pool_len),
                "training_batch_size": int(y_batch.numel()),
                **scores,
            }
            for i, val in enumerate(alpha_now):
                rec[f"alpha_{i}"] = float(val)
            if query_policy in ("oracle", "oracle_greedy"):
                rec.update(
                    {
                        "oracle_tier": oracle_tier,
                        "oracle_true_minority": oracle_true_minority,
                        "oracle_spend_rate": oracle_spend_rate,
                        "oracle_gain": oracle_gain_used,
                    }
                )
            acq_records.append(rec)

        # Main Paper Eq. (2), Proposition 1 & Appendix Alg. 1, lines 29-34: Candidate-level inverse-propensity class mass update
        with torch.no_grad():
            if prior_update_mode == "ipw":
                if need_query:
                    stream_prior_mass[y_np] += 1.0 / max(
                        float(prior_update_propensity),
                        1e-12,
                    )
            elif prior_update_mode == "count":
                if need_query:
                    stream_prior_mass[y_np] += 1.0
            elif prior_update_mode == "soft_all":
                if need_query:
                    stream_prior_mass[y_np] += 1.0
                else:
                    stream_prior_mass += p_mix.detach().to(stream_prior_mass.dtype)
            else:
                raise ValueError(f"Unsupported prior_update_mode: {prior_update_mode}")

        cum_y_true.append(y_np)
        cum_y_pred.append(pred_np)
        cum_scores.append(p1)
        if need_query:
            observed_error = 0.0 if pred_np == y_np else 1.0
            drift_risk = drift_ema_momentum * drift_risk + (1.0 - drift_ema_momentum) * observed_error

        if scaler.update_on == "seen":
            scaler.observe(x_raw.cpu().numpy())

        if (metrics_stride <= 1) or (len(cum_y_true) % metrics_stride == 0) or (len(cum_y_true) == dataset.N):
            metrics = cumulative_metrics(cum_y_true, cum_y_pred, cum_scores)
            metric_rec = {
                "row_index": idx_np,
                "preq_acc": 1.0 if pred_np == y_np else 0.0,
                "cum_acc": metrics["acc"],
                "cum_f1_binary": metrics["macro_f1"],
                "cum_auc": metrics["auc"],
                "pr_auc_cum": metrics["pr_auc"],
                "minority_f1_cum": metrics["minority_f1"],
                "minority_recall_cum": metrics["minority_recall"],
                "balanced_acc_cum": metrics["balanced_acc"],
                "minority_class_cum": int(metrics["minority_class"]),
                "labels_acquired": labels_acquired,
                "tokens": float(tokens),
                "imbalance_rate": float(imbalance_rate) if imbalance_rate is not None else None,
                "win0": len(windows[0]),
                "win1": len(windows[1]),
                "ss0": float(ss_per_class[0]),
                "ss1": float(ss_per_class[1]),
                "variant": variant,
                "budget_ratio": budget_ratio,
                "active_budget_ratio": active_budget_ratio,
                "total_budget_includes_init": int(total_budget_includes_init),
                "target_total_labels": target_total_labels,
                "query_policy": query_policy,
                "query_score_name": query_score_name,
                "query_threshold": budget_quantile_threshold
                if budget_quantile_threshold is not None
                else query_threshold,
                "budget_quantile_threshold": budget_quantile_threshold,
                "budget_candidate": int(budget_candidate),
                "query_probability": query_probability,
                "exploration_probability": exploration_probability,
                "query_probability_mode": query_probability_mode,
                "candidate_rate_target": candidate_rate_target,
                "budget_catchup": int(force_budget_spend and reason == "budget_catchup"),
                "query_replay": int(replay_index_set is not None),
                **scores,
            }
            for i, val in enumerate(model.alpha.detach().cpu().tolist()):
                metric_rec[f"alpha_{i}"] = float(val)
            metric_records.append(metric_rec)

        if record_batch_time:
            if use_cuda:
                torch.cuda.synchronize()
            bsec = perf_counter() - batch_t0
            batch_time_rows.append(
                {
                    "row_index": idx_np,
                    "seconds": bsec,
                    "throughput_samples_per_sec": 1.0 / bsec if bsec > 0 else 0.0,
                    "queried": int(need_query),
                    "reason": reason,
                    "variant": variant,
                }
            )

    if use_cuda:
        torch.cuda.synchronize()
    elapsed_sec = perf_counter() - t0
    run_end_wall = time.strftime("%Y-%m-%d %H:%M:%S")
    final_metrics = cumulative_metrics(cum_y_true, cum_y_pred, cum_scores)
    init_used = min(effective_init_labels, len(cum_y_true))
    active_samples = max(len(cum_y_true) - init_used, 1)
    label_cost_ratio = (labels_acquired - init_used) / float(active_samples)
    label_cost_ratio = max(0.0, float(label_cost_ratio))
    total_label_cost_ratio = labels_acquired / float(max(len(cum_y_true), 1))
    throughput = len(cum_y_true) / elapsed_sec if elapsed_sec > 0 else 0.0
    if replay_index_set is not None and labels_acquired != len(replay_index_set):
        raise AssertionError(
            f"Replay label count mismatch: acquired {labels_acquired}, expected {len(replay_index_set)}."
        )

    for path, records in [
        (log_path, pred_records),
        (metrics_path, metric_records),
        (acquisitions_path, acq_records),
        (batch_timing_path, batch_time_rows),
    ]:
        if len(records) > 0:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame.from_records(records).to_csv(out_path, index=False)

    timing_record = {
        "start_time": run_start_wall,
        "end_time": run_end_wall,
        "elapsed_seconds": elapsed_sec,
        "total_samples": len(cum_y_true),
        "throughput_samples_per_sec": throughput,
        "device": ("cuda:" + torch.cuda.get_device_name(0)) if use_cuda else "cpu",
        "variant": variant,
        "requested_init_labels": requested_init_labels,
        "init_labels": effective_init_labels,
        "window_size": window_size,
        "rand_thresh_max": rand_thresh_max,
        "budget_ratio": budget_ratio,
        "active_budget_ratio": active_budget_ratio,
        "total_budget_includes_init": int(total_budget_includes_init),
        "target_total_labels": target_total_labels,
        "steps_per_update": steps_per_update,
        "num_heads": model.L_eff,
        "attach_from": model.attach_from,
        "penalty_gamma": model.penalty_gamma,
        "smote_enable": int(enable_smote),
        "smote_n": smote_n,
        "smote_seed": smote_seed,
        "query_threshold": query_threshold,
        "query_policy": query_policy,
        "query_score_name": query_score_name,
        "query_probability_scale": query_probability_scale,
        "query_probability_mode": query_probability_mode,
        "prior_update_mode": prior_update_mode,
        "candidate_rate_target": candidate_rate_target,
        "variable_uncertainty_step": variable_uncertainty_step,
        "variable_uncertainty_delta": variable_uncertainty_delta,
        "final_variable_uncertainty_threshold": (
            variable_uncertainty.threshold if variable_uncertainty is not None else None
        ),
        "final_budget_quantile_threshold": (
            budget_quantile.threshold if budget_quantile is not None else None
        ),
        "labels_used": labels_acquired,
        "final_tokens": float(tokens),
        "token_cap": float(token_cap),
        "label_cost_ratio": label_cost_ratio,
        "total_label_cost_ratio": total_label_cost_ratio,
        "query_replay": int(replay_index_set is not None),
        "replay_label_count": len(replay_index_set) if replay_index_set is not None else None,
    }
    Path(timing_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([timing_record]).to_csv(timing_path, index=False)

    summary = {
        "variant": variant,
        "query_policy": query_policy,
        "query_score_name": query_score_name,
        "candidate_rate_target": candidate_rate_target,
        "query_probability_mode": query_probability_mode,
        "prior_update_mode": prior_update_mode,
        "variable_uncertainty_step": variable_uncertainty_step,
        "variable_uncertainty_delta": variable_uncertainty_delta,
        "active_budget_ratio": active_budget_ratio,
        "num_heads": model.L_eff,
        "attach_from": model.attach_from,
        "penalty_gamma": model.penalty_gamma,
        "smote_enable": int(enable_smote),
        "total_budget_includes_init": int(total_budget_includes_init),
        "target_total_labels": target_total_labels,
        "acc": final_metrics["acc"],
        "macro_f1": final_metrics["macro_f1"],
        "minority_f1": final_metrics["minority_f1"],
        "minority_recall": final_metrics["minority_recall"],
        "balanced_acc": final_metrics["balanced_acc"],
        "auc": final_metrics["auc"],
        "label_cost_ratio": label_cost_ratio,
        "total_label_cost_ratio": total_label_cost_ratio,
        "query_replay": int(replay_index_set is not None),
        "replay_label_count": len(replay_index_set) if replay_index_set is not None else None,
        "labels_used": labels_acquired,
        "initialization_labels": init_used,
        "requested_initialization_labels": requested_init_labels,
        "active_samples": active_samples,
        "elapsed_seconds": elapsed_sec,
        "throughput_samples_per_sec": throughput,
        "minority_class": int(final_metrics["minority_class"]),
        "status": "ok",
    }
    print(
        f"[{variant}] acc={summary['acc']:.4f} macro_f1={summary['macro_f1']:.4f} "
        f"minority_f1={summary['minority_f1']:.4f} bal_acc={summary['balanced_acc']:.4f} "
        f"auc={summary['auc']:.4f} cost={summary['label_cost_ratio']:.4f} labels={labels_acquired}"
    )
    return summary


def load_query_replay_indices(path: str) -> List[int]:
    replay_path = Path(path)
    if not replay_path.exists():
        raise FileNotFoundError(f"Query replay file not found: {replay_path}")
    frame = pd.read_csv(replay_path)
    if "row_index" not in frame.columns:
        raise ValueError(f"Query replay file must contain row_index: {replay_path}")
    return frame["row_index"].astype(int).tolist()


def run_one(
    args,
    variant: str,
    dataset_name: str,
    budget: float,
    seed: int,
    learner_profile: Optional[str] = None,
    query_replay_indices: Optional[Iterable[int]] = None,
    output_variant: Optional[str] = None,
) -> Dict[str, object]:
    # Appendix D.4: Initialize PyTorch (CPU & CUDA), NumPy, and Python RNGs with seed in {0, 1, 2, 3, 4}
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data_dir = Path(getattr(args, "data_dir", None) or (Path(__file__).resolve().parent / "datasets"))
    ds = CSVDatasetInMemory(
        str(data_dir / f"{dataset_name}.csv"),
        batch_size=1,
        shuffle=False,
        standardize=False,
        max_rows=args.max_rows,
    )
    hidden = [args.hidden_size] * args.hidden_layers
    acquisition_variant = str(getattr(args, "acquisition_variant", None) or variant)
    profile = str(learner_profile or getattr(args, "learner_profile", "native"))
    cfg = composed_variant_config(
        acquisition_variant,
        learner_profile=profile,
        hidden_layers=args.hidden_layers,
    )
    attach_from = int(cfg.get("attach_from_override", args.attach_from))
    penalty_gamma = float(cfg.get("penalty_gamma_override", args.penalty_gamma))
    adaptive_hedge = bool(cfg.get("adaptive_hedge_override", True))
    model = ReHedgeMLP(
        input_dim=ds.input_dim,
        num_classes=ds.num_classes,
        hidden_sizes=hidden,
        attach_from=attach_from,
        beta=args.beta,
        hedge_eta=args.hedge_eta,
        smoothing_s=args.smoothing_s,
        penalty_gamma=penalty_gamma,
        adaptive_hedge=adaptive_hedge,
    )

    replay_indices = query_replay_indices
    if replay_indices is None and getattr(args, "query_replay_file", None):
        replay_indices = load_query_replay_indices(args.query_replay_file)
    result_variant = str(output_variant or getattr(args, "output_variant", None) or variant)
    out_dir = Path(args.output_dir) / result_variant / f"budget_{budget_name(budget)}" / dataset_name
    prefix = out_dir / f"seed_{seed}"
    summary = active_prequential(
        model,
        ds,
        lr=args.lr,
        device=args.device,
        variant=result_variant,
        init_labels=args.init_labels,
        window_size=args.window_size,
        rand_thresh_max=args.rand_thresh_max,
        budget_ratio=budget,
        steps_per_update=args.steps_per_update,
        log_predictions=not args.no_prediction_log,
        log_path=str(prefix) + "_predictions.csv",
        metrics_path=str(prefix) + "_metrics.csv",
        acquisitions_path=str(prefix) + "_acquisitions.csv",
        timing_path=str(prefix) + "_timing.csv",
        record_batch_time=not args.no_batch_timing,
        batch_timing_path=str(prefix) + "_batch_times.csv",
        metrics_stride=args.metrics_stride,
        ss_init=args.ss_init,
        disagree_vote_entropy_thresh=args.disagree_vote_entropy_thresh,
        disagree_js_thresh=args.disagree_js_thresh,
        smote_n=args.smote_n,
        smote_seed=seed,
        token_cap=args.token_cap,
        query_threshold=args.query_threshold,
        query_weights=(args.query_w_u, args.query_w_d, args.query_w_m, args.query_w_r),
        drift_ema_momentum=args.drift_ema_momentum,
        variable_uncertainty_step=args.variable_uncertainty_step,
        variable_uncertainty_delta=args.variable_uncertainty_delta,
        delta_cap=args.delta_cap,
        neff_scale=args.neff_scale,
        oracle_reserve_tokens=args.oracle_reserve_tokens,
        total_budget_includes_init=args.total_budget_includes_init,
        config_override=cfg,
        query_replay_indices=replay_indices,
    )
    summary.update(
        {
            "acquisition_variant": acquisition_variant,
            "learner_profile": profile,
            "dataset": dataset_name,
            "budget": budget,
            "seed": seed,
            "num_samples": ds.N,
            "input_dim": ds.input_dim,
            "adaptive_hedge": int(model.adaptive_hedge),
        }
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ReHedge / HBP budgeted imbalanced stream experiments.")
    parser.add_argument("--variant", default="rehedge", help="Comma list, a single variant, or 'all'.")
    parser.add_argument("--datasets", default="all", help="Comma list of datasets or 'all'.")
    parser.add_argument("--budgets", default="0.01,0.03,0.05,0.1,0.2", help="Comma list of label budgets.")
    parser.add_argument("--seeds", default="0-9", help="Seed list, e.g. 0-9 or 0,1,2.")
    parser.add_argument(
        "--data_dir",
        default=str(Path(__file__).resolve().parent / "datasets"),
        help="Directory containing benchmark CSV files.",
    )
    parser.add_argument("--output_dir", default="./results/raw")
    parser.add_argument("--metrics_stride", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_rows", type=int, default=None, help="Optional smoke-test row cap.")
    parser.add_argument(
        "--acquisition_variant",
        default=None,
        help="Optional acquisition-policy variant for composed D/E learner runs.",
    )
    parser.add_argument(
        "--learner_profile",
        default="native",
        choices=LEARNER_PROFILES,
        help="Optional learner profile for composed D/E ablations.",
    )
    parser.add_argument(
        "--query_replay_file",
        default=None,
        help="CSV acquisition log whose row_index values define a fixed purchased-label replay.",
    )
    parser.add_argument(
        "--output_variant",
        default=None,
        help="Optional output label used for composed D/E run paths and summaries.",
    )

    parser.add_argument("--hidden_layers", type=int, default=20)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--attach_from", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.99)
    parser.add_argument(
        "--hedge_eta",
        type=float,
        default=None,
        help="Optional learner override. The default derives eta from beta for every variant.",
    )
    parser.add_argument("--smoothing_s", type=float, default=0.2)
    parser.add_argument("--penalty_gamma", type=float, default=0.5)

    parser.add_argument("--init_labels", type=int, default=100)
    parser.add_argument(
        "--total_budget_includes_init",
        action="store_true",
        help="Charge initialization labels to the nominal total label budget.",
    )
    parser.add_argument("--window_size", type=int, default=10)
    parser.add_argument("--rand_thresh_max", type=float, default=1.0)
    parser.add_argument("--steps_per_update", type=int, default=1)
    parser.add_argument("--ss_init", type=float, default=0.5)
    parser.add_argument("--disagree_vote_entropy_thresh", type=float, default=0.5)
    parser.add_argument("--disagree_js_thresh", type=float, default=0.05)
    parser.add_argument("--smote_n", type=int, default=3)
    parser.add_argument("--token_cap", type=float, default=float("inf"))
    parser.add_argument(
        "--query_threshold",
        type=float,
        default=0.5,
        help="Legacy compatibility only; ReHedge calibrates its threshold from the budget.",
    )
    parser.add_argument("--query_w_u", type=float, default=0.35, help="Diagnostic legacy score only.")
    parser.add_argument("--query_w_d", type=float, default=0.25, help="Diagnostic legacy score only.")
    parser.add_argument("--query_w_m", type=float, default=0.25, help="Diagnostic legacy score only.")
    parser.add_argument("--query_w_r", type=float, default=0.15, help="Diagnostic legacy score only.")
    parser.add_argument("--drift_ema_momentum", type=float, default=0.95)
    parser.add_argument(
        "--variable_uncertainty_step",
        type=float,
        default=0.01,
        help="Canonical VarUn threshold step s from Zliobaite et al. (2014).",
    )
    parser.add_argument(
        "--variable_uncertainty_delta",
        type=float,
        default=1.0,
        help="Canonical RanVarUn threshold randomization delta from Zliobaite et al. (2014).",
    )
    parser.add_argument(
        "--delta_cap",
        type=float,
        default=0.5,
        help="Upper bound on the prior-gap exploration floor (prior_cap_safe).",
    )
    parser.add_argument(
        "--neff_scale",
        type=float,
        default=30.0,
        help="Minority-count scale for the decaying floor (prior_neff_safe).",
    )
    parser.add_argument(
        "--oracle_reserve_tokens",
        type=float,
        default=2.0,
        help="Token reserve required for greedy-oracle tier-2/3 queries.",
    )
    parser.add_argument("--no_prediction_log", action="store_true")
    parser.add_argument("--no_batch_timing", action="store_true")
    parser.add_argument(
        "--rerun_existing",
        action="store_true",
        help="Run combinations already marked successful in output_dir/summary_all.csv.",
    )
    return parser


def resolve_variants(text: str) -> List[str]:
    if text == "all":
        return VARIANTS.copy()
    variants = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in variants if x not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Valid variants: {VARIANTS}")
    return variants


def resolve_datasets(text: str) -> List[str]:
    if text == "all":
        return BENCHMARK_DATASETS.copy()
    datasets = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in datasets if x not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}. Valid datasets: {DATASETS}")
    return datasets


def run_cli(args: argparse.Namespace):
    variants = resolve_variants(args.variant)
    datasets = resolve_datasets(args.datasets)
    budgets = parse_range_list(args.budgets, float)
    seeds = parse_range_list(args.seeds, int)
    summary_path = Path(args.output_dir) / "summary_all.csv"
    key_cols = ["variant", "dataset", "budget", "seed"]
    if summary_path.exists():
        try:
            rows = pd.read_csv(summary_path).to_dict("records")
        except pd.errors.EmptyDataError:
            rows = []
    else:
        rows = []

    completed = {
        (str(row.get("variant")), str(row.get("dataset")), float(row.get("budget")), int(row.get("seed")))
        for row in rows
        if str(row.get("status", "")) == "ok"
    }

    def write_summary():
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows)
        if len(frame) > 0 and all(col in frame.columns for col in key_cols):
            frame = frame.drop_duplicates(subset=key_cols, keep="last")
        frame.to_csv(summary_path, index=False)

    for variant in variants:
        for budget in budgets:
            for dataset_name in datasets:
                for seed in seeds:
                    key = (variant, dataset_name, float(budget), int(seed))
                    if (not args.rerun_existing) and key in completed:
                        print(f"Skipping completed variant={variant} dataset={dataset_name} budget={budget} seed={seed}")
                        continue
                    print(f"\nRunning variant={variant} dataset={dataset_name} budget={budget} seed={seed}")
                    try:
                        rows.append(run_one(args, variant, dataset_name, float(budget), int(seed)))
                    except Exception as exc:
                        print(f"[FAILED] variant={variant} dataset={dataset_name} budget={budget} seed={seed}: {exc}")
                        rows.append(
                            {
                                "variant": variant,
                                "dataset": dataset_name,
                                "budget": float(budget),
                                "seed": int(seed),
                                "status": "failed",
                                "error": str(exc),
                            }
                        )
                    write_summary()

    write_summary()
    print(f"\nWrote summary to {summary_path}")


if __name__ == "__main__":
    run_cli(build_arg_parser().parse_args())
