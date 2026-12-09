"""Run the four Awesome-OL baselines used in the ReHedge main study."""

from __future__ import print_function

import argparse
import copy
import json
import math
import os
import random
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
AWESOME_ROOT = Path(__file__).resolve().parent / "external" / "Awesome-OL-main"
sys.path.insert(0, str(AWESOME_ROOT))

from classifier.clf_BLS import BLS
from OAL_classifier.clf_OALE import OALE_strategy
from OAL_strategies.str_CogDQS import CogDQS_strategy
from OAL_strategies.str_DSA_AI import DSA_AI_strategy
from OAL_strategies.str_MTSGQS import MTSGQS_strategy
from skmultiflow.bayes import NaiveBayes

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


DATASETS = [
    "aggradual", "agsudden", "sine_g", "sine_s",
    "rt_gradual", "rt_sudden", "ozone", "gmsc5k",
    "pakdd5k", "weather", "spam", "phishing", "elec", "ludata",
]
METHODS = ["oale", "cogdqs", "mtsgabl", "dsaai"]
METRICS = ["acc", "macro_f1", "minority_f1", "minority_recall", "balanced_acc", "auc"]


class SafeNaiveBayes(NaiveBayes):
    """Pad single-class warm-start probabilities to the binary label space."""

    def predict_proba(self, X):
        proba = np.asarray(super(SafeNaiveBayes, self).predict_proba(X), dtype=float)
        if proba.ndim == 1:
            proba = proba.reshape(1, -1)
        if proba.shape[1] < 2:
            proba = np.pad(proba, ((0, 0), (0, 2 - proba.shape[1])), mode="constant")
        return proba[:, :2]


def budget_name(value):
    return ("%.6f" % value).rstrip("0").rstrip(".").replace(".", "p")


def parse_items(value, allowed):
    if value.strip().lower() == "all":
        return list(allowed)
    result = [item.strip().lower().replace("-", "_") for item in value.split(",") if item.strip()]
    unknown = sorted(set(result) - set(allowed))
    if unknown:
        raise ValueError("Unknown values: %s" % unknown)
    return result


def parse_seeds(value):
    values = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            values.extend(range(int(left), int(right) + 1))
        else:
            values.append(int(part))
    return sorted(set(values))


def resolve_dataset_path(name):
    matches = [path for path in (ROOT / "datasets").glob("*.csv") if path.stem.lower() == name.lower()]
    if len(matches) != 1:
        raise FileNotFoundError("Expected one CSV for %s, found %s" % (name, matches))
    return matches[0]


def load_dataset(name, max_rows=None):
    frame = pd.read_csv(str(resolve_dataset_path(name)))
    if max_rows is not None:
        frame = frame.iloc[: int(max_rows)].copy()
    x_frame = frame.iloc[:, :-1]
    numeric = x_frame.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric:
        raise ValueError("No numeric features in %s" % name)
    X = x_frame[numeric].astype(np.float64).to_numpy()
    y_raw = frame.iloc[:, -1]
    if name == "ozone":
        y_raw = y_raw.replace({1: 0, 2: 1, 4: 1})
    else:
        y_raw = y_raw.replace({2: 0, -1: 0, 4: 1})
    if pd.api.types.is_numeric_dtype(y_raw):
        original = y_raw.astype(int).to_numpy()
    else:
        original = y_raw.astype(str).to_numpy()
    classes = sorted(np.unique(original).tolist())
    mapping = {label: index for index, label in enumerate(classes)}
    y = np.asarray([mapping[label] for label in original], dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("Strict runner expects binary data, got %s classes for %s" % (len(classes), name))
    return X, y


def normalized_binary_proba(raw):
    proba = np.asarray(raw, dtype=float)
    if proba.ndim == 1:
        proba = proba.reshape(1, -1)
    if proba.shape[1] < 2:
        proba = np.pad(proba, ((0, 0), (0, 2 - proba.shape[1])), mode="constant")
    proba = np.nan_to_num(proba[:, :2], nan=0.0, posinf=1.0, neginf=0.0)
    row_sum = proba.sum(axis=1, keepdims=True)
    zero = row_sum[:, 0] <= 0
    if np.any(zero):
        proba[zero] = 0.5
        row_sum = proba.sum(axis=1, keepdims=True)
    return proba / row_sum


def metric_row(y_true, y_pred, scores):
    counts = np.bincount(np.asarray(y_true, dtype=int), minlength=2)
    minority = int(np.argmin(counts))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "minority_f1": float(f1_score(y_true, y_pred, labels=[minority], average="macro", zero_division=0)),
        "minority_recall": float(recall_score(y_true, y_pred, labels=[minority], average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, scores)),
        "minority_class": minority,
    }


def initial_predictions(y, count):
    predictions, scores = [], []
    seen = np.ones(2, dtype=float)
    for label in y[:count]:
        p1 = seen[1] / seen.sum()
        scores.append(float(p1))
        predictions.append(int(p1 > 0.5))
        seen[int(label)] += 1.0
    return predictions, scores


def make_bls(X_init, y_init):
    model = BLS(Nf=10, Ne=10, N1=10, N2=10, map_function="sigmoid", enhence_function="sigmoid", reg=0.001, n_class=2)
    model.fit(X_init, y_init)
    return model


def mtsg_candidate(strategy, X, model):
    strategy.onehotencoder.fit_transform(np.mat(strategy.fit_ref).T)
    para = model.predict_proba(X)
    if para.shape[1] == 1:
        para = strategy.onehotencoder.transform(np.mat(para).T)
    normal = strategy.normalization(para)
    score = 0.0
    for cls in range(normal.shape[1]):
        score += normal[0, cls] * (
            strategy.concave_func(strategy.label_history.count(cls) + 1, strategy.kappa)
            - strategy.concave_func(strategy.label_history.count(cls), strategy.kappa)
        )
    return bool(score > strategy.gamma), float(score)


def cogdqs_step(strategy, X, y, model, available_labels):
    """Run CogDQS without revealing the label unless the strict budget allows it."""
    strategy.i += 1
    should_query = 0
    reason = "none"
    density = strategy.ld(X, strategy.i)
    if strategy.B_vary < strategy.B and density >= strategy.n:
        proba = normalized_binary_proba(model.predict_proba(X))
        proba_max = float(np.max(proba[0]))
        should_query = int(strategy.uncertaintySample_VarUn(proba_max))
        if should_query and available_labels > 0:
            strategy.n_annotation += 1
            model.partial_fit(X, y)
            reason = "cogdqs"
        else:
            should_query = 0

    strategy.label_list = strategy.label_list + [int(should_query)]
    if len(strategy.label_list) <= strategy.window_size:
        v_hat = sum(strategy.label_list)
    else:
        strategy.label_list.pop(0)
        v_hat = sum(strategy.label_list)
    v_hat = v_hat * (strategy.window_size - 1) / strategy.window_size + int(should_query)
    strategy.B_vary = v_hat / strategy.window_size
    return bool(should_query), reason, float(density)


def dsa_reject(strategy):
    """Advance only state that the official no-query branch updates."""
    strategy.cold_collection = strategy.cold_collection + [0]
    strategy.svf_collection = strategy.svf_collection + [0]
    strategy.cold_count += 1
    strategy.period_count += 1
    for cls in range(strategy.n_class):
        strategy.gamma_trv_collection[cls] = strategy.gamma_trv_collection[cls] + [strategy.gamma_trv[cls]]
    strategy.gamma_collection = strategy.gamma_collection + [strategy.gamma]


def dsa_query_without_periodic_refit(strategy, X, y, model):
    """Execute the official query branch while deferring an invalid empty-class refit."""
    strategy.label_history = strategy.label_history + [y]
    cls = int(y[0])
    strategy.X_label_collection[cls] = strategy.X_label_collection[cls] + X.tolist()
    strategy.label_count[cls] += 1
    model.partial_fit(X, y)
    strategy.res = strategy.res_cal(model, X, y)
    if strategy.res > 0.10:
        gamma_temp = strategy.gamma - strategy.alpha / strategy.kappa * pow(
            strategy.label_count[cls] + 1, 1 / strategy.kappa - 1
        )
        strategy.gamma = max(float(gamma_temp), strategy.gamma_min)
    gamma_temp = strategy.gamma_trv[cls] - strategy.alpha / strategy.kappa * pow(
        strategy.label_count[cls] + 1, 1 / strategy.kappa - 1
    )
    strategy.gamma_trv[cls] = max(float(gamma_temp), strategy.gamma_min)
    strategy.cold_collection = strategy.cold_collection + [0]
    strategy.svf_collection = strategy.svf_collection + [1]
    strategy.n_annotation += 1
    strategy.cold_count = 0
    strategy.period_count += 1
    for index in range(strategy.n_class):
        strategy.gamma_trv_collection[index] = (
            strategy.gamma_trv_collection[index] + [strategy.gamma_trv[index]]
        )
    strategy.gamma_collection = strategy.gamma_collection + [strategy.gamma]
    return model


class StrictOALE(object):
    """OALE adapter with explicit, budget-charged chunk labels."""

    def __init__(self, X_init, y_init, active_ratio):
        self.model = OALE_strategy(
            X_init, y_init, r=active_ratio, I=150, L=2,
            s=0.01, theta=0.4, sigma=0.01, D=10,
        )
        # Pad probabilities when the shared 20-label initialization contains
        # only one class (notably ozone and spam).
        classifier = SafeNaiveBayes()
        classifier.fit(X_init, y_init)
        self.model.C_stable = copy.deepcopy(classifier)
        self.model.E = [copy.deepcopy(classifier)]
        self.model.A_y = [None for _ in range(self.model.I)]
        self.chunk_truth = [None for _ in range(self.model.I)]
        self.chunk_rows = [None for _ in range(self.model.I)]

    def predict_proba(self, X):
        return normalized_binary_proba(self.model.predict_proba(X))

    def candidate(self, X):
        if self.model.UncertaintyStrategy(X):
            return True, "uncertainty"
        if self.model.RandomStrategy(X):
            return True, "random"
        return False, "none"

    def _observe_immediate(self, X, y):
        self.model.C_stable.partial_fit(X, y)
        for classifier in self.model.E:
            classifier.partial_fit(X, y)

    def step(self, row_index, X, y, available_labels):
        m = self.model
        candidate, reason = self.candidate(X)
        queried = bool(candidate and available_labels > 0)
        if queried:
            self._observe_immediate(X, y)
        slot = m.i
        m.A[slot] = X[0].copy()
        m.A_y[slot] = int(y[0]) if queried else None
        self.chunk_truth[slot] = int(y[0])
        self.chunk_rows[slot] = int(row_index)
        m.i = (m.i + 1) % m.I
        delayed = []
        if m.i == 0:
            delayed = self._finish_chunk(max(0, int(available_labels) - int(queried)))
        return queried, reason if queried else "none", delayed

    def _finish_chunk(self, delayed_allowance):
        m = self.model
        batch_size = max(1, int(m.I * m.r))
        choices = np.random.choice(m.I, size=min(batch_size, m.I), replace=False).tolist()
        delayed = []
        for slot in choices:
            if m.A_y[slot] is None and delayed_allowance > 0:
                m.A_y[slot] = self.chunk_truth[slot]
                delayed.append(self.chunk_rows[slot])
                delayed_allowance -= 1
        selected = [slot for slot in choices if m.A_y[slot] is not None]
        if selected:
            X_train = [m.A[slot] for slot in selected]
            y_train = [m.A_y[slot] for slot in selected]
            for cls in range(m.L):
                take = min(3, len(m.U_x[cls]))
                X_train.extend([np.asarray(value).reshape(-1) for value in m.U_x[cls][:take]])
                y_train.extend([int(np.asarray(value).reshape(-1)[0]) for value in m.U_y[cls][:take]])
            classifier = SafeNaiveBayes()
            classifier.fit(np.vstack(X_train), np.asarray(y_train, dtype=int))
            m.k += 1
            m.theta_m = m.theta * 2 / m.L
            m.w = [weight * (1 - 1 / m.D) for weight in m.w]
            m.E.append(copy.deepcopy(classifier))
            m.w.append(1 / m.D)
            if len(m.w) > m.D:
                m.E.pop(0)
                m.w.pop(0)
        self.chunk_truth = [None for _ in range(m.I)]
        self.chunk_rows = [None for _ in range(m.I)]
        return delayed


def allowed_labels_by_row(row_index, N, init_count, target):
    if row_index < init_count:
        return row_index + 1
    active_horizon = max(N - init_count, 1)
    remaining = max(target - init_count, 0)
    processed = row_index - init_count + 1
    return min(target, init_count + int(math.floor(remaining * processed / float(active_horizon) + 1e-12)))


def output_prefix(output_root, method, budget, dataset, seed):
    directory = output_root / method / ("budget_%s" % budget_name(budget)) / dataset
    directory.mkdir(parents=True, exist_ok=True)
    return directory / ("seed_%d" % seed)


def run_one(task):
    method, dataset, budget, seed, init_labels, max_rows, output_value = task
    output_root = Path(output_value)
    prefix = output_prefix(output_root, method, budget, dataset, seed)
    summary_path = Path(str(prefix) + "_summary.csv")
    try:
        np.random.seed(seed)
        random.seed(seed)
        X, y = load_dataset(dataset, max_rows=max_rows)
        N = len(y)
        target = int(math.floor(budget * N + 1e-12))
        init_count = min(int(init_labels), target, N)
        if init_count <= 0:
            raise ValueError("Initialization requires at least one label")
        started = time.perf_counter()
        predictions, scores = initial_predictions(y, init_count)
        queried = set(range(init_count))
        reasons = {index: "initialization" for index in range(init_count)}
        acquisitions = [{"row_index": index, "reason": "initialization"} for index in range(init_count)]
        active_ratio = max(target - init_count, 0) / float(max(N - init_count, 1))

        if method == "oale":
            learner = StrictOALE(X[:init_count], y[:init_count], active_ratio)
        else:
            model = make_bls(X[:init_count], y[:init_count])
            if method == "mtsgabl":
                strategy = MTSGQS_strategy(n_class=2, kappa=2, gamma=0.4, n_capacity=100)
            elif method == "dsaai":
                strategy = DSA_AI_strategy(
                    X_memory_collection=X[:init_count], y_memory_collection=y[:init_count],
                    d=X.shape[1], n_class=2, kappa=3, gamma=0.4,
                )
            elif method == "cogdqs":
                strategy = CogDQS_strategy(
                    B=active_ratio, n=1, c=2, cw_size=10, window_size=200, s=0.01,
                )
            else:
                raise ValueError("Unknown method %s" % method)

        for index in range(init_count, N):
            x_row = X[index : index + 1]
            y_row = y[index : index + 1]
            if method == "oale":
                proba = learner.predict_proba(x_row)
            else:
                proba = normalized_binary_proba(model.predict_proba(x_row))
            scores.append(float(proba[0, 1]))
            predictions.append(int(np.argmax(proba[0])))
            allowed = allowed_labels_by_row(index, N, init_count, target)
            room = max(0, allowed - len(queried))

            if method == "oale":
                was_queried, reason, delayed = learner.step(index, x_row, y_row, room)
                if was_queried:
                    queried.add(index)
                    reasons[index] = reason
                    acquisitions.append({"row_index": index, "reason": reason})
                for delayed_index in delayed:
                    if delayed_index not in queried:
                        queried.add(delayed_index)
                        reasons[delayed_index] = "chunk_rebuild"
                        acquisitions.append({"row_index": delayed_index, "reason": "chunk_rebuild"})
            elif method == "mtsgabl":
                candidate, _ = mtsg_candidate(strategy, x_row, model)
                if candidate and room > 0:
                    selected, model = strategy.evaluation(x_row, y_row, model)
                    if int(selected) != 1:
                        raise RuntimeError("MTSGABL candidate/evaluation mismatch")
                    queried.add(index)
                    reasons[index] = "mtsgqs"
                    acquisitions.append({"row_index": index, "reason": "mtsgqs"})
            elif method == "cogdqs":
                was_queried, reason, density = cogdqs_step(strategy, x_row, y_row, model, room)
                if was_queried:
                    queried.add(index)
                    reasons[index] = reason
                    acquisitions.append({
                        "row_index": index, "reason": reason, "local_density": density,
                    })
            else:
                candidate = bool(strategy.SVF_evaluation(x_row, model) or strategy.cold_count == strategy.Reg_interval)
                if candidate and room > 0:
                    # The upstream implementation assumes every class is present
                    # in its initial memory.  With the shared 20-label protocol
                    # that is not guaranteed.  Postpone periodic refitting until
                    # all class memories contain queried observations.
                    defer_periodic_refit = False
                    if strategy.cold_count == strategy.Reg_interval:
                        available_by_class = []
                        current_class = int(y_row[0])
                        for cls in range(strategy.n_class):
                            available = len(strategy.X_memory_collection[cls]) + len(strategy.X_label_collection[cls])
                            if cls == current_class:
                                available += 1
                            available_by_class.append(available)
                        if min(available_by_class) == 0:
                            defer_periodic_refit = True
                    if defer_periodic_refit:
                        model = dsa_query_without_periodic_refit(strategy, x_row, y_row, model)
                    else:
                        selected, model = strategy.evaluation(x_row, y_row, model)
                        if int(selected) != 1:
                            raise RuntimeError("DSAAI candidate/evaluation mismatch")
                    cls = int(y_row[0])
                    strategy.X_memory_collection[cls] = (
                        strategy.X_memory_collection[cls] + [x_row[0].copy()]
                    )[-strategy.memory_space :]
                    strategy.y_memory_collection[cls] = (
                        strategy.y_memory_collection[cls] + [cls]
                    )[-strategy.memory_space :]
                    queried.add(index)
                    reasons[index] = "dsa_ai"
                    acquisitions.append({"row_index": index, "reason": "dsa_ai"})
                elif not candidate:
                    dsa_reject(strategy)

        elapsed = time.perf_counter() - started
        metrics = metric_row(y, predictions, scores)
        summary = {
            "method": method, "dataset": dataset, "budget": budget, "seed": seed,
            "num_samples": N, "target_total_labels": target, "init_labels": init_count,
            "labels_used": len(queried), "label_cost_ratio": len(queried) / float(N),
            "elapsed_seconds": elapsed, "status": "ok", "error": "",
        }
        summary.update(metrics)
        prediction_frame = pd.DataFrame({
            "row_index": np.arange(N), "y_true": y, "pred": predictions,
            "prob_1": scores, "queried": [int(index in queried) for index in range(N)],
            "reason": [reasons.get(index, "") for index in range(N)],
        })
        prediction_frame.to_csv(str(prefix) + "_predictions.csv", index=False)
        acquisition_frame = pd.DataFrame(acquisitions)
        if len(acquisition_frame):
            acquisition_frame = acquisition_frame.sort_values("row_index")
        acquisition_frame.to_csv(str(prefix) + "_acquisitions.csv", index=False)
        pd.DataFrame([summary]).to_csv(summary_path, index=False)
        with open(str(prefix) + "_command.json", "w", encoding="utf-8") as handle:
            json.dump({"method": method, "dataset": dataset, "budget": budget, "seed": seed,
                       "init_labels": init_labels, "strict_total_budget": True}, handle, indent=2)
        return summary
    except Exception as exc:
        summary = {
            "method": method, "dataset": dataset, "budget": budget, "seed": seed,
            "status": "failed", "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        }
        pd.DataFrame([summary]).to_csv(summary_path, index=False)
        return summary


def completed_summary(task):
    method, dataset, budget, seed, _, _, output_value = task
    path = Path(str(output_prefix(Path(output_value), method, budget, dataset, seed)) + "_summary.csv")
    if not path.exists():
        return None
    frame = pd.read_csv(str(path))
    if len(frame) == 1 and str(frame.iloc[0].get("status", "")) == "ok":
        return frame.iloc[0].to_dict()
    return None


def write_aggregate(output_root):
    paths = sorted(output_root.rglob("seed_*_summary.csv"))
    rows = pd.concat([pd.read_csv(str(path)) for path in paths], ignore_index=True, sort=False) if paths else pd.DataFrame()
    if len(rows):
        rows = rows.drop_duplicates(["method", "dataset", "budget", "seed"], keep="last")
        rows = rows.sort_values(["method", "dataset", "budget", "seed"])
    rows.to_csv(output_root / "summary_all.csv", index=False)
    rows.loc[rows.get("status", pd.Series(dtype=str)) != "ok"].to_csv(output_root / "summary_failures.csv", index=False)
    okay = rows.loc[rows.get("status", pd.Series(dtype=str)) == "ok"].copy()
    if len(okay):
        columns = METRICS + ["label_cost_ratio", "labels_used", "elapsed_seconds"]
        aggregate = okay.groupby(["method", "dataset", "budget"])[columns].agg(["mean", "std"])
        aggregate.columns = ["%s_%s" % pair for pair in aggregate.columns]
        aggregate.reset_index().to_csv(output_root / "summary_by_dataset_mean_std.csv", index=False)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="all")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--budget", type=float, default=0.2)
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--init-labels", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--output-dir", default="DataAnalyze/AwesomeOL_strict_b20")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    methods = parse_items(args.methods, METHODS)
    datasets = parse_items(args.datasets, DATASETS)
    seeds = parse_seeds(args.seeds)
    output_root = (ROOT / args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (method, dataset, args.budget, seed, args.init_labels, args.max_rows, str(output_root))
        for method in methods for dataset in datasets for seed in seeds
    ]
    pending = tasks if args.rerun else [task for task in tasks if completed_summary(task) is None]
    print("tasks=%d pending=%d workers=%d output=%s" % (len(tasks), len(pending), args.workers, output_root), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(run_one, task): task for task in pending}
        for future in as_completed(futures):
            result = future.result()
            print("[%s] %s %s seed=%s labels=%s cost=%s" % (
                result.get("status"), result.get("method"), result.get("dataset"), result.get("seed"),
                result.get("labels_used", "?"),
                ("%.4f" % result["label_cost_ratio"]) if "label_cost_ratio" in result else "?",
            ), flush=True)
            failures += int(result.get("status") != "ok")
            write_aggregate(output_root)
    rows = write_aggregate(output_root)
    expected = len(tasks)
    keys = rows.loc[rows.get("status", pd.Series(dtype=str)) == "ok", ["method", "dataset", "budget", "seed"]]
    selected = keys[
        keys.method.isin(methods) & keys.dataset.isin(datasets)
        & np.isclose(keys.budget.astype(float), args.budget) & keys.seed.astype(int).isin(seeds)
    ]
    print("complete=%d/%d failures=%d" % (len(selected), expected, failures), flush=True)
    return 0 if len(selected) == expected and failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
