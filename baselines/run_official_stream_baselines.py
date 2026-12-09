"""Run protocol-audited BOS and DBAL baselines on the ReHedge ARFF streams."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable


METHODS = ("bos", "dbal")


def java_executable() -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / f"java{suffix}"
        if candidate.exists():
            return candidate
    located = shutil.which("java")
    if located:
        return Path(located)
    raise FileNotFoundError("Java was not found. Install JDK 17 and set JAVA_HOME.")


def parse_list(text: str, cast=str) -> list:
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if cast is int and "-" in part:
            start, end = part.split("-", 1)
            values.extend(range(int(start), int(end) + 1))
        else:
            values.append(cast(part))
    return values


def budget_name(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def find_single_directory(path: Path) -> Path:
    directories = [item for item in path.iterdir() if item.is_dir()]
    if len(directories) != 1:
        raise RuntimeError(f"Expected one source directory under {path}, found {directories}")
    return directories[0]


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {row["dataset"]: row for row in rows}


def f1(tp: float, fp: float, fn: float) -> float:
    denominator = 2.0 * tp + fp + fn
    return 0.0 if denominator <= 0.0 else 2.0 * tp / denominator


def recall(tp: float, fn: float) -> float:
    denominator = tp + fn
    return 0.0 if denominator <= 0.0 else tp / denominator


def metrics_from_moa(row: dict[str, str], class_0: int, class_1: int) -> dict[str, float | int | str]:
    cm00 = float(row["CM[0][0]"])
    cm01 = float(row["CM[0][1]"])
    cm10 = float(row["CM[1][0]"])
    cm11 = float(row["CM[1][1]"])

    true_pred_error = abs(cm00 + cm01 - class_0) + abs(cm10 + cm11 - class_1)
    pred_true_error = abs(cm00 + cm10 - class_0) + abs(cm01 + cm11 - class_1)
    if pred_true_error <= true_pred_error:
        # MOA's evaluator stores confusionMatrix[prediction][truth].
        true0_pred0, true0_pred1 = cm00, cm10
        true1_pred0, true1_pred1 = cm01, cm11
        orientation = "prediction_by_truth"
        count_error = pred_true_error
    else:
        true0_pred0, true0_pred1 = cm00, cm01
        true1_pred0, true1_pred1 = cm10, cm11
        orientation = "truth_by_prediction"
        count_error = true_pred_error

    if count_error > 1e-6:
        raise RuntimeError(
            f"Confusion matrix does not match manifest counts: error={count_error}"
        )

    f1_0 = f1(true0_pred0, true1_pred0, true0_pred1)
    f1_1 = f1(true1_pred1, true0_pred1, true1_pred0)
    recall_0 = recall(true0_pred0, true0_pred1)
    recall_1 = recall(true1_pred1, true1_pred0)
    minority_class = 0 if class_0 <= class_1 else 1
    return {
        "acc": (true0_pred0 + true1_pred1) / max(class_0 + class_1, 1),
        "macro_f1": 0.5 * (f1_0 + f1_1),
        "minority_f1": f1_0 if minority_class == 0 else f1_1,
        "minority_recall": recall_0 if minority_class == 0 else recall_1,
        "balanced_acc": 0.5 * (recall_0 + recall_1),
        "auc": float(row["PMAUC"]),
        "minority_class": minority_class,
        "confusion_orientation": orientation,
    }


def read_last_csv_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No result rows in {path}")
    return rows[-1]


def load_existing(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_summary(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_task(
    method: str,
    arff_path: Path,
    output_path: Path,
    num_samples: int,
    budget: float,
    seed: int,
    grace_labels: int,
) -> str:
    evaluator = f"(ALMultiClassImbalancedPerformanceEvaluator -w {num_samples})"
    stream = f'(ArffFileStream -f "{arff_path}" -c -1)'
    if method == "bos":
        learner = (
            f"(rehedge.baselines.SeededALRandom -x {seed + 1} "
            "-l (moa.classifiers.meta.imbalanced.BudgetImbalancedOversampling "
            f"-l moa.classifiers.trees.HDVFDT -b {budget:.12g}) "
            f"-b (moa.classifiers.active.budget.FixedBM -b {budget:.12g}))"
        )
    elif method == "dbal":
        active_horizon = max(num_samples - grace_labels, 1)
        target_total = int(math.floor(budget * num_samples + 1e-12))
        active_budget = max(target_total - grace_labels, 0) / active_horizon
        max_budget = min(2.0 * active_budget, 1.0)
        learner = (
            "(moa.classifiers.active.DBAL -l moa.classifiers.trees.HoeffdingTree "
            f"-g {grace_labels} -q 100 -r 50 -m {active_budget:.12g} "
            f"-t 0.8 -f Default -z {max_budget:.12g})"
        )
    else:
        raise ValueError(method)
    return (
        "moa.tasks.meta.ALPrequentialEvaluationTask "
        f"-e {evaluator} -s {stream} -l {learner} "
        f"-i {num_samples} -f {num_samples} -d \"{output_path}\""
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="bos,dbal")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--budgets", default="0.03,0.05,0.1")
    parser.add_argument("--seeds", default="0-4", help="BOS seeds; DBAL is deterministic and runs seed 0 once.")
    parser.add_argument("--grace-labels", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("results/baselines/official"))
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("baselines/external/data/arff/manifest.csv"),
    )
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parents[1]
    manifest_path = args.manifest_path
    if not manifest_path.is_absolute():
        manifest_path = workspace / manifest_path
    manifest = read_manifest(manifest_path)
    datasets = list(manifest) if args.datasets == "all" else parse_list(args.datasets)
    methods = parse_list(args.methods)
    budgets = parse_list(args.budgets, float)
    seeds = parse_list(args.seeds, int)
    unknown_methods = sorted(set(methods) - set(METHODS))
    unknown_datasets = sorted(set(datasets) - set(manifest))
    if unknown_methods or unknown_datasets:
        raise ValueError(f"Unknown methods={unknown_methods} datasets={unknown_datasets}")

    bos_root = find_single_directory(workspace / "baselines/external/official/BOS")
    fat_jar = bos_root / "budgetbasedoversampling-1.0-jar-with-dependencies.jar"
    agent = bos_root / "sizeofag-1.0.4.jar"
    wrapper = workspace / "baselines/external/build/seed-wrapper/rehedge-baseline-wrappers.jar"
    dbal_thin = workspace / "baselines/external/build/dbal-thin/DBAL-official-thin.jar"
    java = java_executable()
    for required in (fat_jar, agent, wrapper, dbal_thin, java):
        if not required.exists():
            raise FileNotFoundError(required)

    summary_path = args.output_dir / "summary_all.csv"
    rows = load_existing(summary_path)
    completed = {
        (row["method"], row["dataset"], round(float(row["budget"]), 10), int(row["seed"]))
        for row in rows
        if row.get("status") == "ok"
    }

    for method in methods:
        method_seeds = seeds if method == "bos" else [0]
        classpath = os.pathsep.join(
            [str(wrapper), str(fat_jar)]
            if method == "bos"
            else [str(dbal_thin), str(fat_jar)]
        )
        for budget in budgets:
            for dataset in datasets:
                metadata = manifest[dataset]
                num_samples = int(metadata["num_samples"])
                class_0 = int(metadata["class_0"])
                class_1 = int(metadata["class_1"])
                target_total = int(math.floor(budget * num_samples + 1e-12))
                grace = min(args.grace_labels, target_total) if method == "dbal" else 0
                for seed in method_seeds:
                    key = (method, dataset, round(float(budget), 10), seed)
                    if key in completed and not args.rerun:
                        continue
                    raw_dir = args.output_dir / "raw" / method / f"budget_{budget_name(budget)}" / dataset
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    raw_path = raw_dir / f"seed_{seed}.csv"
                    stdout_path = raw_dir / f"seed_{seed}_stdout.txt"
                    command_path = raw_dir / f"seed_{seed}_command.json"
                    if raw_path.exists():
                        raw_path.unlink()

                    task = build_task(
                        method=method,
                        arff_path=Path(metadata["arff_path"]),
                        output_path=raw_path.resolve(),
                        num_samples=num_samples,
                        budget=budget,
                        seed=seed,
                        grace_labels=grace,
                    )
                    command = [
                        str(java),
                        "-Xms512m",
                        "-Xmx4g",
                        f"-javaagent:{agent}",
                        "-cp",
                        classpath,
                        "moa.DoTask",
                        task,
                    ]
                    command_path.write_text(
                        json.dumps({"command": command, "task": task}, indent=2),
                        encoding="utf-8",
                    )
                    started = time.perf_counter()
                    result = subprocess.run(
                        command,
                        cwd=workspace,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                    elapsed = time.perf_counter() - started
                    stdout_path.write_text(result.stdout, encoding="utf-8")

                    base = {
                        "method": method,
                        "dataset": dataset,
                        "budget": budget,
                        "seed": seed,
                        "deterministic": int(method == "dbal"),
                        "num_samples": num_samples,
                        "target_total_labels": target_total,
                        "grace_labels": grace,
                        "elapsed_seconds": elapsed,
                        "raw_path": str(raw_path.resolve()),
                        "command_path": str(command_path.resolve()),
                    }
                    if result.returncode != 0 or not raw_path.exists():
                        row = {
                            **base,
                            "status": "failed",
                            "error": f"returncode={result.returncode}",
                        }
                    else:
                        moa_row = read_last_csv_row(raw_path)
                        metrics = metrics_from_moa(moa_row, class_0, class_1)
                        reported_labels = int(round(float(moa_row["Abs Number of Label Acquisitions"])))
                        total_labels = reported_labels + grace
                        row = {
                            **base,
                            **metrics,
                            "reported_active_labels": reported_labels,
                            "labels_used": total_labels,
                            "label_cost_ratio": total_labels / num_samples,
                            "target_gap": total_labels - target_total,
                            "status": "ok",
                            "error": "",
                        }
                        completed.add(key)
                    rows = [
                        old
                        for old in rows
                        if (
                            old["method"],
                            old["dataset"],
                            round(float(old["budget"]), 10),
                            int(old["seed"]),
                        )
                        != key
                    ]
                    rows.append(row)
                    write_summary(summary_path, rows)
                    print(
                        f"[{row['status']}] {method} {dataset} budget={budget:g} seed={seed} "
                        f"labels={row.get('labels_used', 'NA')} elapsed={elapsed:.2f}s",
                        flush=True,
                    )

    print(f"Wrote {len(rows)} rows to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
