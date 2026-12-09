"""Unified experiment runner for reproducing all ReHedge experiments in the paper:
  - main                : Main (10%, 20%) & Restrictive-Budget (3%, 5%) runs (Table 1, Fig 2, App Tables 3-4)
  - matched_cost        : Matched-Cost runs against BOS, DBAL, and MTSGABL at nominal 10% (Table 2)
  - acquisition_ablation: Acquisition component & policy ablations at 10% (Fig 3a, App Table 5)
  - diagnostics         : Controlled single-seed trajectory diagnostics at 10% (App Fig 1, App Sec F.1)
  - learner_ablation    : Shared purchase-sequence learner & fixed-uniform ablations at 10% (Fig 3b, App Table 6)
  - joint_ablation      : End-to-end 2x2 Acquisition x Learner ablations at 10% (App Table 7)
  - all                 : Run all suites in dependency order and write aggregated summary tables
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.protocol import (
    ABLATION_BUDGET,
    ACQUISITION_ABLATION_VARIANTS,
    BENCHMARK_STREAMS_14,
    DIAGNOSTIC_STREAMS_2,
    MAIN_BUDGETS,
    SEEDS,
)


def parse_csv_list(text: str, cast=str) -> list:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def execute_single_task(task: dict[str, Any]) -> dict[str, Any]:
    if task["device"] == "cpu":
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    import torch
    if task["device"] == "cpu":
        torch.set_num_threads(1)
    import main_al

    parser = main_al.build_arg_parser()
    cli = [
        "--data_dir", str(REPO_ROOT / "datasets"),
        "--output_dir", str(task["run_dir"]),
        "--metrics_stride", str(task["metrics_stride"]),
        "--init_labels", "20",
        "--total_budget_includes_init",
        "--hidden_layers", "20",
        "--hidden_size", "128",
        "--beta", "0.99",
        "--penalty_gamma", "0.5",
        "--smoothing_s", "0.2",
        "--window_size", "10",
        "--smote_n", "3",
        "--lr", "0.001",
        "--device", str(task["device"]),
    ]
    if not task.get("log_predictions", False):
        cli.append("--no_prediction_log")
    cli.append("--no_batch_timing")
    if task.get("max_rows") is not None:
        cli += ["--max_rows", str(task["max_rows"])]
    if task.get("query_replay_file") is not None:
        cli += ["--query_replay_file", str(task["query_replay_file"])]

    args = parser.parse_args(cli)
    summary = main_al.run_one(
        args,
        task["acquisition_variant"],
        task["dataset"],
        float(task["budget"]),
        int(task["seed"]),
        learner_profile=task.get("learner_profile", "full"),
        output_variant=task["output_variant"],
    )

    # Optional offline minority-prior composition-tracking error when prediction log is enabled
    comp_err = float("nan")
    prefix = Path(task["run_dir"]) / task["output_variant"] / f"budget_{main_al.budget_name(float(task['budget']))}" / task["dataset"] / f"seed_{task['seed']}"
    pred_csv = Path(str(prefix) + "_predictions.csv")
    if task.get("compute_composition_error", False) and pred_csv.exists():
        pdf = pd.read_csv(pred_csv, usecols=["row_index", "y_true", "prior_hat_0", "prior_hat_1"]).sort_values("row_index")
        y_arr = pdf["y_true"].to_numpy(dtype=np.int64)
        c0 = np.cumsum(y_arr == 0)
        c1 = np.cumsum(y_arr == 1)
        tot = np.arange(1, len(y_arr) + 1, dtype=float)
        min_is_zero = c0 <= c1
        true_min_ratio = np.where(min_is_zero, c0 / tot, c1 / tot)
        est_min_ratio = np.where(
            min_is_zero,
            pdf["prior_hat_0"].to_numpy(dtype=float),
            pdf["prior_hat_1"].to_numpy(dtype=float),
        )
        comp_err = float(np.mean(np.abs(est_min_ratio - true_min_ratio)))

    if task.get("diag_flat_csv") and pred_csv.exists():
        met_csv = Path(str(prefix) + "_metrics.csv")
        if met_csv.exists():
            p_df = pd.read_csv(pred_csv)[["row_index", "y_true", "prior_hat_0", "prior_hat_1", "query_probability", "queried", "reason"]]
            m_df = pd.read_csv(met_csv)[["row_index", "labels_acquired", "tokens"]]
            merged = p_df.merge(m_df, on="row_index", how="inner", validate="one_to_one").sort_values("row_index").reset_index(drop=True)
            merged.insert(0, "t", merged["row_index"].astype(int) + 1)
            flat_dest = Path(task["diag_flat_csv"])
            flat_dest.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(flat_dest, index=False)

    return {
        **summary,
        "suite": task["suite"],
        "paper_stream": task.get("paper_stream", task["dataset"]),
        "matched_to": task.get("matched_to", ""),
        "cell": task.get("cell", ""),
        "composition_error": comp_err,
    }


def run_task_batch(tasks: list[dict[str, Any]], workers: int) -> pd.DataFrame:
    if not tasks:
        return pd.DataFrame()
    records = []
    if workers <= 1:
        for t in tasks:
            records.append(execute_single_task(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(execute_single_task, t) for t in tasks]
            for fut in as_completed(futs):
                records.append(fut.result())
    df = pd.DataFrame(records)
    # Enforce Proposition 2 budget gate on all non-replay runs
    non_replay = df[df["query_replay"] == 0]
    if not non_replay.empty:
        gaps = non_replay["labels_used"] - non_replay["target_total_labels"]
        if not gaps.isin([-1, 0]).all():
            bad = non_replay[~gaps.isin([-1, 0])][["suite", "dataset", "budget", "seed", "labels_used", "target_total_labels"]]
            raise RuntimeError(f"One-label-tight budget settlement gate violated:\n{bad}")
    return df


def build_streams(filter_names: str | None) -> list[tuple[str, str]]:
    if not filter_names or filter_names == "all":
        return BENCHMARK_STREAMS_14
    wanted = {s.strip().lower() for s in filter_names.split(",") if s.strip()}
    selected = [
        (disp, ds) for disp, ds in BENCHMARK_STREAMS_14
        if disp.lower() in wanted or ds.lower() in wanted
    ]
    if not selected:
        raise ValueError(f"No benchmark streams matched --datasets={filter_names!r}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce ReHedge paper experiments.")
    parser.add_argument(
        "--suite",
        default="main",
        choices=[
            "all",
            "main",
            "matched_cost",
            "acquisition_ablation",
            "diagnostics",
            "learner_ablation",
            "joint_ablation",
        ],
    )
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--datasets", default="all", help="Comma list of paper/CSV stream names or 'all'.")
    parser.add_argument("--budgets", default="0.03,0.05,0.10,0.20", help="Budgets for --suite main.")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma list of seeds.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--max_rows", type=int, default=None, help="Optional row cap for quick smoke tests.")
    args = parser.parse_args()

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    streams = build_streams(args.datasets)
    seeds = parse_csv_list(args.seeds, int)
    budgets = parse_csv_list(args.budgets, float)

    suites = (
        ["main", "matched_cost", "acquisition_ablation", "diagnostics", "learner_ablation", "joint_ablation"]
        if args.suite == "all"
        else [args.suite]
    )

    if "main" in suites:
        tasks = [
            {
                "suite": "main",
                "paper_stream": disp,
                "dataset": ds,
                "budget": b,
                "seed": s,
                "acquisition_variant": "acq_full",
                "learner_profile": "full",
                "output_variant": "rehedge",
                "metrics_stride": 100,
                "log_predictions": np.isclose(b, ABLATION_BUDGET),
                "compute_composition_error": np.isclose(b, ABLATION_BUDGET),
                "run_dir": out_root / "main" / "runs",
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for b in budgets
            for disp, ds in streams
            for s in seeds
        ]
        df_main = run_task_batch(tasks, args.workers).sort_values(["budget", "paper_stream", "seed"])
        (out_root / "main").mkdir(parents=True, exist_ok=True)
        df_main.to_csv(out_root / "main" / "summary_all.csv", index=False)
        by_stream = df_main.groupby(["budget", "paper_stream", "dataset"], as_index=False)[["macro_f1", "auc", "minority_f1", "total_label_cost_ratio", "elapsed_seconds"]].mean()
        by_stream.to_csv(out_root / "main" / "table1_and_low_budget_by_stream.csv", index=False)
        print(f"[ok] main suite: {len(df_main)} runs -> {out_root / 'main' / 'summary_all.csv'}")

    if "matched_cost" in suites:
        targets = pd.read_csv(REPO_ROOT / "configs" / "matched_cost_targets.csv")
        wanted_ds = {ds for _, ds in streams}
        targets = targets[targets["dataset"].isin(wanted_ds) & targets["seed"].isin(seeds)].copy()
        tasks = [
            {
                "suite": "matched_cost",
                "matched_to": str(r["matched_to"]),
                "paper_stream": str(r["paper_stream"]),
                "dataset": str(r["dataset"]),
                "budget": float(r["target_budget_ratio"]),
                "seed": int(r["seed"]),
                "acquisition_variant": "acq_full",
                "learner_profile": "full",
                "output_variant": f"matched_{str(r['matched_to']).lower()}",
                "metrics_stride": 100,
                "log_predictions": False,
                "run_dir": out_root / "matched_cost" / "runs",
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for _, r in targets.iterrows()
        ]
        df_mc = run_task_batch(tasks, args.workers).sort_values(["matched_to", "paper_stream", "seed"])
        (out_root / "matched_cost").mkdir(parents=True, exist_ok=True)
        df_mc.to_csv(out_root / "matched_cost" / "summary_all.csv", index=False)
        mc_agg = (
            df_mc.groupby(["matched_to", "paper_stream"], as_index=False)[["macro_f1", "auc", "total_label_cost_ratio"]]
            .mean()
            .groupby("matched_to", as_index=False)[["total_label_cost_ratio", "macro_f1", "auc"]]
            .mean()
        )
        mc_agg.to_csv(out_root / "matched_cost" / "table2_rehedge_matched_summary.csv", index=False)
        print(f"[ok] matched_cost suite: {len(df_mc)} runs -> {out_root / 'matched_cost' / 'summary_all.csv'}")

    if "acquisition_ablation" in suites:
        tasks = [
            {
                "suite": "acquisition_ablation",
                "paper_stream": disp,
                "dataset": ds,
                "budget": ABLATION_BUDGET,
                "seed": s,
                "acquisition_variant": var,
                "learner_profile": "full",
                "output_variant": var,
                "metrics_stride": 100,
                "log_predictions": True,
                "compute_composition_error": True,
                "run_dir": out_root / "acquisition_ablation" / "runs",
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for var, _ in ACQUISITION_ABLATION_VARIANTS
            for disp, ds in streams
            for s in seeds
        ]
        df_acq = run_task_batch(tasks, args.workers).sort_values(["acquisition_variant", "paper_stream", "seed"])
        (out_root / "acquisition_ablation").mkdir(parents=True, exist_ok=True)
        df_acq.to_csv(out_root / "acquisition_ablation" / "summary_all.csv", index=False)
        print(f"[ok] acquisition_ablation suite: {len(df_acq)} runs -> {out_root / 'acquisition_ablation' / 'summary_all.csv'}")

    if "diagnostics" in suites:
        diag_variants = [("acq_full", "full"), ("acq_no_prior_safe", "nofloor"), ("acq_no_ipw", "noipw")]
        tasks = [
            {
                "suite": "diagnostics",
                "paper_stream": ds,
                "dataset": ds,
                "budget": ABLATION_BUDGET,
                "seed": 0,
                "acquisition_variant": var,
                "learner_profile": "full",
                "output_variant": f"diag_{tag}",
                "metrics_stride": 1,
                "log_predictions": True,
                "compute_composition_error": True,
                "diag_flat_csv": out_root / "diagnostics" / f"{ds}_{tag}.csv",
                "run_dir": out_root / "diagnostics" / "runs",
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for ds in DIAGNOSTIC_STREAMS_2
            for var, tag in diag_variants
        ]
        df_diag = run_task_batch(tasks, min(args.workers, 6))
        (out_root / "diagnostics").mkdir(parents=True, exist_ok=True)
        df_diag.to_csv(out_root / "diagnostics" / "summary_all.csv", index=False)
        print(f"[ok] diagnostics suite: {len(df_diag)} runs -> {out_root / 'diagnostics' / 'summary_all.csv'}")

    if "learner_ablation" in suites:
        # Ensure acq_full purchase logs exist for exact sequence replay
        import main_al
        b_tag = main_al.budget_name(ABLATION_BUDGET)
        acq_run_dir = out_root / "acquisition_ablation" / "runs"
        main_run_dir = out_root / "main" / "runs"

        def find_replay_csv(ds_name: str, seed_val: int) -> Path:
            p1 = acq_run_dir / "acq_full" / f"budget_{b_tag}" / ds_name / f"seed_{seed_val}_acquisitions.csv"
            if p1.exists():
                return p1
            p2 = main_run_dir / "rehedge" / f"budget_{b_tag}" / ds_name / f"seed_{seed_val}_acquisitions.csv"
            if p2.exists():
                return p2
            return p1

        missing_sources = [
            {
                "suite": "learner_ablation_source",
                "paper_stream": disp,
                "dataset": ds,
                "budget": ABLATION_BUDGET,
                "seed": s,
                "acquisition_variant": "acq_full",
                "learner_profile": "full",
                "output_variant": "acq_full",
                "metrics_stride": 100,
                "log_predictions": False,
                "run_dir": acq_run_dir,
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for disp, ds in streams
            for s in seeds
            if not find_replay_csv(ds, s).exists()
        ]
        if missing_sources:
            run_task_batch(missing_sources, args.workers)

        replay_profiles = [
            "plain_single",
            "multihead_hedge",
            "hedge_balanced_replay",
            "hedge_minority_penalty",
            "fixed_uniform_heads",
            "full",
        ]
        tasks = [
            {
                "suite": "learner_ablation",
                "paper_stream": disp,
                "dataset": ds,
                "budget": ABLATION_BUDGET,
                "seed": s,
                "acquisition_variant": "acq_full",
                "learner_profile": prof,
                "output_variant": f"learner_{prof}",
                "query_replay_file": find_replay_csv(ds, s),
                "metrics_stride": 100,
                "log_predictions": False,
                "run_dir": out_root / "learner_ablation" / "runs",
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for prof in replay_profiles
            for disp, ds in streams
            for s in seeds
        ]
        df_lrn = run_task_batch(tasks, args.workers).sort_values(["learner_profile", "paper_stream", "seed"])
        (out_root / "learner_ablation").mkdir(parents=True, exist_ok=True)
        df_lrn.to_csv(out_root / "learner_ablation" / "summary_all.csv", index=False)
        print(f"[ok] learner_ablation suite: {len(df_lrn)} runs -> {out_root / 'learner_ablation' / 'summary_all.csv'}")

    if "joint_ablation" in suites:
        cells = [
            ("uncertainty_plain_single", "acq_uncertainty_tokens", "plain_single"),
            ("full_plain_single", "acq_full", "plain_single"),
            ("uncertainty_full", "acq_uncertainty_tokens", "full"),
            ("full_full", "acq_full", "full"),
        ]
        tasks = [
            {
                "suite": "joint_ablation",
                "cell": cell_name,
                "paper_stream": disp,
                "dataset": ds,
                "budget": ABLATION_BUDGET,
                "seed": s,
                "acquisition_variant": acq_v,
                "learner_profile": lrn_p,
                "output_variant": f"joint_{cell_name}",
                "metrics_stride": 100,
                "log_predictions": False,
                "run_dir": out_root / "joint_ablation" / "runs",
                "device": args.device,
                "max_rows": args.max_rows,
            }
            for cell_name, acq_v, lrn_p in cells
            for disp, ds in streams
            for s in seeds
        ]
        df_jnt = run_task_batch(tasks, args.workers).sort_values(["cell", "paper_stream", "seed"])
        (out_root / "joint_ablation").mkdir(parents=True, exist_ok=True)
        df_jnt.to_csv(out_root / "joint_ablation" / "summary_all.csv", index=False)
        print(f"[ok] joint_ablation suite: {len(df_jnt)} runs -> {out_root / 'joint_ablation' / 'summary_all.csv'}")


if __name__ == "__main__":
    main()
