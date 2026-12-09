"""Statistical testing and paper table generation for ReHedge & baselines.

Implements the exact statistical protocol in Main Paper Section 'Metrics and
statistical analysis' and Appendix D.4:
  - Seeds {0, 1, 2, 3, 4} are averaged within each method, stream, and budget,
    except deterministic DBAL which is deduplicated to one effective run per
    stream-budget cell.
  - Across the 14 paired stream-level observations:
    * Two-sided Wilcoxon signed-rank tests compare ReHedge against each baseline,
      with Holm step-down correction across the six comparisons per metric/budget.
    * Friedman chi-square tests and descriptive mean ranks compare all systems.
  - Also summarizes ReHedge matched-cost, acquisition ablation, learner ablation
    (including Holm-corrected paired Wilcoxon vs. Fixed-uniform heads), and
    2x2 joint ablation tables when present under `--results_dir`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.protocol import BENCHMARK_STREAMS_14

STREAM_MAP = {ds: disp for disp, ds in BENCHMARK_STREAMS_14}
STREAM_ORDER = [disp for disp, _ in BENCHMARK_STREAMS_14]
METHOD_MAP = {
    "rehedge": "ReHedge",
    "acq_full": "ReHedge",
    "oale": "OALE",
    "cogdqs": "CogDQS",
    "bos": "BOS",
    "mtsgabl": "MTSGABL",
    "dbal": "DBAL",
    "dsaai": "DSAAI",
}
PAPER_METHODS = ["ReHedge", "OALE", "CogDQS", "BOS", "MTSGABL", "DBAL", "DSAAI"]


def holm_adjust(pvals: pd.Series) -> pd.Series:
    raw = pvals.to_numpy(dtype=float)
    order = np.argsort(raw)
    adj = np.empty_like(raw)
    running = 0.0
    m = len(raw)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * raw[idx])
        adj[idx] = min(1.0, running)
    return pd.Series(adj, index=pvals.index)


def load_normalized_runs(rehedge_csv: Path, awesome_csv: Path | None, official_csv: Path | None) -> pd.DataFrame:
    frames = []
    if rehedge_csv.exists():
        df = pd.read_csv(rehedge_csv)
        if "status" in df.columns:
            df = df[df["status"].astype(str) == "ok"].copy()
        df["method"] = "ReHedge"
        if "total_label_cost_ratio" in df.columns:
            df["label_cost_ratio"] = pd.to_numeric(df["total_label_cost_ratio"], errors="coerce")
        frames.append(df)

    for opt_csv in (awesome_csv, official_csv):
        if opt_csv is not None and opt_csv.exists():
            df = pd.read_csv(opt_csv)
            if "status" in df.columns:
                df = df[df["status"].astype(str) == "ok"].copy()
            df["method"] = df["method"].astype(str).str.lower().map(METHOD_MAP)
            df = df[df["method"].notna() & (df["method"] != "ReHedge")].copy()
            if "label_cost_ratio" not in df.columns and {"labels_used", "num_samples"}.issubset(df.columns):
                df["label_cost_ratio"] = pd.to_numeric(df["labels_used"]) / pd.to_numeric(df["num_samples"])
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    all_df = pd.concat(frames, ignore_index=True, sort=False)
    all_df["dataset"] = all_df["dataset"].astype(str).str.lower()
    all_df = all_df[all_df["dataset"].isin(STREAM_MAP)].copy()
    all_df["paper_stream"] = all_df["dataset"].map(STREAM_MAP)
    all_df["budget"] = pd.to_numeric(all_df["budget"], errors="raise").round(6)
    all_df["seed"] = pd.to_numeric(all_df["seed"], errors="raise").astype(int)
    for col in ("macro_f1", "auc", "minority_f1", "label_cost_ratio"):
        if col in all_df.columns:
            all_df[col] = pd.to_numeric(all_df[col], errors="coerce")

    # Deduplicate deterministic DBAL to 1 effective run per (dataset, budget)
    non_dbal = all_df[all_df["method"] != "DBAL"]
    dbal = all_df[all_df["method"] == "DBAL"].sort_values("seed").drop_duplicates(["dataset", "budget"])
    return pd.concat([non_dbal, dbal], ignore_index=True)


def analyze_main_comparison(runs: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_stream = (
        runs.groupby(["budget", "method", "paper_stream", "dataset"], as_index=False)[
            ["macro_f1", "auc", "label_cost_ratio"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    by_stream.columns = [
        "_".join(c for c in col if c) if isinstance(col, tuple) else col
        for col in by_stream.columns
    ]
    by_stream.to_csv(out_dir / "main_by_stream.csv", index=False)

    units = (
        runs.groupby(["budget", "method", "paper_stream"], as_index=False)[
            ["macro_f1", "auc", "label_cost_ratio"]
        ]
        .mean()
    )
    by_budget = (
        units.groupby(["budget", "method"], as_index=False)[["macro_f1", "auc", "label_cost_ratio"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    by_budget.columns = [
        "_".join(c for c in col if c) if isinstance(col, tuple) else col
        for col in by_budget.columns
    ]
    by_budget.to_csv(out_dir / "main_by_budget.csv", index=False)

    # Paired Wilcoxon + Holm correction & Friedman tests whenever >= 2 methods exist
    wilcoxon_rows = []
    friedman_rows = []
    rank_rows = []
    for b_val, b_grp in units.groupby("budget"):
        methods_present = [m for m in PAPER_METHODS if m in set(b_grp["method"])]
        if "ReHedge" not in methods_present or len(methods_present) < 2:
            continue
        for metric in ("macro_f1", "auc"):
            piv = b_grp.pivot(index="paper_stream", columns="method", values=metric).reindex(STREAM_ORDER)
            valid_methods = [m for m in methods_present if m in piv.columns and piv[m].notna().all()]
            if "ReHedge" not in valid_methods or len(valid_methods) < 2:
                continue

            sub = piv[valid_methods]
            # Average ranks (1 = best / highest)
            ranks = sub.apply(lambda row: rankdata(-row.to_numpy(dtype=float), method="average"), axis=1, result_type="expand")
            ranks.columns = valid_methods
            for m_name in valid_methods:
                rank_rows.append({
                    "budget": b_val,
                    "metric": metric,
                    "method": m_name,
                    "mean_value": float(sub[m_name].mean()),
                    "std_across_streams": float(sub[m_name].std(ddof=1)),
                    "avg_rank": float(ranks[m_name].mean()),
                })

            if len(valid_methods) >= 3:
                stat, p_f = friedmanchisquare(*[sub[m].to_numpy(dtype=float) for m in valid_methods])
                friedman_rows.append({
                    "budget": b_val,
                    "metric": metric,
                    "n_streams": int(len(sub)),
                    "k_methods": int(len(valid_methods)),
                    "friedman_chi2": float(stat),
                    "p_value": float(p_f),
                })

            batch_rows = []
            reh_vec = sub["ReHedge"].to_numpy(dtype=float)
            for base_m in [m for m in valid_methods if m != "ReHedge"]:
                base_vec = sub[base_m].to_numpy(dtype=float)
                diff = reh_vec - base_vec
                res = wilcoxon(diff, alternative="two-sided")
                batch_rows.append({
                    "budget": b_val,
                    "metric": metric,
                    "baseline": base_m,
                    "n_streams": int(len(sub)),
                    "rehedge_mean": float(reh_vec.mean()),
                    "baseline_mean": float(base_vec.mean()),
                    "mean_diff": float(diff.mean()),
                    "rehedge_wins": int((diff > 0).sum()),
                    "ties": int((diff == 0).sum()),
                    "losses": int((diff < 0).sum()),
                    "wilcoxon_stat": float(res.statistic),
                    "p_unadjusted": float(res.pvalue),
                })
            if batch_rows:
                bdf = pd.DataFrame(batch_rows)
                bdf["p_holm"] = holm_adjust(bdf["p_unadjusted"])
                wilcoxon_rows.extend(bdf.to_dict("records"))

    if wilcoxon_rows:
        pd.DataFrame(wilcoxon_rows).to_csv(out_dir / "wilcoxon_holm_vs_rehedge.csv", index=False)
    if friedman_rows:
        pd.DataFrame(friedman_rows).to_csv(out_dir / "friedman_tests.csv", index=False)
    if rank_rows:
        pd.DataFrame(rank_rows).to_csv(out_dir / "average_ranks.csv", index=False)


def analyze_ablations(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Acquisition ablation (Appendix Table 5 & Figure 3a)
    acq_csv = results_dir / "acquisition_ablation" / "summary_all.csv"
    if acq_csv.exists():
        df = pd.read_csv(acq_csv)
        s_means = df.groupby(["acquisition_variant", "paper_stream"], as_index=False)[
            ["macro_f1", "auc", "minority_f1", "composition_error"]
        ].mean()
        agg = s_means.groupby("acquisition_variant")[
            ["macro_f1", "auc", "minority_f1", "composition_error"]
        ].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c for c in col if c) if isinstance(col, tuple) else col for col in agg.columns]
        agg.to_csv(out_dir / "appendix_table5_acquisition_ablation.csv", index=False)

    # Learner ablation + Wilcoxon/Holm vs fixed_uniform_heads (Appendix Table 6 & Figure 3b)
    lrn_csv = results_dir / "learner_ablation" / "summary_all.csv"
    if lrn_csv.exists():
        df = pd.read_csv(lrn_csv)
        s_means = df.groupby(["learner_profile", "paper_stream"], as_index=False)[
            ["macro_f1", "auc", "minority_f1", "elapsed_seconds"]
        ].mean()
        agg = s_means.groupby("learner_profile")[
            ["macro_f1", "auc", "minority_f1", "elapsed_seconds"]
        ].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c for c in col if c) if isinstance(col, tuple) else col for col in agg.columns]
        agg.to_csv(out_dir / "appendix_table6_learner_ablation.csv", index=False)

        if {"full", "fixed_uniform_heads"}.issubset(set(s_means["learner_profile"])):
            rows = []
            for metric in ("macro_f1", "auc", "minority_f1"):
                piv = s_means.pivot(index="paper_stream", columns="learner_profile", values=metric)
                if len(piv) >= 6 and piv[["full", "fixed_uniform_heads"]].notna().all().all():
                    diff = (piv["full"] - piv["fixed_uniform_heads"]).to_numpy(dtype=float)
                    res = wilcoxon(diff, alternative="two-sided")
                    rows.append({
                        "metric": metric,
                        "n_streams": int(len(piv)),
                        "full_mean": float(piv["full"].mean()),
                        "fixed_uniform_mean": float(piv["fixed_uniform_heads"].mean()),
                        "mean_diff": float(diff.mean()),
                        "full_wins": int((diff > 0).sum()),
                        "p_unadjusted": float(res.pvalue),
                    })
            if rows:
                wdf = pd.DataFrame(rows)
                wdf["p_holm"] = holm_adjust(wdf["p_unadjusted"])
                wdf.to_csv(out_dir / "learner_full_vs_fixed_uniform_wilcoxon.csv", index=False)

    # Joint 2x2 ablation (Appendix Table 7)
    jnt_csv = results_dir / "joint_ablation" / "summary_all.csv"
    if jnt_csv.exists():
        df = pd.read_csv(jnt_csv)
        s_means = df.groupby(["cell", "paper_stream"], as_index=False)[["macro_f1", "auc"]].mean()
        agg = s_means.groupby("cell")[["macro_f1", "auc"]].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c for c in col if c) if isinstance(col, tuple) else col for col in agg.columns]
        agg.to_csv(out_dir / "appendix_table7_joint_ablation.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical tests and build summary tables.")
    parser.add_argument("--results_dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--rehedge_csv", type=Path, default=None)
    parser.add_argument("--awesome_csv", type=Path, default=None)
    parser.add_argument("--official_csv", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    args = parser.parse_args()

    res_dir = args.results_dir.resolve()
    out_dir = (args.output_dir or (res_dir / "tables")).resolve()
    reh_csv = args.rehedge_csv or (res_dir / "main" / "summary_all.csv")
    awe_csv = args.awesome_csv or (res_dir / "baselines" / "awesome" / "summary_all.csv")
    off_csv = args.official_csv or (res_dir / "baselines" / "official" / "summary_all.csv")

    runs = load_normalized_runs(reh_csv, awe_csv, off_csv)
    if not runs.empty:
        analyze_main_comparison(runs, out_dir)
    analyze_ablations(res_dir, out_dir)
    print(f"[ok] Wrote statistical summaries and tables to {out_dir}")


if __name__ == "__main__":
    main()
