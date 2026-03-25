#!/usr/bin/env python3
"""Learning curves, strategy comparison, data-efficiency summary from metrics_summary.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import numpy as np

from al_common import al_dir, project_root, write_json


def samples_to_reach_target(
    history: list[dict[str, Any]],
    metric_key: str,
    target: float,
) -> int | None:
    """Estimate n_labeled to reach metric >= target (linear interpolation between checkpoints)."""
    pts = sorted(
        ((int(h["n_labeled"]), float(h[metric_key])) for h in history if metric_key in h),
        key=lambda x: x[0],
    )
    if not pts:
        return None
    for n, v in pts:
        if v >= target:
            return int(n)
    for i in range(len(pts) - 1):
        n0, v0 = pts[i]
        n1, v1 = pts[i + 1]
        if v0 < target <= v1 and abs(v1 - v0) > 1e-12:
            t = (target - v0) / (v1 - v0)
            return int(round(n0 + t * (n1 - n0)))
    return None


def build_efficiency_summary(
    metrics_by_strategy: dict[str, list[dict[str, Any]]],
    target_metric: str,
    target_value: float,
) -> dict[str, Any]:
    needed: dict[str, int | None] = {}
    for s, hist in metrics_by_strategy.items():
        needed[s] = samples_to_reach_target(hist, target_metric, target_value)
    baseline = needed.get("random")
    out: dict[str, Any] = {
        "target_metric": target_metric,
        "target_value": target_value,
        "samples_needed": needed,
        "data_savings_percent_vs_random": {},
    }
    if baseline and baseline > 0:
        for s, n in needed.items():
            if s == "random" or n is None:
                continue
            savings = (baseline - n) / baseline * 100.0
            out["data_savings_percent_vs_random"][s] = round(savings, 2)
    best_s = None
    best_n: int | None = None
    for s, n in needed.items():
        if n is None:
            continue
        if best_n is None or n < best_n:
            best_n = n
            best_s = s
    out["best_strategy_by_sample_efficiency"] = best_s
    return out


def plot_learning_curves(
    metrics_by_strategy: dict[str, list[dict[str, Any]]],
    curves_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves_dir.mkdir(parents=True, exist_ok=True)
    strategies = list(metrics_by_strategy.keys())

    def _line_plot(metric: str, ylabel: str, fname: str) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for s in strategies:
            h = metrics_by_strategy[s]
            xs = [int(x["n_labeled"]) for x in h]
            ys = [float(x[metric]) for x in h]
            ax.plot(xs, ys, marker="o", label=s)
        ax.set_xlabel("Number of labeled samples")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(curves_dir / fname, dpi=200)
        plt.close(fig)

    _line_plot("accuracy", "Accuracy", "accuracy_vs_labels.png")
    _line_plot("f1_macro", "F1 (macro)", "f1_vs_labels.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for s in strategies:
        h = metrics_by_strategy[s]
        xs = [int(x["n_labeled"]) for x in h]
        axes[0].plot(xs, [float(x["accuracy"]) for x in h], marker="o", label=s)
        axes[1].plot(xs, [float(x["f1_macro"]) for x in h], marker="o", label=s)
    axes[0].set_xlabel("Number of labeled samples")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Number of labeled samples")
    axes[1].set_ylabel("F1 (macro)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(curves_dir / "strategy_comparison.png", dpi=200)
    plt.close(fig)


def paired_tests(
    metrics_by_strategy: dict[str, list[dict[str, Any]]],
    metric_key: str = "f1_macro",
) -> dict[str, Any]:
    from scipy import stats

    names = list(metrics_by_strategy.keys())
    results: dict[str, Any] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ha = metrics_by_strategy[a]
            hb = metrics_by_strategy[b]
            if len(ha) != len(hb):
                results[f"{a}_vs_{b}"] = {"error": "length_mismatch"}
                continue
            ya = np.array([float(h[metric_key]) for h in ha])
            yb = np.array([float(h[metric_key]) for h in hb])
            tstat, pval = stats.ttest_rel(ya, yb)
            results[f"{a}_vs_{b}"] = {
                "statistic": float(tstat),
                "pvalue": float(pval),
            }
    return results


def write_efficiency_md(path: Path, eff: dict[str, Any], tests: dict[str, Any] | None) -> None:
    lines = [
        "# Active learning — efficiency report",
        "",
        f"Target: **{eff['target_metric']}** ≥ **{eff['target_value']}**.",
        "",
        "## Samples needed",
        "",
        "| Strategy | Labeled samples to reach target |",
        "|----------|--------------------------------|",
    ]
    for s, n in sorted(eff.get("samples_needed", {}).items()):
        lines.append(f"| {s} | {n if n is not None else '—'} |")
    lines.extend(["", "## Savings vs random (%)", ""])
    for s, pct in sorted(eff.get("data_savings_percent_vs_random", {}).items()):
        lines.append(f"- **{s}**: {pct}%")
    lines.append("")
    lines.append(f"**Best strategy (fewest labels):** {eff.get('best_strategy_by_sample_efficiency')}")
    if tests:
        lines.extend(["", "## Paired t-tests on iteration curves (same test set)", ""])
        for k, v in tests.items():
            if "pvalue" in v:
                lines.append(f"- `{k}`: p = {v['pvalue']:.4g}")
            else:
                lines.append(f"- `{k}`: {v}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_report(
    metrics_path: Path,
    out_dir: Path,
    target_metric: str,
    target_value: float,
) -> dict[str, Any]:
    with open(metrics_path, encoding="utf-8") as f:
        metrics_by_strategy = json.load(f)
    curves_dir = out_dir / "learning_curves"
    plot_learning_curves(metrics_by_strategy, curves_dir)
    eff = build_efficiency_summary(metrics_by_strategy, target_metric, target_value)
    tests = paired_tests(metrics_by_strategy, metric_key=target_metric)
    eff["paired_ttests"] = tests
    write_json(out_dir / "efficiency_report.json", eff)
    write_efficiency_md(out_dir / "efficiency_report.md", eff, tests)
    return eff


def main() -> None:
    root = project_root()
    default_al = al_dir(root)
    p = argparse.ArgumentParser(description="AL report: curves + efficiency")
    p.add_argument(
        "--metrics",
        type=Path,
        default=default_al / "metrics_summary.json",
        help="JSON: {strategy: [ {n_labeled, accuracy, f1_macro, ...}, ... ]}",
    )
    p.add_argument("--out-dir", type=Path, default=default_al)
    p.add_argument("--target-metric", default="f1_macro")
    p.add_argument("--target-value", type=float, default=0.75)
    p.add_argument("--compare", action="store_true", help="no-op flag for CLI parity with SKILL")
    args = p.parse_args()

    metrics_path = args.metrics if args.metrics.is_absolute() else root / args.metrics
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    if not metrics_path.exists():
        raise SystemExit(f"Missing metrics file: {metrics_path}")

    eff = run_report(metrics_path, out_dir, args.target_metric, args.target_value)
    print(f"Wrote plots under {out_dir / 'learning_curves'}")
    print(f"Wrote {out_dir / 'efficiency_report.md'}")
    print(json.dumps(eff.get("samples_needed", {}), indent=2))


if __name__ == "__main__":
    main()
