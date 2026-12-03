"""Merge per-fold model results into models/benchmark_report.json (the full benchmark).

``train_benchmark`` writes the DT/SVM entries; ``train_deep`` writes one JSON
per (model, fold) under models/deep_runs/, and ``train_benchmark --runs-dir``
does the same for Random Forest and XGBoost under models/classical_runs/. This
tool summarises each of those models exactly like the DT/SVM entries (mean and population std over the three
official test folds, per-source recall pooled over folds), applies the same
selection rule to all candidates and adds a 5-model markdown table.

It does not change which model is served: if the winner differs from the
deployed model, it says so, and promotion stays a deliberate step.

Usage::

    python tools/merge_benchmark.py --report models/benchmark_report.json --runs-dir models/deep_runs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "audio-engine"))

from src.selection import select_winner  # noqa: E402

METRICS = ("recall_pathological", "specificity", "precision_pathological", "f1_pathological",
           "balanced_accuracy", "roc_auc", "threshold")
DEEP_MODELS = ("custom_cnn", "resnet18", "transformer_cnn")
RUN_MODELS = ("random_forest", "xgboost", *DEEP_MODELS)
FOLD_KEYS = ("fold", "params", "oof_roc_auc", "best_epoch", "val_roc_auc", "n_train", "n_test", "n_fit", "n_val",
             "recall_pathological", "specificity", "precision_pathological", "f1_pathological", "accuracy",
             "balanced_accuracy", "roc_auc", "threshold", "tp", "tn", "fp", "fn", "seconds", "mlflow_run_id")


def summarize_deep(name: str, rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: r["fold"])
    if [r["fold"] for r in rows] != [1, 2, 3]:
        raise ValueError(f"{name}: need folds 1-3, got {[r['fold'] for r in rows]}")
    contracts = {r["contract"] for r in rows}
    if len(contracts) != 1:
        raise ValueError(f"{name}: folds use different contracts {sorted(contracts)}")
    entry = {"name": name, "contract": contracts.pop(), "role": "candidate"}
    for metric in METRICS:
        values = np.array([r[metric] for r in rows], dtype=float)
        entry[f"{metric}_mean"] = round(float(values.mean()), 4)
        entry[f"{metric}_std"] = round(float(values.std(ddof=0)), 4)
    entry["recall_mean"] = entry["recall_pathological_mean"]
    pooled: dict[str, list[float]] = {}
    for row in rows:
        for source, stats in row["per_source_recall"].items():
            n, hits = pooled.setdefault(source, [0, 0.0])
            pooled[source] = [n + stats["n_pathological"], hits + stats["recall"] * stats["n_pathological"]]
    entry["per_source_recall"] = {s: {"n_pathological": int(n), "recall": round(h / n, 4)}
                                  for s, (n, h) in sorted(pooled.items())}
    entry["folds"] = [{k: r[k] for k in FOLD_KEYS if k in r} for r in rows]
    return entry


def markdown(entries: list[dict], winner: str) -> str:
    def cell(e, m):
        return f"{e[m + '_mean']:.3f} ± {e[m + '_std']:.3f}"
    lines = [f"{len(entries)}-algorithm benchmark (3 official test folds, mean ± std; selection on pathological recall)", "",
             "| Model | Input | Recall (pathological) | Specificity | Precision | F1 | ROC-AUC |",
             "|---|---|---|---|---|---|---|"]
    for e in sorted(entries, key=lambda e: -e["recall_pathological_mean"]):
        mark = " **(selected)**" if e["name"] == winner else ""
        lines.append(f"| {e['name']}{mark} | `{e['contract']}` | {cell(e, 'recall_pathological')} | "
                     f"{cell(e, 'specificity')} | {cell(e, 'precision_pathological')} | "
                     f"{cell(e, 'f1_pathological')} | {cell(e, 'roc_auc')} |")
    return "\n".join(lines)


def merge(report: dict, runs_dir: Path, classical_runs_dir: Path | None = None) -> dict:
    deep, pending = [], []
    for name in RUN_MODELS:
        files = sorted(runs_dir.glob(f"{name}_fold*.json"))
        if classical_runs_dir is not None:
            files += sorted(classical_runs_dir.glob(f"{name}_fold*.json"))
        if not files:
            continue
        if len(files) < 3:  # still training: enters the benchmark once all 3 folds exist
            pending.append(name)
            continue
        deep.append(summarize_deep(name, [json.loads(f.read_text(encoding="utf-8")) for f in files]))
    names = {e["name"] for e in deep}
    results = [r for r in report["results"] if not (r["role"] == "candidate" and r["name"] in names)] + deep
    candidates = [r for r in results if r["role"] == "candidate"]
    winner = select_winner({r["name"]: {"recall_mean": r["recall_pathological_mean"],
                                         "specificity_mean": r["specificity_mean"]} for r in candidates})
    deployed = report.get("deployed_model", report.get("winner"))
    tables = dict(report.get("tables_markdown") or {})
    tables["benchmark_5"] = markdown(candidates, winner)
    return {**report, "results": results, "winner": winner, "deployed_model": deployed,
            "candidates": [r["name"] for r in candidates], "pending": pending, "tables_markdown": tables}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=ROOT / "models" / "benchmark_report.json")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "models" / "deep_runs")
    parser.add_argument("--classical-runs-dir", type=Path, default=ROOT / "models" / "classical_runs")
    args = parser.parse_args(argv)
    merged = merge(json.loads(args.report.read_text(encoding="utf-8")), args.runs_dir, args.classical_runs_dir)
    args.report.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(merged["tables_markdown"]["benchmark_5"])
    if merged["pending"]:
        print(f"\nPending (fewer than 3 folds): {', '.join(merged['pending'])}")
    if merged["winner"] != merged["deployed_model"]:
        print(f"\nSelection rule picks {merged['winner']}; the served default is still {merged['deployed_model']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
