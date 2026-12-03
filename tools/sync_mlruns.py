"""Copy runs from the local MLflow file store into the MLflow server.

Training runs (``audio-benchmark`` on this machine, ``llm-qlora`` from Kaggle) are
logged to the file store ``mlruns/`` so they are reproducible evidence in git.
Serving runs (inference, RAG, orchestrator) go to the Compose MLflow server.
This tool copies the training runs to the server so one UI shows the whole
lifecycle. It is idempotent: a run already copied (tag ``sync.source_run_id``)
is skipped, so it can be re-run after new folds finish.

    python tools/sync_mlruns.py                       # all experiments in ./mlruns
    python tools/sync_mlruns.py --experiments audio-benchmark --server http://localhost:5000
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

# The training evidence is a file store; MLflow >= 3.x refuses to open one unless allowed.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# MLflow prints emoji; a Windows console (cp1252) would raise on them.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
SOURCE_TAG = "sync.source_run_id"


def _metric_history(client, run_id: str, keys) -> list:
    from mlflow.entities import Metric

    out: list[Metric] = []
    for key in keys:
        for m in client.get_metric_history(run_id, key):
            out.append(Metric(key, m.value, m.timestamp, m.step))
    return out


def sync(source_uri: str, server_uri: str, experiments: list[str] | None) -> dict[str, int]:
    import mlflow
    from mlflow.entities import Param, RunTag
    from mlflow.tracking import MlflowClient

    # The server proxies artifacts (mlflow-artifacts:/), which resolves against
    # the global tracking URI, so it must point at the server.
    mlflow.set_tracking_uri(server_uri)

    src = MlflowClient(tracking_uri=source_uri)
    dst = MlflowClient(tracking_uri=server_uri)
    counts = {"copied": 0, "skipped": 0}
    for exp in src.search_experiments():
        if exp.name == "Default" or (experiments and exp.name not in experiments):
            continue
        target = dst.get_experiment_by_name(exp.name)
        target_id = target.experiment_id if target else dst.create_experiment(exp.name)
        done = {
            r.data.tags.get(SOURCE_TAG)
            for r in dst.search_runs([target_id], max_results=5000)
        }
        for run in src.search_runs([exp.experiment_id], max_results=5000):
            if run.info.run_id in done:
                counts["skipped"] += 1
                continue
            tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.") or k in (
                "mlflow.runName", "mlflow.note.content")}
            tags[SOURCE_TAG] = run.info.run_id
            new = dst.create_run(target_id, start_time=run.info.start_time, tags=tags,
                                 run_name=run.info.run_name)
            rid = new.info.run_id
            params = [Param(k, v) for k, v in run.data.params.items()]
            metrics = _metric_history(src, run.info.run_id, run.data.metrics.keys())
            for i in range(0, max(len(params), len(metrics)), 900):
                dst.log_batch(rid, metrics=metrics[i:i + 900], params=params[i:i + 900],
                              tags=[RunTag(SOURCE_TAG, run.info.run_id)] if i == 0 else [])
            with tempfile.TemporaryDirectory() as tmp:
                if src.list_artifacts(run.info.run_id):
                    local = src.download_artifacts(run.info.run_id, "", tmp)
                    dst.log_artifacts(rid, local)
            status = run.info.status if run.info.status in ("FINISHED", "FAILED", "KILLED") else "KILLED"
            dst.set_terminated(rid, status=status, end_time=run.info.end_time)
            counts["copied"] += 1
            print(f"{exp.name}: {run.info.run_name} -> {rid}", flush=True)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=(ROOT / "mlruns").as_uri(), help="file store URI")
    parser.add_argument("--server", default="http://localhost:5000")
    parser.add_argument("--experiments", default="", help="comma-separated names (default: all)")
    args = parser.parse_args(argv)
    names = [n.strip() for n in args.experiments.split(",") if n.strip()] or None
    counts = sync(args.source, args.server, names)
    print(f"copied {counts['copied']} run(s), skipped {counts['skipped']} already on the server")
    return 0


if __name__ == "__main__":
    sys.exit(main())
