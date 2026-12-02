"""Benchmark the three deep models on the official 3-fold protocol and export them.

Same protocol and metrics as ``train_benchmark`` (DT / SVM), adapted to
networks trained on CPU:

* For each fold k, train **only** on ``train_kfold{k}`` recordings and score
  **once** on ``test_kfold{k}``.
* Inside the training fold, 15% of patients (StratifiedGroupKFold by
  ``patient_group``) are held out for early stopping (recording-level ROC-AUC)
  and for the operating threshold (best specificity at recall >= 0.80). DT/SVM
  use 5-fold out-of-fold probabilities for the threshold instead; repeating a
  network fit 5 times per fold is not affordable on CPU.
* A recording's probability is the mean of its 2 s window probabilities, the
  same rule the audio engine serves.
* Every epoch's train loss, validation loss and validation AUC is logged to
  MLflow (``audio-benchmark``), so the loss curves are in the tracking server.
* Final model: the same procedure on all recordings (85% train / 15% patient
  hold-out for early stopping and threshold), exported to ONNX with a parity
  check into ``<export-dir>/variants/<name>/cardio_model.{onnx,json}``.

Results are written per (model, fold) to ``<runs-dir>/<model>_fold<k>.json``;
existing results are skipped, so an interrupted run resumes where it stopped.

Usage (from services/audio-engine)::

    python -m src.train_deep --dataset ../../data/dset --runs-dir ../../models/deep_runs \
        --export-dir ../../models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.dl_models import MODEL_NAMES
from src.preprocessor import (
    MEL_CONTRACT,
    MEL_CONTRACT_VERSION,
    MEL_WINDOW_SHAPE,
    condition_signal,
    load_wav_bytes,
    mel_windows,
)
from src.selection import RECALL_TARGET, binary_metrics, pick_threshold
from src.train_benchmark import CLASS_NAMES, SEED, _git_sha, load_folds, recordings_table

VAL_SPLITS = 7  # one of 7 grouped folds ~= 15% of patients
HEAD_ONLY_EPOCHS = 2  # ResNet18: train the new head before unfreezing the backbone
DEFAULTS = {"epochs": 30, "patience": 5, "batch_size": 64, "windows_per_recording": 6}
LEARNING_RATES = {"custom_cnn": 1e-3, "resnet18": 1e-4, "transformer_cnn": 5e-4}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def build_windows(dataset: Path, recordings) -> tuple[np.ndarray, np.ndarray]:
    """All mel windows (float16) and the recording index of each window; cached."""
    cache = dataset / f"windows_{MEL_CONTRACT_VERSION}.npz"
    keys = recordings["key"].tolist()
    if cache.exists():
        cached = np.load(cache, allow_pickle=False)
        if cached["keys"].tolist() == keys:
            print(f"windows: loaded {cache.name} ({len(cached['owner'])} windows)", flush=True)
            return cached["windows"], cached["owner"]
    started = time.time()
    chunks, owners = [], []
    for i, key in enumerate(keys):
        raw, sr = load_wav_bytes((dataset / "wav" / f"{key}.wav").read_bytes())
        w = mel_windows(condition_signal(raw, sr))
        chunks.append(w.astype(np.float16))
        owners.append(np.full(len(w), i, dtype=np.int32))
        if (i + 1) % 500 == 0:
            print(f"windows: {i + 1}/{len(keys)} ({time.time() - started:.0f}s)", flush=True)
    windows, owner = np.concatenate(chunks), np.concatenate(owners)
    if not np.isfinite(windows).all():
        raise ValueError("non-finite values in mel windows")
    np.savez(cache, windows=windows, owner=owner, keys=np.array(keys))
    print(f"windows: {len(owner)} from {len(keys)} recordings in {time.time() - started:.0f}s", flush=True)
    return windows, owner


def window_lists(owner: np.ndarray, n_recordings: int) -> list[np.ndarray]:
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(n_recordings + 1))
    return [order[bounds[i] : bounds[i + 1]] for i in range(n_recordings)]


def inner_split(rec_ids: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """~85/15 split of recordings, grouped by patient and stratified by label."""
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=VAL_SPLITS, shuffle=True, random_state=SEED)
    fit_idx, val_idx = next(splitter.split(rec_ids, y[rec_ids], groups[rec_ids]))
    return rec_ids[fit_idx], rec_ids[val_idx]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def predict_recordings(model, windows: np.ndarray, lists: list[np.ndarray], rec_ids: np.ndarray,
                       batch_size: int = 256) -> np.ndarray:
    """Mean window probability of the pathological class, per recording."""
    import torch

    model.eval()
    idx = np.concatenate([lists[r] for r in rec_ids])
    probs = np.empty(len(idx), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            batch = torch.from_numpy(windows[idx[start : start + batch_size]].astype(np.float32))
            probs[start : start + len(batch)] = torch.softmax(model(batch), dim=1)[:, 1].double().numpy()
    out, pos = np.empty(len(rec_ids)), 0
    for i, r in enumerate(rec_ids):
        n = len(lists[r])
        out[i] = probs[pos : pos + n].mean()
        pos += n
    return out


def train_network(name: str, windows: np.ndarray, lists: list[np.ndarray], y: np.ndarray,
                  groups: np.ndarray, rec_ids: np.ndarray, *, epochs: int, patience: int,
                  batch_size: int, windows_per_recording: int, pretrained: bool = True,
                  log=print) -> dict[str, Any]:
    """Train on ``rec_ids`` only (85% fit / 15% patient hold-out). Returns model, threshold, history."""
    import torch
    from sklearn.metrics import roc_auc_score

    from src.dl_models import build_model

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    fit_ids, val_ids = inner_split(rec_ids, y, groups)
    if len(set(y[val_ids].tolist())) < 2:
        raise ValueError(f"{name}: the validation hold-out needs both classes")
    n_pos = int(y[fit_ids].sum())
    n_neg = len(fit_ids) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"{name}: training recordings need both classes")
    class_weight = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight)

    model = build_model(name, pretrained=pretrained)
    lr = LEARNING_RATES[name]
    head_only = name == "resnet18" and pretrained

    def set_trainable(stage: str) -> None:
        """ResNet18: 'head' = fc only; 'finetune' = layer3, layer4 and fc.

        The stem and layer1-2 keep their ImageNet weights: generic edge/texture
        filters, and freezing them makes a CPU epoch ~4x cheaper.
        """
        prefixes = ("fc.",) if stage == "head" else ("layer3.", "layer4.", "fc.")
        for param_name, param in model.named_parameters():
            param.requires_grad = param_name.startswith(prefixes)

    def make_optimizer(stage: str):
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=1e-3 if stage == "head" else lr, weight_decay=1e-4)

    if head_only:
        set_trainable("head")
    optimizer = make_optimizer("head" if head_only else "all")

    def val_loss_and_probs() -> tuple[float, np.ndarray]:
        p = predict_recordings(model, windows, lists, val_ids)
        p_clip = np.clip(p, 1e-6, 1 - 1e-6)
        w = np.where(y[val_ids] == 1, float(class_weight[1]), 1.0)
        nll = -(y[val_ids] * np.log(p_clip) + (1 - y[val_ids]) * np.log(1 - p_clip))
        return float((w * nll).sum() / w.sum()), p

    history: list[dict[str, float]] = []
    best = {"auc": -1.0, "epoch": 0, "state": None, "p_val": None}
    stale = 0
    for epoch in range(1, epochs + 1):
        if head_only and epoch == HEAD_ONLY_EPOCHS + 1:
            set_trainable("finetune")
            optimizer = make_optimizer("finetune")
        started = time.time()
        # Cap windows per recording per epoch: long recordings do not dominate
        # and an epoch stays affordable on CPU; a fresh sample every epoch.
        picks = [rng.choice(lists[r], size=min(len(lists[r]), windows_per_recording), replace=False)
                 for r in fit_ids]
        idx = np.concatenate(picks)
        labels = np.concatenate([np.full(len(p), y[r]) for p, r in zip(picks, fit_ids)])
        order = rng.permutation(len(idx))
        model.train()
        total, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            sel = order[start : start + batch_size]
            if len(sel) < 2:
                continue  # BatchNorm needs more than one sample
            xb = torch.from_numpy(windows[idx[sel]].astype(np.float32))
            yb = torch.from_numpy(labels[sel].astype(np.int64))
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(sel)
            seen += len(sel)
        val_loss, p_val = val_loss_and_probs()
        val_auc = float(roc_auc_score(y[val_ids], p_val))
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), "val_loss": val_loss,
               "val_roc_auc": val_auc, "seconds": time.time() - started}
        history.append(row)
        log(f"  {name} epoch {epoch:2d} train_loss={row['train_loss']:.4f} val_loss={val_loss:.4f} "
            f"val_auc={val_auc:.4f} ({row['seconds']:.0f}s)")
        if val_auc > best["auc"]:
            best = {"auc": val_auc, "epoch": epoch, "p_val": p_val,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    threshold = pick_threshold(y[val_ids], best["p_val"], min_recall=RECALL_TARGET)
    return {"model": model, "threshold": threshold, "history": history, "best_epoch": best["epoch"],
            "val_roc_auc": best["auc"], "n_fit": int(len(fit_ids)), "n_val": int(len(val_ids))}


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def _log_mlflow(mlflow, run_name: str, tags: dict[str, Any], params: dict[str, Any],
                metrics: dict[str, Any], history: list[dict[str, float]], details: dict[str, Any]) -> str | None:
    if mlflow is None:
        return None
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        for row in history:
            mlflow.log_metrics({k: row[k] for k in ("train_loss", "val_loss", "val_roc_auc")}, step=row["epoch"])
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                            if isinstance(v, (int, float)) and np.isfinite(v)})
        mlflow.log_dict(details, "fold_details.json")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 3.5))
            epochs = [r["epoch"] for r in history]
            ax.plot(epochs, [r["train_loss"] for r in history], label="train loss")
            ax.plot(epochs, [r["val_loss"] for r in history], label="validation loss")
            ax.set_xlabel("epoch")
            ax.set_ylabel("weighted cross-entropy")
            ax.set_title(run_name)
            ax.legend()
            fig.tight_layout()
            mlflow.log_figure(fig, "loss_curve.png")
            plt.close(fig)
        except ImportError:
            pass
        return run.info.run_id


def run_fold(name: str, k: int, folds, recordings, windows, lists, opts: dict[str, Any], mlflow,
             pretrained: bool = True) -> dict[str, Any]:
    index = {key: i for i, key in enumerate(recordings["key"])}
    tr_keys = folds[(folds.fold == k) & (folds.split == "train")]["key"].unique()
    te_keys = folds[(folds.fold == k) & (folds.split == "test")]["key"].unique()
    overlap = set(tr_keys) & set(te_keys)
    if overlap:
        raise ValueError(f"fold {k}: {len(overlap)} recordings in both train and test")
    tr = np.array([index[key] for key in tr_keys])
    te = np.array([index[key] for key in te_keys])
    y = recordings["label"].to_numpy()
    groups = recordings["patient_group"].to_numpy()
    sources = recordings["source"].to_numpy()

    started = time.time()
    trained = train_network(name, windows, lists, y, groups, tr, pretrained=pretrained, **opts)
    thr = trained["threshold"]
    p_test = predict_recordings(trained["model"], windows, lists, te)
    metrics = binary_metrics(y[te], p_test, thr)
    per_source = {}
    for src in sorted(set(sources[te])):
        mask = (sources[te] == src) & (y[te] == 1)
        if mask.sum():
            per_source[src] = {"n_pathological": int(mask.sum()), "recall": float((p_test[mask] >= thr).mean())}
    row = {"model": name, "fold": k, "contract": MEL_CONTRACT_VERSION,
           "params": {"lr": LEARNING_RATES[name], **opts, "pretrained": pretrained},
           "best_epoch": trained["best_epoch"], "val_roc_auc": trained["val_roc_auc"],
           "n_train": int(len(tr)), "n_test": int(len(te)), "n_fit": trained["n_fit"], "n_val": trained["n_val"],
           "per_source_recall": per_source, "history": trained["history"],
           "seconds": round(time.time() - started, 1), **metrics}
    row["mlflow_run_id"] = _log_mlflow(
        mlflow, f"{name}-fold{k}-mel",
        {"model": name, "fold": k, "contract": MEL_CONTRACT_VERSION, "family": "deep"},
        {**row["params"], "fold": k, "n_train": len(tr), "n_test": len(te),
         "best_epoch": trained["best_epoch"], "recall_target": RECALL_TARGET},
        {**metrics, "val_roc_auc": trained["val_roc_auc"]}, trained["history"],
        {"per_source_recall": per_source, "confusion": {c: metrics[c] for c in ("tp", "fn", "fp", "tn")}},
    )
    print(f"[mel] fold {k} {name:15s} recall={metrics['recall_pathological']:.3f} "
          f"spec={metrics['specificity']:.3f} auc={metrics['roc_auc']:.3f} thr={thr:.3f} "
          f"best_epoch={trained['best_epoch']} ({row['seconds']:.0f}s)", flush=True)
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for metric in ("recall_pathological", "specificity", "precision_pathological",
                   "f1_pathological", "balanced_accuracy", "roc_auc", "threshold"):
        values = np.array([r[metric] for r in rows], dtype=float)
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std(ddof=0))
    summary["recall_mean"] = summary["recall_pathological_mean"]
    return summary


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _rounded(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def export_deep(trained: dict[str, Any], name: str, summary: dict[str, float] | None, probe: np.ndarray,
                n_records: int, out_dir: Path, lifecycle: str) -> dict[str, Any]:
    from src.dl_models import export_onnx

    onnx_path = out_dir / "cardio_model.onnx"
    onnx_info = export_onnx(trained["model"], onnx_path, probe)
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    summary = summary or {}
    meta = {
        "model_version": f"{name}_{sha[:12]}",
        "lifecycle": lifecycle,
        "candidate": f"{name}_{MEL_CONTRACT_VERSION}",
        "algorithm": name,
        "feature_contract_version": MEL_CONTRACT_VERSION,
        "input_type": "mel_windows",
        "input_shape": [None, *MEL_WINDOW_SHAPE],
        "output_type": "logits",
        "class_names": CLASS_NAMES,
        "threshold": round(float(trained["threshold"]), 6),
        "pathological_recall": _rounded(summary.get("recall_pathological_mean")),
        "pathological_precision": _rounded(summary.get("precision_pathological_mean")),
        "specificity": _rounded(summary.get("specificity_mean")),
        "selection_metric": "mean pathological recall over the 3 official test folds "
                            "(tie tolerance 0.02 -> specificity); threshold = best specificity "
                            f"at recall >= {RECALL_TARGET} on a 15% patient hold-out",
        "cv_metrics": {key: round(v, 4) for key, v in summary.items()},
        "preprocessing": MEL_CONTRACT,
        "training": {
            "protocol": "official 3-fold: fit on train_kfoldK, score once on test_kfoldK; "
                        "15% patient hold-out inside the training fold for early stopping and threshold",
            "final_fit": "all recordings: 85% fit, 15% patient hold-out for early stopping and threshold",
            "best_epoch": trained["best_epoch"],
            "holdout_roc_auc": round(trained["val_roc_auc"], 4),
            "n_records": n_records,
            "seed": SEED,
            "git_sha": _git_sha(),
            "test_folds_used_for_tuning": False,
        },
        "onnx": onnx_info,
        "onnx_sha256": sha,
        "notes": "Research model trained on PhysioNet 2016 + PASCAL; not clinically validated.",
    }
    (out_dir / "cardio_model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deep-model benchmark on the official 3-fold protocol")
    parser.add_argument("--dataset", type=Path, required=True, help="folder with folds.csv and wav/")
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--folds", default="1,2,3")
    parser.add_argument("--runs-dir", type=Path, required=True, help="per (model, fold) result JSONs")
    parser.add_argument("--export-dir", type=Path, default=None,
                        help="models/ folder; final models go to variants/<name>/cardio_model.*")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--windows-per-recording", type=int, default=DEFAULTS["windows_per_recording"])
    parser.add_argument("--no-pretrained", action="store_true", help="ResNet18 from scratch (tests/offline)")
    parser.add_argument("--threads", type=int, default=0, help="torch intra-op threads (0 = default)")
    args = parser.parse_args(argv)

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    unknown = set(names) - set(MODEL_NAMES)
    if unknown:
        parser.error(f"unknown models {sorted(unknown)}")
    fold_ids = [int(k) for k in args.folds.split(",")]
    opts = {"epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
            "windows_per_recording": args.windows_per_recording}
    pretrained = not args.no_pretrained

    mlflow = None
    try:
        import mlflow as _mlflow

        _mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        _mlflow.set_experiment("audio-benchmark")
        mlflow = _mlflow
    except Exception as exc:  # tracking is evidence, not a precondition
        print(f"MLflow unavailable ({exc}); continuing without tracking")

    folds = load_folds(args.dataset)
    recordings = recordings_table(folds)
    windows, owner = build_windows(args.dataset, recordings)
    lists = window_lists(owner, len(recordings))
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        for k in fold_ids:
            out = args.runs_dir / f"{name}_fold{k}.json"
            if out.exists():
                print(f"skip {name} fold {k}: {out.name} exists", flush=True)
                continue
            print(f"== {name} fold {k}", flush=True)
            row = run_fold(name, k, folds, recordings, windows, lists, opts, mlflow, pretrained=pretrained)
            out.write_text(json.dumps(row, indent=2, default=float) + "\n", encoding="utf-8")

    if args.export_dir is not None:
        y = recordings["label"].to_numpy()
        groups = recordings["patient_group"].to_numpy()
        all_ids = np.arange(len(recordings))
        probe = windows[np.linspace(0, len(windows) - 1, 64).astype(int)].astype(np.float32)
        for name in names:
            rows = [json.loads((args.runs_dir / f"{name}_fold{k}.json").read_text(encoding="utf-8"))
                    for k in (1, 2, 3) if (args.runs_dir / f"{name}_fold{k}.json").exists()]
            summary = summarize(rows) if len(rows) == 3 else None
            print(f"== {name} final fit on all {len(all_ids)} recordings", flush=True)
            trained = train_network(name, windows, lists, y, groups, all_ids, pretrained=pretrained, **opts)
            meta = export_deep(trained, name, summary, probe, len(all_ids),
                               args.export_dir / "variants" / name, "benchmark_variant")
            _log_mlflow(mlflow, f"{name}-final-mel",
                        {"model": name, "stage": "final", "contract": MEL_CONTRACT_VERSION, "family": "deep"},
                        {"lr": LEARNING_RATES[name], **opts, "best_epoch": trained["best_epoch"]},
                        {"holdout_roc_auc": trained["val_roc_auc"], "threshold": trained["threshold"]},
                        trained["history"], {"onnx_sha256": meta["onnx_sha256"], "onnx": meta["onnx"]})
            print(f"exported {name}: thr={trained['threshold']:.3f} sha={meta['onnx_sha256'][:12]} "
                  f"parity={meta['onnx']['max_logit_error']:.2e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
