"""CLI: python -m src.train [--include-dl] [--n-per-class 40]"""

from __future__ import annotations

import argparse
import json

from src.benchmark import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="CardioAgent-Ops audio-engine 5-algorithm benchmark")
    parser.add_argument(
        "--include-dl",
        action="store_true",
        help="Train Custom CNN, ResNet transfer, and Transformer-CNN (requires PyTorch).",
    )
    parser.add_argument("--n-per-class", type=int, default=40)
    parser.add_argument("--sklearn-only", action="store_true", help="Alias: skip deep models.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow writing into the deployed model slot (cardio/models).",
    )
    args = parser.parse_args()
    include_dl = args.include_dl and not args.sklearn_only
    report = run_benchmark(
        include_dl=include_dl, n_per_class=args.n_per_class, force=args.force
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
