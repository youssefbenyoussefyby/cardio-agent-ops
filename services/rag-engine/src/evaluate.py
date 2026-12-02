"""Evaluate RAG retrieval against an explicitly supplied, exact-match gold set.

Input JSONL rows have ``query`` and ``relevant_sources`` (a non-empty list of
exact source URLs or titles). This tool never invents gold labels, logs query
text, or evaluates a medical guideline corpus that was not supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx


def source_identifier(result: dict[str, Any]) -> str | None:
    """Return the exact source URL, or title when no URL exists."""
    value = result.get("source_url") or result.get("title")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def score_ranking(relevant_sources: Iterable[str], results: Iterable[dict[str, Any]], k: int) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k must be positive")
    source_values = list(relevant_sources)
    if any(not isinstance(source, str) for source in source_values):
        raise ValueError("Gold source identifiers must be strings")
    relevant = {source.strip() for source in source_values if source.strip()}
    if not relevant:
        raise ValueError("Each gold case must contain at least one relevant source identifier")
    ranked = list(results)[:k]
    identifiers = [source_identifier(item) for item in ranked]
    seen: set[str] = set()
    hits = []
    for identifier in identifiers:
        hit = identifier in relevant and identifier not in seen if identifier is not None else False
        hits.append(hit)
        if identifier is not None:
            seen.add(identifier)
    unique_retrieved = {identifier for identifier in identifiers if identifier is not None}
    relevant_retrieved = relevant & unique_retrieved
    first_relevant_rank = next((i + 1 for i, hit in enumerate(hits) if hit), None)

    dcg = sum((1.0 / math.log2(rank + 1)) for rank, hit in enumerate(hits, start=1) if hit)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        f"precision_at_{k}": len(relevant_retrieved) / k,
        f"recall_at_{k}": len(relevant_retrieved) / len(relevant),
        "reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        f"ndcg_at_{k}": dcg / idcg if idcg else 0.0,
        "relevant_source_count": float(len(relevant)),
        "retrieved_source_count": float(len(unique_retrieved)),
    }


def _page_ranges(relevant_pages: Any) -> list[tuple[str, int, int]]:
    """Validate ``[{"source": <url or title>, "pages": [first, last]}, ...]``."""
    if not isinstance(relevant_pages, list) or not relevant_pages:
        raise ValueError("relevant_pages must be a non-empty list")
    ranges = []
    for entry in relevant_pages:
        source, pages = entry.get("source"), entry.get("pages")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Each relevant_pages entry needs a source")
        if not (isinstance(pages, list) and len(pages) == 2 and all(isinstance(n, int) for n in pages)
                and 1 <= pages[0] <= pages[1]):
            raise ValueError("pages must be [first, last] with 1 <= first <= last")
        ranges.append((source.strip(), pages[0], pages[1]))
    return ranges


def score_pages(relevant_pages: Any, results: Iterable[dict[str, Any]], k: int) -> dict[str, float]:
    """Passage-level scores: a result counts only if its source *and* page are relevant."""
    ranges = _page_ranges(relevant_pages)
    ranked = list(results)[:k]
    hits = [
        any(source_identifier(item) == src and lo <= int(item.get("page", 0)) <= hi for src, lo, hi in ranges)
        for item in ranked
    ]
    first = next((i + 1 for i, hit in enumerate(hits) if hit), None)
    return {
        f"page_hit_at_{k}": 1.0 if first else 0.0,
        f"page_precision_at_{k}": sum(hits) / k,
        "page_reciprocal_rank": 1.0 / first if first else 0.0,
    }


def evaluate_cases(
    cases: Iterable[dict[str, Any]],
    retrieve: Callable[[str, int], list[dict[str, Any]]],
    default_k: int,
) -> dict[str, Any]:
    if default_k <= 0:
        raise ValueError("default_k must be positive")
    per_case: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        query = case.get("query")
        relevant = case.get("relevant_sources")
        if not isinstance(query, str) or len(query.strip()) < 3:
            raise ValueError(f"Case {index} must have a query of at least three characters")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"Case {index} must provide a non-empty relevant_sources list")
        k = int(case.get("k", default_k))
        results = retrieve(query, k)
        result = score_ranking(relevant, results, k)
        if case.get("relevant_pages") is not None:
            result.update(score_pages(case["relevant_pages"], results, k))
        # Query and source strings are deliberately excluded from persisted output.
        per_case.append({"case_index": index, "k": k, **result})
    if not per_case:
        raise ValueError("The evaluation JSONL contains no cases")
    metric_names = sorted({key for row in per_case for key in row} - {"case_index", "k"})
    summary = {}
    for metric in metric_names:
        values = [float(row[metric]) for row in per_case if metric in row]
        summary[f"mean_{metric}"] = sum(values) / len(values)
    return {"query_count": len(per_case), "summary": summary, "per_case": per_case}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Exact reachable RAG API base URL")
    parser.add_argument("--gold-jsonl", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment", default="cardio-rag-evaluation")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 10 or args.timeout_seconds <= 0:
        parser.error("--top-k must be 1–10 and --timeout-seconds must be positive")
    if not args.gold_jsonl.is_file():
        parser.error(f"Gold JSONL not found: {args.gold_jsonl}")

    cases = [
        json.loads(line)
        for line in args.gold_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    def retrieve(query: str, k: int) -> list[dict[str, Any]]:
        response = httpx.post(
            f"{args.base_url.rstrip('/')}/retrieve",
            json={"query": query, "top_k": k},
            timeout=args.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return body.get("results", [])

    report = evaluate_cases(cases, retrieve, args.top_k)
    report["gold_jsonl_sha256"] = _sha256(args.gold_jsonl)
    report["top_k_default"] = args.top_k
    report["evaluation_method"] = ("exact source URL/title match; page metrics also require the page to lie "
                                   "in a gold range; macro mean across supplied cases")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.mlflow_tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
        mlflow.set_experiment(args.mlflow_experiment)
        with mlflow.start_run(run_name="retrieval-evaluation"):
            mlflow.log_params({
                "gold_jsonl_sha256": report["gold_jsonl_sha256"],
                "query_count": report["query_count"],
                "top_k_default": args.top_k,
                "match_policy": "exact source URL/title",
            })
            mlflow.log_metrics({key: float(value) for key, value in report["summary"].items()})
            mlflow.log_artifact(str(args.output_json))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
