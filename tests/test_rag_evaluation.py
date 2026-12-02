import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "services" / "rag-engine" / "src" / "evaluate.py"
SPEC = importlib.util.spec_from_file_location("rag_evaluation", MODULE_PATH)
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)


def test_source_identifier_prefers_exact_url_then_title():
    assert evaluator.source_identifier({"source_url": "https://a.test/g", "title": "Guide"}) == "https://a.test/g"
    assert evaluator.source_identifier({"title": "Guide"}) == "Guide"
    assert evaluator.source_identifier({}) is None


def test_ranking_metrics_use_exact_source_matches_and_ignore_duplicate_sources():
    scored = evaluator.score_ranking(
        ["https://a.test/g", "Guide B"],
        [
            {"source_url": "https://wrong.test/g", "title": "Guide B"},
            {"source_url": "https://wrong.test/g", "title": "Guide B"},
            {"source_url": "https://a.test/g", "title": "Guide A"},
        ],
        3,
    )
    assert scored["precision_at_3"] == pytest.approx(1 / 3)
    assert scored["recall_at_3"] == pytest.approx(1 / 2)
    assert scored["reciprocal_rank"] == pytest.approx(1 / 3)
    assert 0 < scored["ndcg_at_3"] <= 1.0


def test_ranking_metrics_reject_empty_gold_labels():
    with pytest.raises(ValueError, match="at least one"):
        evaluator.score_ranking([], [], 3)


def test_evaluate_cases_reports_aggregate_without_persisting_queries():
    cases = [
        {"query": "first query", "relevant_sources": ["Guide A"]},
        {"query": "second query", "relevant_sources": ["Guide B"]},
    ]
    results = {
        "first query": [{"title": "Guide A"}],
        "second query": [{"title": "Other"}],
    }
    report = evaluator.evaluate_cases(cases, lambda query, k: results[query], default_k=2)
    assert report["query_count"] == 2
    assert report["summary"]["mean_recall_at_2"] == pytest.approx(0.5)
    assert "first query" not in repr(report)


def test_evaluate_cases_rejects_empty_input():
    with pytest.raises(ValueError, match="contains no cases"):
        evaluator.evaluate_cases([], lambda query, k: [], default_k=3)
