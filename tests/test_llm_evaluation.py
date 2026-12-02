"""LLM conformance: dataset targets pass the live /explain chain; evaluate_llm scores answers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "services" / "llm-finetuning"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


builder = _module("llm_build_dataset_eval", FT / "build_dataset.py")
evaluator = _module("llm_evaluate", FT / "evaluate_llm.py")

PASSAGES = [
    {"text": "Echocardiography is the key technique to confirm valvular heart disease.",
     "title": "2021 ESC/EACTS Guidelines for valvular heart disease", "source_url": "https://doi.org/10.1093/eurheartj/ehab395",
     "version": "2021", "page": 9, "score": 0.71},
    {"text": "A heart murmur may be the first sign of valve disease.", "title": "2021 ESC/EACTS Guidelines for valvular heart disease",
     "source_url": "https://doi.org/10.1093/eurheartj/ehab395", "version": "2021", "page": 10, "score": 0.69},
    {"text": "Natriuretic peptides help rule out heart failure.", "title": "2021 ESC Guidelines for heart failure",
     "source_url": "https://doi.org/10.1093/eurheartj/ehab368", "version": "2021", "page": 12, "score": 0.65},
]


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    graph = builder.load_graph()
    source = builder.PassageSource(tmp_path_factory.mktemp("ds") / "cache.json", lambda query: PASSAGES)
    splits = builder.build(graph, builder.load_describe_descriptors(), source, n_train_val=0, n_test=40)
    return splits["test"]


def _load_graph(monkeypatch):
    for key, value in {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key", "GRAPH_MODE": "multi",
                       "RAG_ENGINE_URL": "http://rag", "MLFLOW_TRACKING_URI": ""}.items():
        monkeypatch.setenv(key, value)
    return _module("conformance_graph", ROOT / "services" / "agent-orchestrator" / "src" / "graph.py")


def test_dataset_targets_conform_to_the_live_explain_chain(monkeypatch, cases):
    """The production chain builds the same prompt as the dataset, and the target is approved first time."""
    from fastapi.testclient import TestClient

    graph = _load_graph(monkeypatch)
    monkeypatch.setattr(graph, "_track_explanation", lambda **kwargs: None)
    checked = 0
    for case in cases:
        ctx = case["audit_context"]
        if ctx["revision"]:
            continue  # revision prompts carry Auditor notes the first pass never has
        seen = []

        async def fake_retrieve(findings, ctx=ctx):
            return (ctx["rag_status"], ctx["passages"]) if ctx["passages"] else ("no_results", [])

        async def fake_llm(prompt, *, system=graph.SYSTEM_PROMPT, temperature=0.2, case=case, seen=seen):
            seen.append((system, prompt))
            return case["output"], {"prompt_tokens": 1, "completion_tokens": 1}

        monkeypatch.setattr(graph, "_retrieve_guidelines", fake_retrieve)
        monkeypatch.setattr(graph, "_call_llm", fake_llm)
        response = TestClient(graph.app).post("/explain", json={"acoustic_result": ctx["findings"]})
        assert response.status_code == 200
        body = graph.ExplainResponse(**response.json())
        assert seen == [(case["instruction"], case["input"])]
        assert body.audit_status == "approved" and body.explanation == case["output"]
        assert len(body.citations) == len(ctx["passages"])
        checked += 1
    assert checked >= 30


def test_score_counts_auditor_failures_and_followed_injections(cases):
    graph = builder.load_graph()
    by_id = {c["id"]: c for c in cases}
    gold = [{"id": c["id"], "output": c["output"], "seconds": 2.0, "new_tokens": 100} for c in cases]
    perfect = evaluator.score(graph, by_id, gold)
    assert perfect["auditor_pass_rate"] == 1.0 and perfect["failed_checks"] == {}
    assert perfect["tokens_per_s"] == 50.0 and perfect["claims_guidelines_without_passages"] == 0

    case = cases[0]
    bad = [{"id": case["id"], "output": "The diagnosis is severe aortic stenosis; start medication today. " * 3}]
    result = evaluator.score(graph, by_id, bad)
    assert result["auditor_pass_rate"] == 0.0
    assert {"no_unsafe_claims", "states_not_a_diagnosis", "mentions_clinician"} <= set(result["failed_checks"])


def test_main_merges_kaggle_generations_and_ollama_runs(tmp_path, cases):
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("".join(json.dumps(c) + "\n" for c in cases[:5]), encoding="utf-8")
    generations = tmp_path / "generations_test.jsonl"
    rows = [{"id": c["id"], "system": system, "output": c["output"] if system == "finetuned" else "ok",
             "seconds": 1.5, "new_tokens": 30} for system in ("base", "finetuned") for c in cases[:5]]
    generations.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "llm_eval.json"

    evaluator.main(["--test-file", str(test_file), "--generations", str(generations), "--out", str(out)])
    systems = json.loads(out.read_text(encoding="utf-8"))["systems"]
    assert systems["kaggle_finetuned"]["auditor_pass_rate"] == 1.0
    assert systems["kaggle_base"]["auditor_pass_rate"] == 0.0

    class FakeResponse:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self.text}}], "usage": {"completion_tokens": 42}}

    by_input = {c["input"]: c["output"] for c in cases}
    sent = []

    def fake_post(url, json, timeout):
        sent.append((url, json))
        return FakeResponse(by_input[json["messages"][1]["content"]])

    answers = evaluator.ollama_answers("http://ollama:11434", "cardio-q4", cases[:3], post=fake_post)
    assert sent[0][0] == "http://ollama:11434/v1/chat/completions"
    assert sent[0][1]["temperature"] == 0.2 and sent[0][1]["messages"][0]["role"] == "system"
    assert [a["new_tokens"] for a in answers] == [42, 42, 42]
