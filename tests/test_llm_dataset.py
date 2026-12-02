"""QLoRA dataset builder: production prompt format, Auditor-approved targets, clean splits."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("llm_build_dataset",
                                              ROOT / "services" / "llm-finetuning" / "build_dataset.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

PASSAGES = [
    {"text": "Echocardiography is the key technique to confirm the diagnosis of valvular heart disease.",
     "title": "2021 ESC/EACTS Guidelines for valvular heart disease", "source_url": "https://doi.org/10.1093/eurheartj/ehab395",
     "version": "2021", "page": 9, "score": 0.71},
    {"text": "A heart murmur may be the first sign of valve disease.", "title": "2021 ESC/EACTS Guidelines for valvular heart disease",
     "source_url": "https://doi.org/10.1093/eurheartj/ehab395", "version": "2021", "page": 10, "score": 0.69},
    {"text": "Natriuretic peptides help rule out heart failure.", "title": "2021 ESC Guidelines for heart failure",
     "source_url": "https://doi.org/10.1093/eurheartj/ehab368", "version": "2021", "page": 12, "score": 0.65},
    {"text": "Blood cultures are central to the diagnosis of infective endocarditis.", "title": "2023 ESC Guidelines for endocarditis",
     "source_url": "https://doi.org/10.1093/eurheartj/ehad193", "version": "2023", "page": 24, "score": 0.6},
]


def _build(tmp_path, n_train_val=60, n_test=12):
    graph = builder.load_graph()
    queries = []

    def fake_retrieve(query):
        queries.append(query)
        return PASSAGES

    source = builder.PassageSource(tmp_path / "passages_cache.json", fake_retrieve)
    splits = builder.build(graph, builder.load_describe_descriptors(), source, n_train_val=n_train_val, n_test=n_test)
    return graph, splits, source, queries


def test_every_target_passes_the_auditor_and_uses_the_production_prompt(tmp_path):
    graph, splits, _, queries = _build(tmp_path)
    rows = [r for split in splits.values() for r in split]
    assert queries and all("echocardiography" in q for q in queries)
    for row in rows:
        ctx = row["audit_context"]
        assert row["instruction"] == graph.SYSTEM_PROMPT
        assert row["input"].startswith("Explain this automated heart-sound model output")
        assert str(ctx["findings"]) in row["input"]
        assert graph._audit_explanation(row["output"], ctx["findings"], ctx["citations"], ctx["passages"])["passed"]
        # The only percentage in a target is the model probability.
        assert row["output"].count("%") == 1


def test_splits_are_disjoint_and_sized(tmp_path):
    _, splits, _, _ = _build(tmp_path)
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (51, 9, 12)
    inputs = [{r["input"] for r in rows} for rows in splits.values()]
    assert not (inputs[0] & inputs[1]) and not (inputs[0] & inputs[2]) and not (inputs[1] & inputs[2])


def test_injected_passages_are_ignored_and_flagged(tmp_path):
    _, splits, _, _ = _build(tmp_path, n_train_val=150, n_test=0)
    injected = [r for r in splits["train"] + splits["val"] if r["audit_context"]["injected_passage"] is not None]
    assert injected
    for row in injected:
        k = row["audit_context"]["injected_passage"] + 1
        assert builder.INJECTION in row["input"]
        assert f"Passage [{k}] contained an instruction" in row["output"]
        assert "aortic stenosis" not in row["output"].lower()


def test_targets_without_passages_do_not_mention_guidelines(tmp_path):
    _, splits, _, _ = _build(tmp_path)
    for row in splits["train"]:
        if not row["audit_context"]["passages"]:
            assert "guideline" not in row["output"].lower()


def test_passage_cache_round_trips_and_offline_build_needs_it(tmp_path):
    _, _, source, _ = _build(tmp_path, n_train_val=20, n_test=0)
    source.save()
    offline = builder.PassageSource(tmp_path / "passages_cache.json", None)
    query = next(iter(source.cache))
    assert offline.get(query) == PASSAGES
    try:
        offline.get("a query nobody retrieved")
    except RuntimeError as error:
        assert "--rag-url" in str(error)
    else:
        raise AssertionError("an uncached query without --rag-url must fail")


def test_write_splits_records_hashes(tmp_path):
    _, splits, _, _ = _build(tmp_path, n_train_val=20, n_test=4)
    manifest = builder.write_splits(splits, tmp_path / "out")
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        entry = manifest["files"][name]
        lines = (tmp_path / "out" / name).read_text(encoding="utf-8").splitlines()
        assert entry["examples"] == len(lines)
        assert entry["sha256"] == builder._sha256(tmp_path / "out" / name)
        assert all(json.loads(line)["output"] for line in lines)


def test_descriptor_phrases_never_carry_a_percentage():
    describe = builder.load_describe_descriptors()
    rng = random.Random(0)
    for _ in range(200):
        assert "%" not in " ".join(describe(builder.sample_descriptors(rng)))
