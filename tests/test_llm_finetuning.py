import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


MODULE_PATH = Path(__file__).parents[1] / "services" / "llm-finetuning" / "train_qlora.py"
SPEC = importlib.util.spec_from_file_location("cardio_qlora", MODULE_PATH)
qlora = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qlora)


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is False
        return "|".join(f"{message['role']}:{message['content']}" for message in messages)


def test_format_example_uses_instruction_input_output_as_chat_roles():
    formatted = qlora.format_example(
        {"instruction": "system task", "input": "user context", "output": "assistant answer"},
        FakeTokenizer(),
    )
    assert formatted["text"] == (
        "system:system task|user:user context|assistant:assistant answer"
    )


def test_format_example_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing required fields"):
        qlora.format_example({"instruction": "task"}, FakeTokenizer())


def test_validate_inputs_rejects_same_train_and_validation_file(monkeypatch):
    same = Path("same.jsonl")
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    args = SimpleNamespace(train_file=same, validation_file=same)
    with pytest.raises(ValueError, match="must be separate"):
        qlora.validate_inputs(args)


def test_sha256_file_is_stable():
    assert qlora.sha256_file(MODULE_PATH) == qlora.sha256_file(MODULE_PATH)
