"""Explicit-config QLoRA fine-tuning for the instruction JSONL format in this service.

The script intentionally has no model, data split, or hyperparameter defaults.
It requires separate train/validation files and logs loss/configuration to MLflow.
It does not produce a GGUF file or start an inference server.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {"instruction", "input", "output"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, help="Exact Hugging Face model ID or local model path")
    parser.add_argument("--train-file", required=True, type=Path, help="Training JSONL; must be separate from validation")
    parser.add_argument("--validation-file", required=True, type=Path, help="Validation JSONL; never used for gradient updates")
    parser.add_argument("--output-dir", required=True, type=Path, help="Adapter/tokenizer output directory")
    parser.add_argument("--mlflow-tracking-uri", required=True, help="Persistent MLflow URI reachable from this runtime")
    parser.add_argument("--mlflow-experiment", required=True, help="Explicit MLflow experiment name")
    parser.add_argument("--target-modules", required=True, help="Comma-separated LoRA target module names for the chosen model")
    parser.add_argument("--max-seq-length", required=True, type=int)
    parser.add_argument("--num-train-epochs", required=True, type=float)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--per-device-train-batch-size", required=True, type=int)
    parser.add_argument("--gradient-accumulation-steps", required=True, type=int)
    parser.add_argument("--lora-r", required=True, type=int)
    parser.add_argument("--lora-alpha", required=True, type=int)
    parser.add_argument("--lora-dropout", required=True, type=float)
    parser.add_argument("--warmup-ratio", required=True, type=float)
    parser.add_argument("--logging-steps", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow model repository custom code; review it first")
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    train_path = args.train_file.resolve()
    validation_path = args.validation_file.resolve()
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError("Both explicit JSONL train and validation files must exist")
    if train_path == validation_path:
        raise ValueError("Train and validation files must be separate; automatic splitting is disabled")
    if args.max_seq_length <= 0 or args.num_train_epochs <= 0 or args.learning_rate <= 0:
        raise ValueError("Sequence length, epoch count, and learning rate must be positive")
    if args.per_device_train_batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("Batch size and gradient accumulation must be positive")
    if args.lora_r <= 0 or args.lora_alpha <= 0 or args.logging_steps <= 0:
        raise ValueError("LoRA rank/alpha and logging steps must be positive")
    if not 0 <= args.lora_dropout < 1 or not 0 <= args.warmup_ratio < 1:
        raise ValueError("LoRA dropout and warmup ratio must be in [0, 1)")
    if not args.mlflow_tracking_uri.strip() or not args.mlflow_experiment.strip():
        raise ValueError("A reachable persistent MLflow URI and explicit experiment name are required")
    if not [module.strip() for module in args.target_modules.split(",") if module.strip()]:
        raise ValueError("At least one architecture-appropriate LoRA target module is required")


def format_example(example: dict[str, Any], tokenizer: Any) -> dict[str, str]:
    missing = REQUIRED_COLUMNS - set(example)
    if missing:
        raise ValueError(f"Instruction record is missing required fields: {sorted(missing)}")
    if not all(isinstance(example[key], str) for key in REQUIRED_COLUMNS):
        raise ValueError("instruction, input, and output values must all be strings")
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}


def main() -> None:
    args = parse_args()
    validate_inputs(args)

    import torch
    import mlflow
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU in this script; select a Colab GPU runtime")

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.chat_template is None:
        raise ValueError("The selected tokenizer has no chat template; no prompt format will be guessed")
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset("json", data_files={
        "train": str(args.train_file), "validation": str(args.validation_file)
    })
    for split in ("train", "validation"):
        if not raw[split]:
            raise ValueError(f"The {split} JSONL file contains no examples")
        missing = REQUIRED_COLUMNS - set(raw[split].column_names)
        if missing:
            raise ValueError(f"{split} JSONL is missing columns: {sorted(missing)}")
    train_records = {
        json.dumps({key: row[key] for key in sorted(REQUIRED_COLUMNS)}, sort_keys=True)
        for row in raw["train"]
    }
    validation_records = {
        json.dumps({key: row[key] for key in sorted(REQUIRED_COLUMNS)}, sort_keys=True)
        for row in raw["validation"]
    }
    overlap = train_records & validation_records
    if overlap:
        raise ValueError(f"Train and validation contain {len(overlap)} identical instruction records")

    def tokenize_example(example: dict[str, Any]) -> dict[str, Any]:
        formatted = format_example(example, tokenizer)["text"]
        return tokenizer(formatted, truncation=True, max_length=args.max_seq_length, padding=False)

    tokenized = raw.map(tokenize_example, remove_columns=raw["train"].column_names)

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    targets = [module.strip() for module in args.target_modules.split(",") if module.strip()]
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    # Transformers renamed evaluation_strategy to eval_strategy; select the supported spelling.
    training_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_ratio": args.warmup_ratio,
        "logging_steps": args.logging_steps,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "seed": args.seed,
        "report_to": [],
        "remove_unused_columns": False,
    }
    eval_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters else "evaluation_strategy"
    training_kwargs[eval_key] = "epoch"
    training_args = TrainingArguments(**training_kwargs)

    class MlflowLossCallback(TrainerCallback):
        def on_log(self, trainer_args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            if not logs:
                return
            step = int(state.global_step)
            for key in ("loss", "eval_loss", "learning_rate", "grad_norm"):
                value = logs.get(key)
                if isinstance(value, (float, int)):
                    mlflow.log_metric(key, float(value), step=step)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=f"qlora-{Path(args.base_model).name}"):
        mlflow.log_params({
            "base_model": args.base_model,
            "train_file_sha256": sha256_file(args.train_file),
            "validation_file_sha256": sha256_file(args.validation_file),
            "max_seq_length": args.max_seq_length,
            "num_train_epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": ",".join(targets),
            "warmup_ratio": args.warmup_ratio,
            "seed": args.seed,
            "quantization": "4bit-nf4-double-quant",
            "compute_dtype": str(compute_dtype),
            "python_version": __import__("platform").python_version(),
            "torch_version": torch.__version__,
        })
        mlflow.log_dict({
            "base_model": args.base_model,
            "train_file_sha256": sha256_file(args.train_file),
            "validation_file_sha256": sha256_file(args.validation_file),
            "target_modules": targets,
            "quantization": "4bit NF4 with double quantization",
            "seed": args.seed,
            "training_arguments": training_kwargs,
        }, "training_config.json")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized["validation"],
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
            callbacks=[MlflowLossCallback()],
        )
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
        trainer.save_model(str(args.output_dir / "adapter"))
        tokenizer.save_pretrained(str(args.output_dir / "adapter"))
        mlflow.log_metrics({f"final_{key}": float(value) for key, value in {
            **train_result.metrics, **eval_metrics
        }.items() if isinstance(value, (float, int))})
        mlflow.log_artifacts(str(args.output_dir / "adapter"), artifact_path="adapter")
        mlflow.log_dict({
            "adapter_dir": str(args.output_dir / "adapter"),
            "base_model": args.base_model,
            "train_file_sha256": sha256_file(args.train_file),
            "validation_file_sha256": sha256_file(args.validation_file),
            "training_parameters": json.loads(json.dumps(vars(args), default=str)),
        }, "adapter_metadata.json")

    print(f"Adapter saved at: {args.output_dir / 'adapter'}")
    print("No GGUF conversion, model serving, or deployment was performed.")


if __name__ == "__main__":
    main()
