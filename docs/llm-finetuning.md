# LLM fine-tuning

`services/llm-finetuning/train_qlora.py` implements a configurable 4-bit NF4 QLoRA run for the repository's instruction JSONL schema. It requires explicit base model, separate train/validation files, LoRA target modules, hyperparameters, output directory, and persistent MLflow experiment/URI. It checks exact duplicate records across the two datasets and records their file hashes. It requires CUDA and a tokenizer chat template and does not automatically split data or allow custom model code without an explicit flag.

The script has not been trained against a reviewed corpus. Inspect and validate the included examples before use. It saves an adapter and logs loss/config/adapter artifacts; it does not merge weights, convert to GGUF, run a model server, or alter the production orchestrator. See [service README](../services/llm-finetuning/README.md).
