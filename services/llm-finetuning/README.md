# LLM fine-tuning

The current runnable explanation stage calls the OpenAI-compatible provider configured by `GROQ_BASE_URL` and `GROQ_MODEL`. `train_qlora.py` now provides an explicit-config QLoRA training entry point for the `instruction` / `input` / `output` JSONL format. No adapter has been trained, and the script is not wired into production inference.

## Training requirements

- Review, fact-check, and de-identify examples before training. The included sample file is not represented as a validated clinical corpus.
- Prepare separate train and validation JSONL files. The script refuses the same path and exact duplicate records across these files; it does not invent a split.
- Use a CUDA Colab/runtime with the service requirements installed. QLoRA is fixed to 4-bit NF4; model, target modules, data files, hyperparameters, and persistent MLflow URI are required CLI options with no project-specific defaults.
- The tokenizer must provide a chat template. Custom model code is disabled unless `--trust-remote-code` is explicitly supplied.
- The script saves the adapter and tokenizer, logs config, dataset hashes, training/evaluation metrics and loss history to MLflow, and does not log raw JSONL examples.

Example command (replace every angle-bracket value with a reviewed project choice):

```bash
python train_qlora.py \
  --base-model <MODEL_ID_OR_PATH> \
  --train-file <TRAIN_JSONL> \
  --validation-file <VALIDATION_JSONL> \
  --output-dir <ADAPTER_OUTPUT_DIR> \
  --mlflow-tracking-uri <PERSISTENT_MLFLOW_URI> \
  --mlflow-experiment <EXPERIMENT_NAME> \
  --target-modules <MODEL_SPECIFIC_LORA_MODULES> \
  --max-seq-length <MAX_SEQUENCE_LENGTH> \
  --num-train-epochs <EPOCHS> \
  --learning-rate <LEARNING_RATE> \
  --per-device-train-batch-size <BATCH_SIZE> \
  --gradient-accumulation-steps <GRAD_ACCUMULATION> \
  --lora-r <LORA_RANK> --lora-alpha <LORA_ALPHA> \
  --lora-dropout <LORA_DROPOUT> --warmup-ratio <WARMUP_RATIO> \
  --logging-steps <LOGGING_STEPS> --seed <SEED>
```

This creates an adapter only. GGUF conversion, quantized inference serving, and deployment require a separately selected serving target and are not claimed as implemented.

The response contract remains the orchestrator's `/explain` endpoint. A tuned LLM changes how the explanation is phrased; it does not classify audio and does not replace RAG source retrieval.
