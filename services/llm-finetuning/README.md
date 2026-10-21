# LLM fine-tuning integration point

The current runnable explanation stage uses the host Ollama model `llama3.2:3b` directly. The instruction data and training dependencies here are preparation only; no fine-tuning script or trained adapter is wired into the application yet.

For the later stage:

1. Review and de-identify instruction examples in `dataset/medical_instructions.jsonl`.
2. Define train/validation splits and an evaluation set that is kept out of training.
3. Implement and evaluate the chosen fine-tuning method, logging config and results to MLflow.
4. Export/merge/quantize to a format supported by the serving Ollama installation.
5. Create a versioned Ollama model and change `OLLAMA_MODEL`; keep the ONNX audio classifier unchanged.

The response contract remains the orchestrator's `/explain` endpoint. A tuned LLM changes how the explanation is phrased; it does not classify audio and does not replace RAG source retrieval.
