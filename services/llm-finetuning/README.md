# LLM fine-tuning integration point

The current runnable explanation stage calls the Groq-hosted model `llama-3.3-70b-versatile` (configurable via `GROQ_MODEL`) through the orchestrator. The instruction data and training dependencies here are preparation only; no fine-tuning script or trained adapter is wired into the application yet.

For the later stage:

1. Review and de-identify instruction examples in `dataset/medical_instructions.jsonl`.
2. Define train/validation splits and an evaluation set that is kept out of training.
3. Implement and evaluate the chosen fine-tuning method, logging config and results to MLflow.
4. Deploy the tuned model behind any OpenAI-compatible endpoint (Groq-hosted or self-hosted).
5. Point the orchestrator at it by setting `GROQ_BASE_URL`/`GROQ_MODEL`; keep the ONNX audio classifier unchanged.

The response contract remains the orchestrator's `/explain` endpoint. A tuned LLM changes how the explanation is phrased; it does not classify audio and does not replace RAG source retrieval.
