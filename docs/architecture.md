# Architecture

The repository has five application components: API Gateway, Audio Engine, Agent Orchestrator, RAG Engine, and an LLM fine-tuning utility. Docker Compose also runs Redis for acoustic prediction caching, Qdrant for guideline vectors, MLflow, Prometheus, and Grafana. QLoRA training exists as a configurable script but has not been run or connected to serving.

Request flow: browser or client → `POST /analyze_pcg` → Audio Engine ONNX prediction → Redis best-effort acoustic cache → LangGraph orchestrator → RAG/Qdrant retrieval → explanation and citations. Audio inference is required; explanation generation can degrade independently.

See [IMPLEMENTATION.md](../IMPLEMENTATION.md) and [README.md](../README.md) for the audited service contracts. The deployed ONNX artifact is the existing repository model; it is not the result of the new confirmed Drive dataset pipeline.
