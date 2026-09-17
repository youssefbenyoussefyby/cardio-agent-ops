# Project Context: CardioAgent-Ops

**Course:** Mini Projet – Nouvelles Architectures
**Institution:** ENSIT (École Nationale Supérieure d'Ingénieurs de Tunis)
**Section:** 3GInfo – GLID & NTS
**Instructor:** Dr. Mehrez Boulares
**Due date:** December 10, 2026

## 1. Overview

CardioAgent-Ops is a containerized, end-to-end medical decision-support platform for **cardio-acoustic analysis** (heart sound / PCG signal analysis). It combines:

- Audio signal processing & MLOps (benchmarking classical ML and deep learning models)
- LLM fine-tuning (QLoRA/PEFT) on a medical corpus
- A RAG pipeline grounded in clinical guidelines
- A multi-agent system (LangGraph) for reasoning
- Continuous testing and CI/CD (MLOps "CT" — Continuous Training/Testing)

The whole system is split into **6 containerized microservices** orchestrated with Docker Compose, aimed at portability and isolation of heavy dependencies (PyTorch, Qdrant, vLLM/Ollama, Librosa) for a hospital-like deployment environment.

## 2. Pedagogical / Technical Objectives

- **Data Engineering & Audio Mining:** merge, clean, harmonize and rebalance two heterogeneous reference datasets — *PASCAL Heart Sound Challenge* and *PhysioNet/CinC Challenge*.
- **Benchmarking & MLOps Audio Engine:** train and compare **5 algorithms** (Decision Tree, SVM, Custom CNN, ResNet Transfer Learning, Transformer-CNN), log metrics/artifacts to **MLflow**, export the best model to **ONNX**.
- **LLM Fine-Tuning (QLoRA/PEFT) & Governance:** fine-tune an open-source model (Qwen-2.5-7B-Instruct or Llama-3.1-8B-Instruct) on a medical corpus, track training loss in MLflow, load the adapter/GGUF quantization onto the sovereign LLM server.
- **RAG Pipeline & Vector DB:** index ESC (European Society of Cardiology) clinical guidelines into a vector database (Qdrant or ChromaDB) to ground the LLM's medical reasoning.
- **Quality Assurance & CI/CD/CT:** GitHub Actions pipeline running automated tests (unit, API integration, LLM conformance) with coverage measured via **Pytest**.
- **Guardrails & Industrialization:** quantized LLM inference (INT4/INT8) without data leakage, inference metrics tracked in MLflow, output structure validated with **Pydantic**.

## 3. Microservices Architecture (6 services)

All services communicate over an internal virtual network (`docker-network`).

| # | Service | Container base | Role |
|---|---------|----------------|------|
| 1 | `llm-server` | Ollama or vLLM official image | Runs the quantized (INT4/GGUF) fine-tuned LLM locally after QLoRA fine-tuning specialized in cardiology |
| 2 | `vector-db` | Qdrant or ChromaDB official image | Stores embeddings of ESC guidelines, performs cosine similarity search |
| 3 | `audio-engine` | Python + ONNX Runtime & Librosa | Signal preprocessing (resample to 2000Hz, normalization, MFCC extraction), runs the 5-algorithm benchmark, MLflow tracking, ONNX Runtime inference |
| 4 | `agent-orchestrator` | Python + LangGraph | Orchestrates the multi-agent chain (Analyst → Cardiologist RAG → Auditor), talks to `vector-db` and `llm-server`, applies Pydantic guardrails |
| 5 | `api-gateway` | FastAPI / Uvicorn | Single entry point (`/analyze_pcg` endpoint), routes audio `.wav` requests between client, audio engine and orchestrator |
| 6 | `mlflow-server` | MLflow official image | Centralizes experiment tracking (metrics, hyperparameters), model registry, real-time inference traceability |

## 4. Required Technologies

- **Containers/Orchestration:** Docker, Docker Compose
- **ML/DL:** Decision Tree, SVM (RBF kernel), Custom CNN, ResNet18/50 or VGG16 (transfer learning), Transformer-CNN hybrid (AST/Conformer)
- **MLOps:** MLflow (tracking + model registry)
- **LLM:** Qwen-2.5-7B-Instruct or Llama-3.1-8B-Instruct, QLoRA/PEFT fine-tuning, GGUF export, Ollama/vLLM serving
- **RAG:** Qdrant or ChromaDB
- **Agents:** LangGraph
- **API:** FastAPI
- **Validation:** Pydantic
- **Testing:** Pytest (+ coverage)
- **CI/CD:** GitHub Actions

## 5. Technical Milestones

1. **Data Wrangling & Mining:** merge PASCAL + PhysioNet, resample to 2000Hz, normalize (2s or 5s windows), extract features (MFCC, ZCR, spectrograms).
2. **MLOps Audio Engine (benchmark 5 algorithms):**
   - Decision Tree on 1D features (MFCC)
   - SVM with RBF kernel
   - Custom 2D CNN on Mel spectrograms
   - Pretrained CNN (transfer learning) with ResNet18/50 or VGG16 backbone
   - Transformer-CNN hybrid (AST/Conformer) to capture temporal structure of S1/S2 heart sounds
   - Constraint: log every run to MLflow, select the model maximizing **Recall** on the pathological class, export to ONNX.
3. **LLM Fine-Tuning (QLoRA) & Model Registry:** prepare medical JSONL dataset, 4-bit QLoRA fine-tuning (Qwen-2.5-7B or Llama-3.1-8B), track loss curves in MLflow, export to GGUF in `llm-server`.
4. **RAG Pipeline & Vector DB:** chunk, embed and index ESC clinical guidelines in `vector-db` (Qdrant/ChromaDB).
5. **Multi-Agents (LangGraph) & Guardrails:** implement a 3-agent state graph (Analyst, Cardiologist RAG, Auditor), validate output structure with Pydantic.
6. **Continuous Testing (CT) & Pytest Suite:** audio unit tests (`test_audio.py`), API integration tests (`test_api.py`), LLM schema conformance tests (`test_agents.py`).
7. **Docker Containerization & Orchestration:** multi-stage Dockerfiles, `docker-compose.yml` interconnecting all 6 microservices on `docker-network`.
8. **CI/CD Pipeline (GitHub Actions) & Inference:** `.github/workflows/mlops-ci-cd.yml` automating tests and build of the API Gateway (`/analyze_pcg`).

## 6. Expected Deliverables (single Git repository)

- `01_eda_data_wrangling.ipynb` — Data engineering & audio notebook: PASCAL + PhysioNet merge, cleaning, visualization, data mining.
- `audio_engine/` — Training scripts for the 5+ algorithms, MLflow tracking, exported `cardio_model.onnx`.
- `llm_finetuning/` — Instruction dataset, QLoRA training script (Unsloth/TRL), MLflow tracking, GGUF/Ollama export artifacts.
- `tests/` — Pytest suite covering signal transforms, API Gateway, and agent schemas.
- `.github/workflows/mlops-ci-cd.yml` — GitHub Actions running tests and coverage on every commit.
- `rag_engine/` — Chunking/embedding scripts and `vector-db` container configuration (Qdrant/ChromaDB).
- `agents/` — LangGraph graph code, prompts, and Pydantic schemas.
- `docker/` — One dedicated Dockerfile per microservice (6 total) + a working `docker-compose.yml` (must run via `docker compose up --build`).
- `api/` — FastAPI code (`main.py`) and integration scripts.
- **Technical report (PDF/Readme):** detailed benchmark of the 5+ ML/DL algorithms, MLflow experiment tracking, pytest-cov coverage report, RAG evaluation, 6-microservice architecture diagram, memory/VRAM consumption.

## 7. Key Constraints to Remember

- Model selection metric for the audio benchmark: **Recall** on the pathological class (not accuracy).
- LLM inference must be quantized (INT4/INT8) and must not leak data.
- All 6 microservices must be independently containerized and communicate only via the internal Docker network.
- The full stack must be launchable with a single command: `docker compose up --build`.