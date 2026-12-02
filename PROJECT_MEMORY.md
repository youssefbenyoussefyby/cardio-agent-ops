# CardioAgent-Ops — Project Memory & Tracking Log

> **Repository:** CardioAgent-Ops  
> **Course:** Mini Projet – Nouvelles Architectures | ENSIT (3GInfo GLID & NTS)  
> **Instructor:** Dr. Mehrez Boulares  
> **Deadline:** December 10, 2026  
> **Last Updated:** October 8, 2026  

---

## 1. System Overview & Core Constraints

CardioAgent-Ops is an end-to-end containerized medical decision-support platform for **cardio-acoustic analysis** (heart sound / PCG signals).

### Inviolable Constraints & Rules
- **Audio Evaluation Metric:** Maximizing **Recall** on the pathological heart sound class (not accuracy).
- **LLM Deployment:** Sovereign local inference, quantized (**INT4/GGUF**), zero clinical data leakage.
- **Inter-service Communication:** Strictly isolated internal virtual network (`docker-network`).
- **One-Command Deployment:** Stack must launch seamlessly via `docker compose up --build`.
- **Validation Guardrails:** All multi-agent outputs strictly validated via **Pydantic**.
- **Continuous Testing:** Pytest suite integrated into GitHub Actions CI/CD with coverage reports.

---

## 2. Microservices Architecture Tracker (6 Services)

| # | Microservice | Container Base | Port (Internal/Host) | Status | Key Responsibility |
|---|---|---|---|:---:|---|
| 1 | `llm-server` | Ollama / vLLM | `11434` / `11434` | ⚪ Not Started | Local quantized fine-tuned LLM inference (Qwen-2.5-7B or Llama-3.1-8B) |
| 2 | `vector-db` | Qdrant / ChromaDB | `6333` / `6333` | ⚪ Not Started | Store embeddings of ESC guidelines, cosine similarity search |
| 3 | `audio-engine` | Python + ONNX + Librosa | `8001` / Internal | 🟢 Completed | Preprocessing (2000Hz, MFCC), 5-algo benchmark, ONNX runtime inference |
| 4 | `agent-orchestrator` | Python + LangGraph | `8002` / Internal | 🟢 Completed | 3-agent graph (Analyst → Cardiologist RAG → Auditor) + Pydantic guardrails |
| 5 | `api-gateway` | FastAPI / Uvicorn | `8000` / `8000` | 🟡 In Progress | Single public entry point (`/analyze_pcg`), file ingestion and routing |
| 6 | `mlflow-server` | Official MLflow Image | `5000` / `5000` | ⚪ Not Started | Central experiment tracking, model registry, inference traceability |
| 7 | `prometheus` | prom/prometheus:3.5.0 | `9090` / `9090` | 🟢 Completed | Scrapes `/metrics` of every service + Qdrant (Docker only, no host install) |
| 8 | `grafana` | grafana/grafana:12.3.1 | `3000` / `3000` | 🟢 Completed | Provisioned dashboards over Prometheus (Docker only, no host install) |

*Status Legend:* ⚪ *Not Started* | 🟡 *In Progress* | 🟢 *Completed* | 🔴 *Blocked*

---

## 3. Detailed Technical Milestones & Checklist

### Milestone 1: Data Engineering & Audio Mining
- [ ] Merge PASCAL Heart Sound Challenge & PhysioNet/CinC Challenge datasets
- [ ] Harmonize sampling rate to 2000Hz
- [ ] Implement audio windowing (2s or 5s windows) & amplitude normalization
- [ ] Feature extraction pipeline: MFCCs, Zero Crossing Rate (ZCR), Mel-spectrograms
- [ ] Deliverable: `01_eda_data_wrangling.ipynb` notebook with class imbalance analysis

### Milestone 2: Audio Engine & 5-Algorithm MLOps Benchmark
- [x] Algorithm 1: Decision Tree on 1D MFCC tabular features
- [x] Algorithm 2: Support Vector Machine (SVM) with RBF kernel
- [x] Algorithm 3: Custom 2D CNN on Mel-spectrograms
- [x] Algorithm 4: Transfer Learning CNN (ResNet18/50 or VGG16)
- [x] Algorithm 5: Transformer-CNN Hybrid (AST / Conformer) for temporal S1/S2 heart sound dynamics
- [x] Log all hyperparameters, loss curves, confusion matrices, and metrics to MLflow
- [x] Select best model based on **Recall on Pathological Class**
- [x] Export winning model to `cardio_model.onnx`
- [x] Deliverable: `services/audio-engine/` with training scripts and ONNX inference engine

### Milestone 3: LLM Fine-Tuning (QLoRA) & Sovereignty
- [ ] Prepare cardiology instruction dataset (`medical_instructions.jsonl`)
- [ ] 4-bit QLoRA fine-tuning on Qwen-2.5-7B-Instruct or Llama-3.1-8B-Instruct (Unsloth / TRL)
- [ ] Track training and validation loss curves in MLflow
- [ ] Quantize adapter into GGUF format
- [ ] Setup `Modelfile` for `llm-server` (Ollama/vLLM)
- [ ] Deliverable: `services/llm-finetuning/` scripts and exported model artifacts

### Milestone 4: RAG Pipeline & ESC Guidelines Vector DB
- [ ] Ingest ESC (European Society of Cardiology) clinical guidelines
- [ ] Chunking & semantic embedding generation
- [ ] Index chunks and metadata in `vector-db` (Qdrant/ChromaDB)
- [ ] Implement similarity search & top-k retrieval utility
- [ ] Deliverable: `services/rag-engine/` indexing scripts and DB config

### Milestone 5: Multi-Agent System (LangGraph) & Guardrails
- [x] Define shared state schema for audio diagnosis and medical history (`ClinicalState` TypedDict)
- [x] Agent 1: **Analyst Agent** (deterministic triage: severity band, risk flags, referral hint)
- [x] Agent 2: **Cardiologist RAG Agent** (retrieves guidelines and writes the grounded explanation)
- [x] Agent 3: **Auditor Agent** (guardrail checks; bounded revise loop with audit feedback)
- [x] Pydantic output schemas (`AcousticResult`, `Citation`, `ExplainResponse`, typed graph state)
- [x] Deliverable: `services/agent-orchestrator/` with a compiled LangGraph `StateGraph`
- [x] `GRAPH_MODE=single` fallback keeps the original one-shot explainer reachable

### Milestone 6: API Gateway & Integration
- [x] Initial FastAPI application skeleton with `.wav` validation and file reading
- [x] Multi-stage Dockerfile (non-root `appuser`) and dependency configuration
- [x] Aligned endpoint: Added `POST /analyze_pcg` accepting `.wav` files with Pydantic response models
- [x] Hardened validation: RIFF/WAVE header validation, 0-byte check, max size limit (50MB)
- [x] Added health check `GET /health` with `HealthResponse` schema
- [x] Maintained backward compatibility with `/api/gateway/audio`
- [x] Structured into modular microservice directory `services/api-gateway/`
- [ ] Connect request dispatching to `audio-engine` and `agent-orchestrator`

### Milestone 7: Continuous Testing (Pytest Suite)
- [x] `test_audio.py`: unit tests for normalization, padding, truncation, and feature extraction (5/5 passed)
- [x] `test_api.py`: integration tests for `/analyze_pcg`, `/health`, invalid extensions, empty files, and corrupted headers (7/7 passed)
- [x] `pytest.ini` configured
- [x] Total 12/12 tests passing with 95% statement coverage on API Gateway
- [x] `test_orchestrator.py`: graph sequencing, auditor approval/rejection, bounded revision, single-pass fallback

### Milestone 8: Dockerization & Orchestration
- [x] Multi-stage Dockerfile for `services/api-gateway/` with healthcheck
- [x] Multi-stage Dockerfile for `services/audio-engine/` with healthcheck, baked ONNX, non-root user
- [x] Dockerfile for `services/agent-orchestrator/`
- [x] Multi-service `docker-compose.yml` defining all 6 microservices on `docker-network`
- [x] Ollama `Modelfile` in `models/llm/` (registers the fine-tuned GGUF as `cardio-q4`)
- [x] Verification on live Docker runtime with `docker compose up --build`
- [x] Prometheus 3.5.0 + Grafana 12.3.1 as **Docker services** (no host install): scrape config in `docker/prometheus/prometheus.yml`, provisioned datasource + dashboard in `docker/grafana/`, `/metrics` on every FastAPI service via `prometheus-fastapi-instrumentator`

### Milestone 9: CI/CD Pipeline (GitHub Actions)
- [x] Created `.github/workflows/mlops-ci-cd.yml`
- [x] Job 1: Setup Python 3.11, install dependencies, run Pytest with coverage reporting and XML artifact generation
- [x] Job 2: Build & validate API Gateway Docker container image via Buildx

### Milestone 10: Technical Report & Documentation
- [x] Notebook deliverable scaffold: `notebooks/01_eda_data_wrangling.ipynb`
- [ ] Benchmark comparison table of the 5 algorithms
- [ ] MLflow experiment screenshots and metric plots
- [ ] RAG retrieval evaluation & multi-agent interaction logs
- [ ] System architecture diagram & resource usage (VRAM/RAM)
- [ ] Final README and project presentation

---

## 4. Execution Log & History

| Date | Milestone / Component | Action / Changes Made | Next Planned Step |
|---|---|---|---|
| **2026-09-17** | **Project Setup** | Analyzed [Context.MD](file:///c:/Users/youss/Desktop/9alb/Context.MD); defined project structure, 6 microservices, and initialized `PROJECT_MEMORY.md`. | Scaffold repository directories and prepare Milestone 1 / Services. |
| **2026-09-17** | **API Gateway (Service 5)** | Implemented initial FastAPI gateway prototype (`main.py`), multi-stage Dockerfile (`Dockerfile`), `.dockerignore`, and dependencies (`requirements.txt`). | Align endpoint to `/analyze_pcg`, organize into `services/` layout. |
| **2026-09-17** | **Audit, Restructure & CI/CD** | Audited project against Context.MD. Fixed: added `/analyze_pcg` endpoint, RIFF/WAVE header validation, Pydantic schemas, and `/health`. Structured full 6-microservice folders (`services/api-gateway`, `audio-engine`, `agent-orchestrator`, `rag-engine`, `llm-finetuning`), created `docker-compose.yml`, Pytest suite (12 tests passing, 95% coverage), and GitHub Actions CI/CD pipeline (`.github/workflows/mlops-ci-cd.yml`). | Implement data download/wrangling in `01_eda_data_wrangling.ipynb` and start 5-algorithm benchmark in `audio-engine`. |
| **2026-10-08** | **Audio Engine (Service 3)** | Built the full audio-engine microservice: 2000 Hz / MFCC / Mel preprocessing, 5-algorithm benchmark (DT, SVM-RBF, Custom CNN, ResNet transfer, Transformer-CNN), MLflow logging, ONNX export by pathological recall, FastAPI `/analyze` on port 8001, multi-stage Dockerfile, compose healthcheck, and CI image build. | Wire api-gateway dispatch to audio-engine; run `--include-dl` training when a GPU/CPU torch extra is available. |
| **2026-11-12** | **Monitoring stack (Prometheus + Grafana)** | Added `prometheus-fastapi-instrumentator` to all four FastAPI services (`/metrics` with RED + `cardio_*` domain metrics), a per-service `CollectorRegistry` so several services can be imported in one process, `docker/prometheus/prometheus.yml` (6 scrape jobs), provisioned Grafana datasource + 15-panel `cardio-overview` dashboard, and two hardened Compose services (`cap_drop: ALL`, named volumes, healthchecks) on ports 9090/3000. Credentials come from `.env`, never from git. | Verify targets UP and the dashboard rendering live, then commit. |

---

## 5. Current Focus & Immediate Next Steps

1. **Milestone 1 (Data Wrangling):**
   - Populate `notebooks/01_eda_data_wrangling.ipynb` with real PASCAL and PhysioNet dataset ingestion scripts.
   - Run 2000Hz resampling and label balancing.
2. **Milestone 2 (Audio Engine Benchmark):**
   - Implement the 5 algorithms (Decision Tree, SVM, Custom CNN, ResNet transfer learning, Transformer-CNN hybrid).
   - Log runs to `mlflow-server` maximizing **Recall** on the pathological class and export to `cardio_model.onnx`.

