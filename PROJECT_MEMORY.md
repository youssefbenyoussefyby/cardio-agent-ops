# CardioAgent-Ops — Project Memory & Tracking Log

> **Repository:** CardioAgent-Ops  
> **Course:** Mini Projet – Nouvelles Architectures | ENSIT (3GInfo GLID & NTS)  
> **Instructor:** Dr. Mehrez Boulares  
> **Deadline:** December 10, 2026  
> **Last Updated:** September 17, 2026  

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
| 3 | `audio-engine` | Python + ONNX + Librosa | `8001` / Internal | ⚪ Not Started | Preprocessing (2000Hz, MFCC), 5-algo benchmark, ONNX runtime inference |
| 4 | `agent-orchestrator` | Python + LangGraph | `8002` / Internal | ⚪ Not Started | 3-agent graph (Analyst → Cardiologist RAG → Auditor) + Pydantic guardrails |
| 5 | `api-gateway` | FastAPI / Uvicorn | `8000` / `8000` | ⚪ Not Started | Single public entry point (`/analyze_pcg`), file ingestion and routing |
| 6 | `mlflow-server` | Official MLflow Image | `5000` / `5000` | ⚪ Not Started | Central experiment tracking, model registry, inference traceability |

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
- [ ] Algorithm 1: Decision Tree on 1D MFCC tabular features
- [ ] Algorithm 2: Support Vector Machine (SVM) with RBF kernel
- [ ] Algorithm 3: Custom 2D CNN on Mel-spectrograms
- [ ] Algorithm 4: Transfer Learning CNN (ResNet18/50 or VGG16)
- [ ] Algorithm 5: Transformer-CNN Hybrid (AST / Conformer) for temporal S1/S2 heart sound dynamics
- [ ] Log all hyperparameters, loss curves, confusion matrices, and metrics to MLflow
- [ ] Select best model based on **Recall on Pathological Class**
- [ ] Export winning model to `cardio_model.onnx`
- [ ] Deliverable: `services/audio-engine/` with training scripts and ONNX inference engine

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
- [ ] Define shared state schema for audio diagnosis and medical history
- [ ] Agent 1: **Analyst Agent** (interprets ONNX acoustic probabilities)
- [ ] Agent 2: **Cardiologist RAG Agent** (retrieves ESC guidelines and generates clinical hypotheses)
- [ ] Agent 3: **Auditor Agent** (critiques recommendations, checks for hallucinations/contradictions)
- [ ] Pydantic output schemas (severity level, ESC references, recommendations, audit flags)
- [ ] Deliverable: `services/agent-orchestrator/` with compiled LangGraph workflow

### Milestone 6: API Gateway & Integration
- [ ] FastAPI entry point exposing `POST /analyze_pcg` accepting `.wav` files
- [ ] Request dispatching to `audio-engine` and `agent-orchestrator`
- [ ] Standardized clinical JSON response
- [ ] Health check and telemetry endpoints
- [ ] Deliverable: `services/api-gateway/`

### Milestone 7: Continuous Testing (Pytest Suite)
- [ ] `test_audio.py`: unit tests for resampling, feature extraction, ONNX inference
- [ ] `test_api.py`: integration tests for `/analyze_pcg` and edge cases (corrupted audio)
- [ ] `test_agents.py`: schema conformance tests and hallucination/guardrail tests
- [ ] Code coverage configuration (`pytest-cov`, minimum coverage target)

### Milestone 8: Dockerization & Orchestration
- [ ] Dedicated multi-stage Dockerfiles for all 6 microservices
- [ ] Unified `docker-compose.yml` with `docker-network`
- [ ] Persistent volume configurations (Qdrant storage, MLflow artifacts, Ollama models)
- [ ] Verification: single command launch `docker compose up --build`

### Milestone 9: CI/CD Pipeline (GitHub Actions)
- [ ] GitHub Actions workflow `.github/workflows/mlops-ci-cd.yml`
- [ ] Automated linting, pytest suite execution, and coverage artifact generation
- [ ] Container build verification on push/PR

### Milestone 10: Technical Report & Documentation
- [ ] Benchmark comparison table of the 5 algorithms
- [ ] MLflow experiment screenshots and metric plots
- [ ] RAG retrieval evaluation & multi-agent interaction logs
- [ ] System architecture diagram & resource usage (VRAM/RAM)
- [ ] Final README and project presentation

---

## 4. Execution Log & History

| Date | Milestone / Component | Action / Changes Made | Next Planned Step |
|---|---|---|---|
| **2026-09-17** | **Project Setup** | Analyzed [Context.MD](file:///c:/Users/youss/Desktop/9alb/Context.MD); defined project structure, 6 microservices, and initialized `PROJECT_MEMORY.md`. | Scaffold repository directories and prepare Milestone 1 (Data Engineering). |

---

## 5. Current Focus & Immediate Next Steps

1. **Scaffold Directory Structure:** Create the folder layout (`services/`, `data/`, `notebooks/`, `docker/`, `tests/`).
2. **Setup Data Ingestion:** Establish directory links and download scripts for PASCAL and PhysioNet datasets.
3. **Draft Milestone 1 Notebook:** Initialize `01_eda_data_wrangling.ipynb` for audio resampling (2000Hz) and normalization.
