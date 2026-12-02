# Troubleshooting

- **Drive mount/path:** run notebook 01 first; verify the exact confirmed dataset root and six directory names.
- **Missing/corrupt sidecars:** inspect notebook 01 manifest/report; do not repair or rename source data in place.
- **PDF methodology unavailable:** leave fold/window configuration unset; request the relevant pages as text or screenshots.
- **No GPU/CUDA:** the deep models can run on CPU, but training may take longer; confirm Colab runtime memory before full searches.
- **MLflow unreachable:** local results still save in `/content`; configure a URI reachable from Colab for durable runs.
- **ONNX parity failure:** verify the exact preprocessing config, class order, feature shape, and model metadata.
- **Docker unavailable:** validate Compose with `docker compose config --quiet`; end-to-end requires a running Docker Engine.
- **Redis unavailable:** gateway should fall back to model inference; inspect cache miss/error counters and Redis service health.
- **API/RAG issues:** check service `/health`, Compose logs, Qdrant readiness, and configured provider credentials.
