import json
import logging
import os
import time

from fastapi import FastAPI, File, HTTPException, UploadFile, status

from src.inference import AudioEngine, MODEL_DIR
from src.metrics import (
    ANALYSIS_ERRORS,
    ANALYSIS_SECONDS,
    MODEL_INFERENCE_MS,
    PREDICTIONS,
    instrument_app,
    publish_model_info,
)
from src.schemas import (
    AcousticInferenceResponse,
    BenchmarkSummaryResponse,
    HealthResponse,
    ModelInfoResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
)
logger = logging.getLogger("audio-engine")

app = FastAPI(
    title="CardioAgent-Ops Audio Engine",
    description="Service 3: PCG preprocessing, 5-algorithm MLOps benchmark, ONNX inference",
    version="1.0.0",
)

# Prometheus: RED metrics per route + the /metrics endpoint scraped by the
# Prometheus container (see docker-compose.yml and docker/prometheus).
instrument_app(app)

engine = AudioEngine()
# Publish the served model identity (candidate, threshold, sha256) so Grafana
# can show which model answered the requests.
publish_model_info({**engine.meta, "model_path": str(engine.model_path)})


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    if not engine.loaded:
        raise HTTPException(status_code=503, detail="ONNX model is not loaded")
    return HealthResponse(
        status="healthy",
        model_loaded=engine.loaded,
        model_algorithm=engine.meta.get("algorithm"),
    )


@app.get("/ready")
async def readiness_check() -> dict[str, str]:
    if not engine.loaded:
        raise HTTPException(status_code=503, detail="ONNX model is not loaded")
    return {"status": "ready", "model": str(engine.model_path)}


@app.get("/model", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    meta = engine.meta
    return ModelInfoResponse(
        algorithm=str(meta.get("algorithm", "unknown")),
        input_type=str(meta.get("input_type", "mfcc_vector")),
        n_features=meta.get("n_features"),
        class_names=list(meta.get("class_names", ["normal", "pathological"])),
        candidate=meta.get("candidate"),
        threshold=meta.get("threshold"),
        pathological_recall=meta.get("pathological_recall"),
        pathological_precision=meta.get("pathological_precision"),
        specificity=meta.get("specificity"),
        onnx_sha256=meta.get("served_onnx_sha256"),
        model_path=str(engine.model_path),
        notes=meta.get("notes"),
    )


@app.get("/benchmark", response_model=BenchmarkSummaryResponse)
async def benchmark_report() -> BenchmarkSummaryResponse:
    report_path = MODEL_DIR / "benchmark_report.json"
    if not report_path.exists():
        return BenchmarkSummaryResponse()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    return BenchmarkSummaryResponse(**payload)


@app.post("/analyze", response_model=AcousticInferenceResponse)
@app.post("/infer", response_model=AcousticInferenceResponse)
async def analyze_pcg(file: UploadFile = File(...)) -> AcousticInferenceResponse:
    filename = file.filename or "unknown.wav"
    if not filename.lower().endswith(".wav"):
        ANALYSIS_ERRORS.labels(reason="not_a_wav").inc()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .wav PCG recordings are accepted.",
        )
    contents = await file.read()
    if len(contents) < 12 or contents[:4] != b"RIFF" or contents[8:12] != b"WAVE":
        ANALYSIS_ERRORS.labels(reason="bad_riff_header").inc()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed audio file. Missing standard RIFF/WAVE header.",
        )
    started = time.perf_counter()
    try:
        result = engine.analyze_wav(contents)
    except Exception as exc:
        ANALYSIS_ERRORS.labels(reason="inference_failed").inc()
        logger.exception("Audio-engine inference failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE if not engine.loaded else status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to preprocess or infer on the PCG recording.",
        ) from exc

    algorithm = str(result.get("algorithm", "unknown"))
    ANALYSIS_SECONDS.labels(algorithm=algorithm).observe(time.perf_counter() - started)
    MODEL_INFERENCE_MS.labels(algorithm=algorithm).observe(float(result.get("inference_ms", 0.0)))
    PREDICTIONS.labels(
        predicted_class=str(result.get("predicted_class", "unknown")),
        algorithm=algorithm,
    ).inc()

    try:
        import mlflow

        tracking = os.getenv("MLFLOW_TRACKING_URI")
        if tracking:
            mlflow.set_tracking_uri(tracking)
            mlflow.set_experiment("audio-engine-inference")
            with mlflow.start_run(run_name="onnx-inference"):
                mlflow.log_params(
                    {
                        "algorithm": result["algorithm"],
                        "model_path": str(engine.model_path),
                        "model_sha256": result.get("model_sha256") or "",
                        "threshold": result.get("threshold")
                        if result.get("threshold") is not None
                        else "",
                        "sampling_rate_hz": result["sampling_rate_hz"],
                        "window_seconds": result["window_seconds"],
                    }
                )
                mlflow.set_tags({"predicted_class": result["predicted_class"]})
                mlflow.log_metrics(
                    {
                        "pathological_probability": result["pathological_probability"],
                        "inference_ms": result["inference_ms"],
                    }
                )
    except Exception:
        pass

    return AcousticInferenceResponse(**result)
