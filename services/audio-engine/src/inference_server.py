import json
import logging
import os

from fastapi import FastAPI, File, HTTPException, UploadFile, status

from src.inference import AudioEngine, MODEL_DIR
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

engine = AudioEngine()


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
        pathological_recall=meta.get("pathological_recall"),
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
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .wav PCG recordings are accepted.",
        )
    contents = await file.read()
    if len(contents) < 12 or contents[:4] != b"RIFF" or contents[8:12] != b"WAVE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed audio file. Missing standard RIFF/WAVE header.",
        )
    try:
        result = engine.analyze_wav(contents)
    except Exception as exc:
        logger.exception("Audio-engine inference failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE if not engine.loaded else status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to preprocess or infer on the PCG recording.",
        ) from exc

    try:
        import mlflow

        tracking = os.getenv("MLFLOW_TRACKING_URI")
        if tracking:
            mlflow.set_tracking_uri(tracking)
            with mlflow.start_run(run_name="onnx-inference"):
                mlflow.log_metrics(
                    {
                        "pathological_probability": result["pathological_probability"],
                        "inference_ms": result["inference_ms"],
                    }
                )
    except Exception:
        pass

    return AcousticInferenceResponse(**result)
