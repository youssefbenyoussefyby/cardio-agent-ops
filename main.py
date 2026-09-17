from fastapi import FastAPI, UploadFile, File, HTTPException, status
import logging

# Configure console logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api-gateway")

app = FastAPI(title="API Gateway")

@app.post("/api/gateway/audio", status_code=status.HTTP_200_OK)
async def upload_wav_file(file: UploadFile = File(...)):
    filename = file.filename or ""

    # Validate that the uploaded file ends with .wav
    if not filename.lower().endswith('.wav'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .wav audio files are allowed!"
        )

    # Read file content into memory to determine size
    contents = await file.read()
    file_size = len(contents)

    # Print the name of the entered .wav file to stdout/logs
    logger.info(f"[API-GATEWAY] Entered .WAV File Received: -> {filename} <-")
    logger.info(f"[API-GATEWAY] File Size: {file_size} bytes")

    return {
        "gateway": "api-gateway",
        "status": "Success",
        "receivedWavFile": filename,
        "sizeBytes": file_size
    }