# Model-artifact image for Kubernetes.
#
# Docker Compose mounts ./models into the audio engine. A cluster has no host
# folder to mount, so the served ONNX models and their metadata are shipped as a
# versioned image instead; an initContainer copies them into the audio-engine pod.
# Build with the models/ folder as the context (the dataset is never sent):
#
#   docker build -f docker/models/Dockerfile -t cardio-agent-ops/models:latest models
FROM busybox:1.37
COPY cardio_model_26.onnx cardio_model_26.json benchmark_report.json /models/
COPY variants/ /models/variants/
USER 1001
CMD ["ls", "-R", "/models"]
