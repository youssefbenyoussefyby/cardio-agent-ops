# Docker

Compose configuration is in [docker-compose.yml](../docker-compose.yml). The model directory is mounted into services so the ONNX artifact can be updated without rebuilding application images. Run `docker compose config --quiet` to validate the Compose file and `docker compose up --build` to launch. A local end-to-end run still requires Docker Desktop/Engine. Redis is internal to the Compose network and is not exposed on the host.

## GitHub Container Registry

On pushes to `youssef_kd`, GitHub Actions builds and pushes preview images for the four application services after the Python test and dependency-audit jobs pass. Each image receives `preview-youssef_kd` and `sha-<short-commit>` tags at `ghcr.io/<owner>/<repository>/<service>`. These are preview code images; publishing them does not promote a model or certify a production deployment.

Pushes to `main`, `master`, and version tags use the release GHCR job, which additionally waits for the model-contract and Compose smoke jobs. The workflow authenticates with its scoped `GITHUB_TOKEN` (`packages: write`); no personal access token is required for publishing.
