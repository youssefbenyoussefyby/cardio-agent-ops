# API

The public audio endpoint is `POST /analyze_pcg`; preserve its existing upload and response contract. Service endpoints and validation rules are documented in [IMPLEMENTATION.md](../IMPLEMENTATION.md) and [TESTING_GUIDE.md](../TESTING_GUIDE.md). The gateway caches only the acoustic result; explanation orchestration remains a separate stage.
