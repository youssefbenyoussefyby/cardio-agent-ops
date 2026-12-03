"""Pre-flight check before a demo: every service healthy, then real analyses.

Standard library only, so it runs from any Python:

    python tools/demo_check.py                 # health + 3 demo recordings
    python tools/demo_check.py --wav my.wav    # health + your own file
    python tools/demo_check.py --port-offset 10000   # Kubernetes (run.sh k8s forwards port+10000)

Exit code 0 means the stack is ready to present.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DSET = ROOT / "data" / "dset" / "wav"

# Held-out PhysioNet recordings (test fold 3) chosen to show the three cases
# worth discussing: a clear normal, a clear abnormal, and a false positive.
DEMO_WAVS = [
    ("clear normal", DSET / "normal" / "e00288.wav"),
    ("clear abnormal", DSET / "abnormal" / "a0004.wav"),
    ("false positive (labelled normal)", DSET / "normal" / "a0351.wav"),
]

CHECKS = [
    ("api-gateway", "http://localhost:8005/health"),
    ("audio-engine", "http://localhost:8001/ready"),
    ("agent-orchestrator", "http://localhost:8002/health"),
    ("rag-engine", "http://localhost:8003/health"),
    ("vector-db (Qdrant)", "http://localhost:6333/collections/cardio_guidelines"),
    ("mlflow-server", "http://localhost:5000/health"),
    ("prometheus", "http://localhost:9090/-/ready"),
    ("grafana", "http://localhost:3000/api/health"),
]


PORT_OFFSET = 0


def _url(url: str) -> str:
    """Shift a localhost port by PORT_OFFSET (Kubernetes port-forwards)."""
    return re.sub(r"localhost:(\d+)", lambda m: f"localhost:{int(m.group(1)) + PORT_OFFSET}", url)


def _get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    url = _url(url)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:
        return 0, str(exc)


def _summary(name: str, body: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return body.strip()[:60]
    if name == "agent-orchestrator":
        return f"writer={data.get('writer') or data.get('model')} provider={data.get('provider')}"
    if name.startswith("vector-db"):
        return f"{data.get('result', {}).get('points_count', '?')} guideline chunks indexed"
    if name == "audio-engine":
        return f"default={data.get('default_model_variant', data.get('status'))}"
    return str(data.get("status", ""))[:60]


def _analyze(path: Path, variant: str | None) -> dict:
    boundary = uuid.uuid4().hex
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
        "Content-Type: audio/wav\r\n\r\n".encode() + path.read_bytes() + b"\r\n"
    ]
    if variant:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model_variant\"\r\n\r\n{variant}\r\n".encode()
        )
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        _url("http://localhost:8005/analyze_pcg"), data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wav", type=Path, action="append", help="analyse this file instead of the demo set")
    parser.add_argument("--variant", default=None, help="model variant (default: the engine's default)")
    parser.add_argument("--port-offset", type=int, default=0, help="add to every localhost port")
    args = parser.parse_args(argv)
    global PORT_OFFSET
    PORT_OFFSET = args.port_offset

    ok = True
    print("Services")
    for name, url in CHECKS:
        code, body = _get(url)
        good = code == 200
        ok &= good
        print(f"  {'OK ' if good else 'FAIL'} {name:<20} {_summary(name, body) if good else body[:80]}")

    code, body = _get("http://localhost:8005/api/models")
    if code == 200:
        data = json.loads(body)
        names = ", ".join(m["model_variant"] for m in data.get("models", []))
        print(f"  Models loaded: {names} (default {data.get('default_model_variant')})")

    wavs = [("your file", p) for p in args.wav] if args.wav else DEMO_WAVS
    print("\nAnalyses (gateway -> audio -> analyst -> RAG -> cardiologist -> auditor)")
    for label, path in wavs:
        if not path.exists():
            print(f"  SKIP {label}: {path} not found")
            continue
        started = time.perf_counter()
        try:
            data = _analyze(path, args.variant)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            ok = False
            print(f"  FAIL {label}: {exc}")
            continue
        seconds = time.perf_counter() - started
        acoustic = data.get("acoustic_result") or {}
        details = data.get("details") or {}
        approved = details.get("audit_status") == "approved"
        ok &= approved and data.get("explanation_status") == "generated"
        print(
            f"  {'OK ' if approved else 'FAIL'} {label:<34} {acoustic.get('algorithm')}: "
            f"{acoustic.get('predicted_class')} p={acoustic.get('pathological_probability')} "
            f"thr={acoustic.get('threshold')} | audit={details.get('audit_status')} "
            f"writer={details.get('explanation_writer')} citations={len(data.get('citations') or [])} "
            f"| {seconds:.1f}s"
        )
    print("\nREADY" if ok else "\nNOT READY: fix the FAIL lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
