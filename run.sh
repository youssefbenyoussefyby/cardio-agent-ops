#!/usr/bin/env bash
# CardioAgent-Ops: one script to run the whole project.
#
#   ./run.sh up          build and start the Docker Compose stack, index the guidelines,
#                        copy the training runs into MLflow, then run the pre-flight check
#   ./run.sh down        stop the stack (data volumes are kept)
#   ./run.sh status      containers and their health
#   ./run.sh check       pre-flight: 8 services + 3 real analyses through the agent chain
#   ./run.sh logs [svc]  follow logs (all services, or one)
#   ./run.sh test        the test suite (pytest)
#   ./run.sh train       re-run the classical benchmark (4 models) and merge all results
#   ./run.sh k8s         deploy the same images on the current Kubernetes context
#   ./run.sh k8s-status  pods, services and volumes in the cardio-agent-ops namespace
#   ./run.sh k8s-down    remove the deployment (keeps nothing; Compose is unaffected)
#
# Works in Git Bash on Windows, Linux and macOS. Needs Docker; `k8s` also needs kubectl
# and a cluster (Docker Desktop: Settings > Kubernetes > Enable; or kind / minikube).
# PYTHON=/path/to/python overrides the interpreter used for the helper tools.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
NS=cardio-agent-ops
K8S_PORT_OFFSET=10000
PF_PIDS="$ROOT/.k8s-port-forward.pids"
find_python() {  # first interpreter that actually runs (skips the Windows Store "python3" stub)
  local c
  for c in python python3 py; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
      command -v "$c"; return
    fi
  done
}
PYTHON="${PYTHON:-$(find_python)}"

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!! \033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mxx \033[0m %s\n' "$*" >&2; exit 1; }

has_py_module() { [ -n "$PYTHON" ] && "$PYTHON" -c "import $1" >/dev/null 2>&1; }

env_value() {  # read KEY from .env without sourcing it (values may contain shell characters)
  [ -f .env ] || return 0
  grep -E "^$1=" .env | tail -n1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//'
}

require_docker() {
  command -v docker >/dev/null || die "Docker is not installed"
  docker info >/dev/null 2>&1 || die "Docker is not running (start Docker Desktop)"
}

ensure_env() {
  if [ ! -f .env ]; then
    cp .env.example .env
    warn ".env created from .env.example: add GROQ_API_KEY for LLM explanations (the offline writer is used without it)"
  fi
}

wait_http() {  # wait_http URL SECONDS NAME
  local url=$1 limit=$2 name=$3 waited=0
  until curl -fsS -m 5 "$url" >/dev/null 2>&1; do
    sleep 5; waited=$((waited + 5))
    [ "$waited" -ge "$limit" ] && die "$name did not become ready at $url within ${limit}s"
  done
  say "$name ready"
}

index_guidelines() {  # index_guidelines QDRANT_URL RAG_URL
  local qdrant=$1 rag=$2 points
  points=$(curl -fsS -m 5 "$qdrant/collections/cardio_guidelines" 2>/dev/null \
           | sed -n 's/.*"points_count":\([0-9]*\).*/\1/p')
  if [ "${points:-0}" -gt 0 ]; then
    say "guidelines already indexed ($points chunks)"
  elif ! ls guidelines/*.pdf >/dev/null 2>&1; then
    warn "no guideline PDFs in guidelines/ (not in git, copyright): RAG answers will have no citations"
  elif ! has_py_module httpx; then
    warn "python with httpx not found: index later with: python services/rag-engine/src/ingest.py --base-url $rag"
  else
    say "indexing the ESC guideline PDFs (a few minutes on CPU)"
    "$PYTHON" services/rag-engine/src/ingest.py --base-url "$rag" --manifest guidelines/manifest.json
  fi
}

sync_mlflow() {  # sync_mlflow SERVER_URL
  if has_py_module mlflow; then
    say "copying training runs (mlruns/) into the MLflow server"
    "$PYTHON" tools/sync_mlruns.py --server "$1" 2>&1 | grep -E "^copied|->" | tail -n 5 || true
  else
    warn "python with mlflow not found: skip copying training runs (python tools/sync_mlruns.py --server $1)"
  fi
}

urls() {  # urls PORT_OFFSET
  local o=${1:-0}
  cat <<EOF

  Web UI + API     http://localhost:$((8005 + o))      (POST /analyze_pcg, docs at /docs)
  MLflow           http://localhost:$((5000 + o))
  Grafana          http://localhost:$((3000 + o))      (admin / GRAFANA_ADMIN_PASSWORD from .env)
  Prometheus       http://localhost:$((9090 + o))
EOF
}

# --------------------------------------------------------------------------- compose
cmd_up() {
  require_docker
  ensure_env
  say "building images and starting the stack"
  docker compose up -d --build
  wait_http http://localhost:8001/ready 600 "audio-engine"
  wait_http http://localhost:8003/health 600 "rag-engine"
  wait_http http://localhost:8005/health 300 "api-gateway"
  index_guidelines http://localhost:6333 http://127.0.0.1:8003
  sync_mlflow http://localhost:5000
  cmd_check
  urls 0
}

cmd_down()   { require_docker; docker compose down; }
cmd_status() { require_docker; docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"; }
cmd_logs()   { require_docker; docker compose logs -f --tail 100 "$@"; }

cmd_check() {
  [ -n "$PYTHON" ] || die "python not found (set PYTHON=...)"
  "$PYTHON" tools/demo_check.py "$@"
}

cmd_test() {
  [ -n "$PYTHON" ] || die "python not found"
  has_py_module pytest || die "pytest not installed: pip install -r requirements-dev.txt"
  "$PYTHON" -m pytest -q tests/
}

cmd_train() {
  has_py_module xgboost || die "training needs: pip install -r services/audio-engine/requirements-train.txt"
  [ -f data/dset/folds.csv ] || die "dataset missing: python tools/fetch_dataset.py"
  say "classical benchmark: Decision Tree, SVM, Random Forest, XGBoost (3 official folds + export)"
  local uri
  uri=$("$PYTHON" -c "import pathlib; print(pathlib.Path('mlruns').resolve().as_uri())")
  (cd services/audio-engine && MLFLOW_TRACKING_URI="$uri" "$PYTHON" -m src.train_benchmark \
      --dataset ../../data/dset --models random_forest,xgboost --export-dir ../../models \
      --runs-dir ../../models/classical_runs)
  say "merging with the deep-model runs and applying the selection rule"
  "$PYTHON" tools/merge_benchmark.py
  warn "deep models take hours on CPU; run them with: (cd services/audio-engine && python -m src.train_deep --help)"
}

# --------------------------------------------------------------------------- kubernetes
require_k8s() {
  command -v kubectl >/dev/null || die "kubectl not found"
  kubectl cluster-info >/dev/null 2>&1 \
    || die "no Kubernetes cluster: enable it in Docker Desktop (Settings > Kubernetes) or start kind/minikube"
}

load_images() {  # make locally built images visible to the cluster
  local ctx images
  ctx=$(kubectl config current-context)
  images="cardio-agent-ops/audio-engine:latest cardio-agent-ops/rag-engine:latest \
cardio-agent-ops/agent-orchestrator:latest cardio-agent-ops/api-gateway:latest cardio-agent-ops/models:latest"
  case "$ctx" in
    kind-*)     for i in $images; do kind load docker-image "$i" --name "${ctx#kind-}"; done ;;
    minikube)   for i in $images; do minikube image load "$i"; done ;;
    *)          say "context '$ctx' shares the Docker image store (Docker Desktop): no image load needed" ;;
  esac
}

stop_port_forwards() {
  if [ -f "$PF_PIDS" ]; then
    while read -r pid; do kill "$pid" 2>/dev/null || true; done < "$PF_PIDS"
    rm -f "$PF_PIDS"
  fi
}

port_forward() {  # port_forward SERVICE PORT
  kubectl -n "$NS" port-forward "svc/$1" "$(( $2 + K8S_PORT_OFFSET )):$3" >/dev/null 2>&1 &
  echo $! >> "$PF_PIDS"
}

cmd_k8s() {
  require_docker
  require_k8s
  ensure_env
  say "building the service images and the model-artifact image"
  docker compose build audio-engine rag-engine agent-orchestrator api-gateway
  docker build -q -f docker/models/Dockerfile -t cardio-agent-ops/models:latest models
  load_images

  say "namespace, secret and monitoring config"
  kubectl apply -f k8s/namespace.yaml
  local groq grafana_pw
  groq=$(env_value GROQ_API_KEY); grafana_pw=$(env_value GRAFANA_ADMIN_PASSWORD)
  kubectl -n "$NS" create secret generic cardio-secrets \
      --from-literal=GROQ_API_KEY="${groq}" --from-literal=GRAFANA_ADMIN_PASSWORD="${grafana_pw:-cardio-local}" \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n "$NS" create configmap prometheus-config --from-file=docker/prometheus/prometheus.yml \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n "$NS" create configmap grafana-datasources --from-file=docker/grafana/provisioning/datasources \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n "$NS" create configmap grafana-dashboard-providers --from-file=docker/grafana/provisioning/dashboards \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n "$NS" create configmap grafana-dashboards --from-file=docker/grafana/dashboards \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null

  say "applying k8s/ (kustomize)"
  kubectl apply -k k8s/
  # New images under the same :latest tag: restart so pods pick them up.
  kubectl -n "$NS" rollout restart deployment/audio-engine deployment/rag-engine \
      deployment/agent-orchestrator deployment/api-gateway >/dev/null
  say "waiting for the rollouts (first start downloads the embedding model)"
  for d in redis vector-db mlflow-server audio-engine rag-engine agent-orchestrator api-gateway prometheus grafana; do
    kubectl -n "$NS" rollout status "deployment/$d" --timeout=600s
  done

  say "port-forwarding to localhost (ports + $K8S_PORT_OFFSET, so Compose can keep running)"
  stop_port_forwards
  port_forward api-gateway 8005 8000
  port_forward audio-engine 8001 8001
  port_forward agent-orchestrator 8002 8002
  port_forward rag-engine 8003 8003
  port_forward vector-db 6333 6333
  port_forward mlflow-server 5000 5000
  port_forward prometheus 9090 9090
  port_forward grafana 3000 3000
  wait_http "http://localhost:$((8005 + K8S_PORT_OFFSET))/health" 60 "api-gateway (k8s)"

  index_guidelines "http://localhost:$((6333 + K8S_PORT_OFFSET))" "http://127.0.0.1:$((8003 + K8S_PORT_OFFSET))"
  sync_mlflow "http://localhost:$((5000 + K8S_PORT_OFFSET))"
  cmd_check --port-offset "$K8S_PORT_OFFSET"
  urls "$K8S_PORT_OFFSET"
  echo "  Port-forwards run in the background; stop them with ./run.sh k8s-down"
}

cmd_k8s_status() {
  require_k8s
  kubectl -n "$NS" get deployments,pods,services,pvc
}

cmd_k8s_down() {
  stop_port_forwards
  require_k8s
  kubectl delete namespace "$NS" --ignore-not-found
}

case "${1:-up}" in
  up)          cmd_up ;;
  down)        cmd_down ;;
  status)      cmd_status ;;
  check)       shift; cmd_check "$@" ;;
  logs)        shift; cmd_logs "$@" ;;
  test)        cmd_test ;;
  train)       cmd_train ;;
  k8s)         cmd_k8s ;;
  k8s-status)  cmd_k8s_status ;;
  k8s-down)    cmd_k8s_down ;;
  -h|--help|help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//' ;;
  *)           die "unknown command '$1' (see ./run.sh help)" ;;
esac
