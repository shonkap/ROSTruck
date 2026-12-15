#!/usr/bin/env bash
# The mission-planning LLM. Runs on any PC that can reach the truck; use one PC at a time.
#   ./scripts/llm.sh start            plan for the real truck
#   ./scripts/llm.sh start sim        plan for the simulator on this PC
#   ./scripts/llm.sh stop | logs | status
# Settings (environment): LINKS, LLM_MODEL, LABELS, AUTO_RUN - see docker/docker-compose.llm.yml
# GPU=nvidia|amd|cpu overrides the detection.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
F="$REPO/docker/docker-compose.llm"
D=(docker)
# A GPU needs the native engine, which Docker Desktop installs alongside as context "default".
if docker --context default info >/dev/null 2>&1; then D=(docker --context default); fi
C=("${D[@]}" compose -f "$F.yml")

gpu() {
    if [ -n "${GPU:-}" ]; then echo "$GPU"; return; fi
    if [ "$("${D[@]}" info --format '{{.OperatingSystem}}')" = "Docker Desktop" ]; then echo cpu; return; fi
    if "${D[@]}" run --rm --gpus all --entrypoint true ollama/ollama:latest >/dev/null 2>&1; then echo nvidia; return; fi
    if [ -e /dev/kfd ] && ! command -v nvidia-smi >/dev/null; then echo amd; return; fi
    echo cpu
}

case "${1:-}" in
    start)
        G="$(gpu)"
        SIM=http://127.0.0.1:8080
        case "$G" in
            nvidia) C+=(-f "$F.gpu.yml") ;;
            amd)    C+=(-f "$F.amd.yml") ;;
            *)      SIM=http://host.docker.internal:8080
                    export LLM_THREADS="${LLM_THREADS:-$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)}" ;;
        esac
        if [ "${2:-}" = sim ]; then export LINKS="wifi=$SIM" LABELS="${LABELS:-red_bin}"; fi
        echo "running the LLM on: $G"
        [ "$G" != cpu ] || echo "  (slow - for the GPU: ./scripts/install-docker-gpu.sh)"
        "${C[@]}" up -d --force-recreate
        echo "the first start downloads the model; follow it with: ./scripts/llm.sh logs" ;;
    stop)   "${C[@]}" down ;;
    logs)   "${C[@]}" logs -f --tail 50 agent ;;
    status) "${C[@]}" ps; "${C[@]}" exec ollama ollama ps ;;
    *) sed -n '2,7p' "$0"; exit 1 ;;
esac
