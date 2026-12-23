#!/usr/bin/env bash
# Quick environment & service health-check before launching SFT, RL, or VCR-Bench evaluation.
# Usage:
#   T2I_HEALTH_URL=http://127.0.0.1:9022/health \
#   I2I_HEALTH_URL=http://127.0.0.1:9033/health \
#   REFLECT_JUDGE_API_BASE=http://127.0.0.1:8000/v1 \
#   PLAN_JUDGE_API_BASE=http://127.0.0.1:8001/v1 \
#   bash tools/check_services.sh
set -euo pipefail

T2I_HEALTH="${T2I_HEALTH_URL:-http://127.0.0.1:9022/health}"
I2I_HEALTH="${I2I_HEALTH_URL:-http://127.0.0.1:9033/health}"
REFLECT_BASE="${REFLECT_JUDGE_API_BASE:-http://127.0.0.1:8000/v1}"
PLAN_BASE="${PLAN_JUDGE_API_BASE:-}"

check_url() {
    local label="$1"
    local url="$2"
    if curl -fsS --max-time 5 "${url}" >/dev/null 2>&1; then
        echo "[OK]   ${label}: ${url}"
    else
        echo "[FAIL] ${label}: ${url}"
        return 1
    fi
}

FAIL=0
check_url "Text2Image Router" "${T2I_HEALTH}" || FAIL=1
check_url "Image2Image Router" "${I2I_HEALTH}" || FAIL=1
check_url "Reflection Judge / Agent vLLM" "${REFLECT_BASE%/}/models" || FAIL=1
if [[ -n "${PLAN_BASE}" ]]; then
    check_url "Plan Judge vLLM" "${PLAN_BASE%/}/models" || FAIL=1
fi

if [[ "${FAIL}" -ne 0 ]]; then
    echo "One or more services are unreachable. See tools/README.md to start them." >&2
    exit 1
fi
echo "All checked services are healthy."
