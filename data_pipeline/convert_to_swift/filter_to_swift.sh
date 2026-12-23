#!/usr/bin/env bash
# Filter trajectory JSONs and convert to ms-swift JSONL format for VCR-SFT training.
# Usage:
#   bash filter_to_swift.sh <input_traj_dir> <output_jsonl> [system_prompt_md] [tools_json]
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash filter_to_swift.sh <input_traj_dir> <output_jsonl> [system_prompt_md] [tools_json]" >&2
    exit 1
fi

INPUT_DIR="$1"
OUTPUT_JSONL="$2"
SYSTEM_CONTENT_FILE="${3:-}"
TOOLS_FILE="${4:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$(dirname "${OUTPUT_JSONL}")"
OUTPUT_JSON_DIR="${OUTPUT_DIR}/$(basename "${OUTPUT_JSONL}" .jsonl)_filtered_json"

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_JSON_DIR}"

echo "[1/3] Checking <answer> tags..."
python3 "${SCRIPT_DIR}/check_answer_tags.py" "${INPUT_DIR}" "${OUTPUT_JSON_DIR}"

echo "[2/3] Filtering out error trajectories..."
python3 "${SCRIPT_DIR}/delete_error_files.py" "${OUTPUT_JSON_DIR}"

echo "[3/3] Converting trajectories to ms-swift JSONL..."
if [[ -n "${SYSTEM_CONTENT_FILE}" && -n "${TOOLS_FILE}" ]]; then
    python3 "${SCRIPT_DIR}/convert_json_to_jsonl.py" "${OUTPUT_JSON_DIR}" "${OUTPUT_JSONL}" "${SYSTEM_CONTENT_FILE}" "${TOOLS_FILE}"
elif [[ -n "${SYSTEM_CONTENT_FILE}" ]]; then
    python3 "${SCRIPT_DIR}/convert_json_to_jsonl.py" "${OUTPUT_JSON_DIR}" "${OUTPUT_JSONL}" "${SYSTEM_CONTENT_FILE}"
else
    python3 "${SCRIPT_DIR}/convert_json_to_jsonl.py" "${OUTPUT_JSON_DIR}" "${OUTPUT_JSONL}"
fi

echo "Done! Output JSONL: ${OUTPUT_JSONL}"
