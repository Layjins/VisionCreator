#!/usr/bin/env bash
# Parameterized launcher for VisionCreator-S1 paper ablations (Tables 1 & 4)
# Presets via ABLATION_MODE:
#   skillrl_vg          : Whole-trajectory naive skills + failure-only update (Table 1 row 5)
#   agent_failure_only  : Per-UTPCR-sub-block agent-skills + failure-only update (Table 1 row 6)
#   dual_failure_only   : Dual-Skills (agent + tool) + failure-only update (Table 1 row 7)
#   skill_grpo_no_d     : Dual-Skills + Skill-GRPO Phase A+B+C, w/o Phase D (Table 1 row 8)
#   skill_grpo_full     : Dual-Skills + Full Skill-GRPO Phase A+B+C+D (Table 1 row 9, default)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_S1_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ABLATION_MODE="${ABLATION_MODE:-skill_grpo_full}"

case "${ABLATION_MODE}" in
    skillrl_vg)
        export SKILLS_JSON_PATH="${RL_S1_DIR}/verl/skills/data/vision_agent_skills_naive.json"
        export ENABLE_DYNAMIC_UPDATE="True"
        export ENABLE_SA_GRPO="False"
        export SA_GRPO_PHASE_D="False"
        ;;
    agent_failure_only)
        export SKILLS_JSON_PATH="${RL_S1_DIR}/verl/skills/data/vision_agent_skills.json"
        export ENABLE_DYNAMIC_UPDATE="True"
        export ENABLE_SA_GRPO="False"
        export SA_GRPO_PHASE_D="False"
        ;;
    dual_failure_only)
        export SKILLS_JSON_PATH="${RL_S1_DIR}/verl/skills/data/vision_agent_skills_tool1128.json"
        export ENABLE_DYNAMIC_UPDATE="True"
        export ENABLE_SA_GRPO="False"
        export SA_GRPO_PHASE_D="False"
        ;;
    skill_grpo_no_d)
        export SKILLS_JSON_PATH="${RL_S1_DIR}/verl/skills/data/vision_agent_skills_tool1128.json"
        export ENABLE_DYNAMIC_UPDATE="True"
        export ENABLE_SA_GRPO="True"
        export SA_GRPO_PHASE_D="False"
        ;;
    skill_grpo_full)
        export SKILLS_JSON_PATH="${RL_S1_DIR}/verl/skills/data/vision_agent_skills_tool1128.json"
        export ENABLE_DYNAMIC_UPDATE="True"
        export ENABLE_SA_GRPO="True"
        export SA_GRPO_PHASE_D="True"
        ;;
    *)
        echo "Unknown ABLATION_MODE='${ABLATION_MODE}'. Valid values: skillrl_vg | agent_failure_only | dual_failure_only | skill_grpo_no_d | skill_grpo_full" >&2
        exit 1
        ;;
esac

echo "[VisionCreator-S1] Launching ablation preset: ${ABLATION_MODE}"
echo "  SKILLS_JSON_PATH=${SKILLS_JSON_PATH}"
echo "  ENABLE_SA_GRPO=${ENABLE_SA_GRPO}, SA_GRPO_PHASE_D=${SA_GRPO_PHASE_D}"
exec bash "${SCRIPT_DIR}/train_s1_skill_grpo_full.sh"
