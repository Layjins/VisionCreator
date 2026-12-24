"""
LLM-based skill updater that generates new skills from failed trajectories.

Migrated from SkillRL/agent_system/memory/skill_updater.py with the following
key change:
  - Replaced Azure OpenAI o3 with the project's VLM_MODEL (OpenAI-compatible
    API served via vLLM/SGLang), using the same VLM configuration as
    vision_agent_reward_reflect.py.

Uses the same VLM_API_BASE / VLM_API_KEY / VLM_MODEL settings as the reward
scoring system, ensuring a single model serves both reward evaluation and
skill generation — no external Azure dependency needed.
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Callable

from openai import OpenAI

# Regex pattern to detect base64-encoded image data in trajectory content
_BASE64_IMAGE_PATTERN = re.compile(
    r'data:image/[a-zA-Z]+;base64,[A-Za-z0-9+/=]{100,}',
)
_LONG_BASE64_PATTERN = re.compile(
    r'[A-Za-z0-9+/=]{200,}',
)


class SkillUpdater:
    """Analyse failed trajectories and generate new skills to fill gaps.

    Args:
        vlm_api_base:              Base URL for the OpenAI-compatible VLM API.
        vlm_api_key:               API key (``"EMPTY"`` for local vLLM/SGLang).
        vlm_model:                 Model name served at *vlm_api_base*.
        max_new_skills_per_update: Cap on the number of new skills generated
                                   per update cycle.
        max_tokens:                Maximum tokens for the LLM completion.
        timeout:                   Request timeout in seconds.
    """

    def __init__(
        self,
        vlm_api_base: str,
        vlm_api_key: str = "EMPTY",
        vlm_model: str = "Qwen3-VL-235B-A22B-Instruct",
        max_new_skills_per_update: int = 3,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        enable_trajectory_summarization: bool = True,
        summary_max_tokens: int = 512,
        summary_max_workers: int = 1,
        max_trajectory_chars_for_summary: int = 30000,
    ):
        self.client = OpenAI(
            api_key=vlm_api_key,
            base_url=vlm_api_base,
            timeout=timeout,
        )
        self.model = vlm_model
        self.max_tokens = max_tokens
        self.max_new_skills_per_update = max_new_skills_per_update
        self.update_history: List[Dict] = []
        # Trajectory summarization settings (Plan B)
        self.enable_trajectory_summarization = enable_trajectory_summarization
        self.summary_max_tokens = summary_max_tokens
        self.summary_max_workers = summary_max_workers
        self.max_trajectory_chars_for_summary = max_trajectory_chars_for_summary

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def analyze_failures(
        self,
        failed_trajectories: List[Dict],
        current_skills: Dict,
        skill_format: str = "tags",
    ) -> Dict[str, Any]:
        """Analyse failed trajectories and generate new skills for ALL layers.

        Args:
            failed_trajectories: List of dicts with keys:
                ``task``       – task description string
                ``trajectory`` – list of ``{action, observation}`` step dicts
                ``task_type``  – detected task category string
            current_skills: The current skill bank dict (with keys
                ``general_skills``, ``task_specific_skills``, etc.)
            skill_format: The format of skills in the JSON file.
                ``"tags"`` or ``"tool_skills"`` — generate ``tags`` dict
                ``"naive"`` — generate ``skills`` single string field

        Returns:
            Dict with keys corresponding to the four skill layers:
              - ``general_skills``: list of new general skill dicts
              - ``task_specific_skills``: dict mapping task_type → list of skill dicts
              - ``common_mistakes``: list of new mistake dicts
              - ``tool_skills``: dict mapping tool_name → list of skill dicts
            Each list contains new skill dicts ready to be passed to
            ``SkillsOnlyMemory.add_skills()``.
        """
        empty_result: Dict[str, Any] = {
            'general_skills': [],
            'task_specific_skills': {},
            'common_mistakes': [],
            'tool_skills': {},
        }
        if not failed_trajectories:
            return empty_result

        # Compute the next available dyn_ index BEFORE calling the LLM so we
        # can tell it which IDs to use, avoiding duplicate-ID collisions.
        next_dyn_idx = self._next_dyn_index(current_skills)

        prompt = self._build_analysis_prompt(
            failed_trajectories, current_skills, next_dyn_idx, skill_format
        )

        try:
            start_time = time.time()
            print(f"[SkillUpdater] Calling {self.model} for failure analysis...")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.3,
            )
            elapsed = time.time() - start_time

            raw_content = response.choices[0].message.content
            print(f"[SkillUpdater] Response received in {elapsed:.1f}s "
                  f"({len(raw_content)} chars)")

            parsed = self._parse_multi_layer_response(raw_content, skill_format)

            # Reassign dyn_ IDs on our side to guarantee no collisions,
            # regardless of what the LLM returned.
            all_skills_flat = (
                parsed['general_skills']
                + [s for sl in parsed['task_specific_skills'].values() for s in sl]
                + parsed['common_mistakes']
                + [s for sl in parsed['tool_skills'].values() for s in sl]
            )
            reassigned_flat = self._reassign_dyn_ids(all_skills_flat, next_dyn_idx)

            # Redistribute reassigned skills back to layers
            idx = 0
            n_general = len(parsed['general_skills'])
            parsed['general_skills'] = reassigned_flat[idx:idx + n_general]
            idx += n_general

            for task_type in list(parsed['task_specific_skills'].keys()):
                n = len(parsed['task_specific_skills'][task_type])
                parsed['task_specific_skills'][task_type] = reassigned_flat[idx:idx + n]
                idx += n

            n_mistakes = len(parsed['common_mistakes'])
            parsed['common_mistakes'] = reassigned_flat[idx:idx + n_mistakes]
            idx += n_mistakes

            for tool_name in list(parsed['tool_skills'].keys()):
                n = len(parsed['tool_skills'][tool_name])
                parsed['tool_skills'][tool_name] = reassigned_flat[idx:idx + n]
                idx += n

            # Apply per-layer caps
            parsed['general_skills'] = parsed['general_skills'][:self.max_new_skills_per_update]
            for task_type in parsed['task_specific_skills']:
                parsed['task_specific_skills'][task_type] = (
                    parsed['task_specific_skills'][task_type][:self.max_new_skills_per_update]
                )
            parsed['common_mistakes'] = parsed['common_mistakes'][:self.max_new_skills_per_update]
            for tool_name in parsed['tool_skills']:
                parsed['tool_skills'][tool_name] = (
                    parsed['tool_skills'][tool_name][:self.max_new_skills_per_update]
                )

            total_generated = (
                len(parsed['general_skills'])
                + sum(len(v) for v in parsed['task_specific_skills'].values())
                + len(parsed['common_mistakes'])
                + sum(len(v) for v in parsed['tool_skills'].values())
            )

            self.update_history.append({
                'num_failures_analyzed': len(failed_trajectories),
                'num_skills_generated': total_generated,
                'layers': {
                    'general': len(parsed['general_skills']),
                    'task_specific': {k: len(v) for k, v in parsed['task_specific_skills'].items()},
                    'common_mistakes': len(parsed['common_mistakes']),
                    'tool_skills': {k: len(v) for k, v in parsed['tool_skills'].items()},
                },
            })

            return parsed

        except Exception as e:
            print(f"[SkillUpdater] Error calling {self.model}: {e}")
            return empty_result

    def get_update_summary(self) -> Dict:
        """Return a summary of all updates performed so far."""
        if not self.update_history:
            return {'total_updates': 0, 'total_skills_generated': 0}
        return {
            'total_updates': len(self.update_history),
            'total_skills_generated': sum(
                h['num_skills_generated'] for h in self.update_history
            ),
            'per_layer': [h.get('layers', {}) for h in self.update_history],
        }

    def analyze_failures_from_summaries(
        self,
        trajectory_summaries: List[Dict],
        current_skills: Dict,
        skill_format: str = "tags",
    ) -> Dict[str, Any]:
        """Analyse pre-summarized failed trajectories and generate new skills.

        This is the Phase D (v1.8) Summarize-then-Analyze method.
        Unlike ``analyze_failures()`` which receives raw trajectories and
        truncates them, this method receives VLM-generated summaries that
        already capture the 8 key dimensions of each trajectory.

        Args:
            trajectory_summaries: List of dicts with keys:
                ``task``         – task description string
                ``task_type``    – detected task category string
                ``reward_score`` – reward score (float)
                ``summary``      – VLM-generated structured summary
            current_skills: The current skill bank dict.
            skill_format: ``"tags"`` or ``"naive"``.

        Returns:
            Dict with keys: ``general_skills``, ``task_specific_skills``,
            ``common_mistakes``, ``tool_skills`` — same format as
            ``analyze_failures()``.
        """
        empty_result: Dict[str, Any] = {
            'general_skills': [],
            'task_specific_skills': {},
            'common_mistakes': [],
            'tool_skills': {},
        }
        if not trajectory_summaries:
            return empty_result

        next_dyn_idx = self._next_dyn_index(current_skills)

        prompt = self._build_summary_analysis_prompt(
            trajectory_summaries, current_skills,
            next_dyn_idx, skill_format,
        )

        try:
            start_time = time.time()
            print(
                f"[SkillUpdater/Hybrid] Calling {self.model} for "
                f"summary-based failure analysis "
                f"({len(trajectory_summaries)} summaries)..."
            )

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.3,
            )
            elapsed = time.time() - start_time

            raw_content = response.choices[0].message.content
            print(
                f"[SkillUpdater/Hybrid] Response received in "
                f"{elapsed:.1f}s ({len(raw_content)} chars)"
            )

            parsed = self._parse_multi_layer_response(
                raw_content, skill_format
            )

            # Reassign dyn_ IDs to guarantee no collisions
            all_skills_flat = (
                parsed['general_skills']
                + [
                    s for sl in parsed[
                        'task_specific_skills'
                    ].values() for s in sl
                ]
                + parsed['common_mistakes']
                + [
                    s for sl in parsed[
                        'tool_skills'
                    ].values() for s in sl
                ]
            )
            reassigned_flat = self._reassign_dyn_ids(
                all_skills_flat, next_dyn_idx
            )

            # Redistribute reassigned skills back to layers
            idx = 0
            n_general = len(parsed['general_skills'])
            parsed['general_skills'] = \
                reassigned_flat[idx:idx + n_general]
            idx += n_general

            for task_type in list(
                parsed['task_specific_skills'].keys()
            ):
                n = len(
                    parsed['task_specific_skills'][task_type]
                )
                parsed['task_specific_skills'][task_type] = \
                    reassigned_flat[idx:idx + n]
                idx += n

            n_mistakes = len(parsed['common_mistakes'])
            parsed['common_mistakes'] = \
                reassigned_flat[idx:idx + n_mistakes]
            idx += n_mistakes

            for tool_name in list(
                parsed['tool_skills'].keys()
            ):
                n = len(parsed['tool_skills'][tool_name])
                parsed['tool_skills'][tool_name] = \
                    reassigned_flat[idx:idx + n]
                idx += n

            # Apply per-layer caps
            parsed['general_skills'] = \
                parsed['general_skills'][
                    :self.max_new_skills_per_update
                ]
            for task_type in parsed['task_specific_skills']:
                parsed['task_specific_skills'][task_type] = (
                    parsed['task_specific_skills'][task_type][
                        :self.max_new_skills_per_update
                    ]
                )
            parsed['common_mistakes'] = \
                parsed['common_mistakes'][
                    :self.max_new_skills_per_update
                ]
            for tool_name in parsed['tool_skills']:
                parsed['tool_skills'][tool_name] = (
                    parsed['tool_skills'][tool_name][
                        :self.max_new_skills_per_update
                    ]
                )

            total_generated = (
                len(parsed['general_skills'])
                + sum(
                    len(v) for v in parsed[
                        'task_specific_skills'
                    ].values()
                )
                + len(parsed['common_mistakes'])
                + sum(
                    len(v) for v in parsed[
                        'tool_skills'
                    ].values()
                )
            )

            self.update_history.append({
                'source': 'hybrid_failure_only_summaries',
                'num_summaries_analyzed':
                    len(trajectory_summaries),
                'num_skills_generated': total_generated,
                'layers': {
                    'general': len(parsed['general_skills']),
                    'task_specific': {
                        k: len(v) for k, v in parsed[
                            'task_specific_skills'
                        ].items()
                    },
                    'common_mistakes':
                        len(parsed['common_mistakes']),
                    'tool_skills': {
                        k: len(v) for k, v in parsed[
                            'tool_skills'
                        ].items()
                    },
                },
            })

            return parsed

        except Exception as e:
            print(
                f"[SkillUpdater/Hybrid] Error calling "
                f"{self.model}: {e}"
            )
            return empty_result

    def _build_summary_analysis_prompt(
        self,
        trajectory_summaries: List[Dict],
        current_skills: Dict,
        next_dyn_idx: int,
        skill_format: str = "tags",
    ) -> str:
        """Build prompt for analyzing pre-summarized failed trajectories.

        Unlike ``_build_analysis_prompt()`` which formats raw trajectory
        steps, this method uses VLM-generated summaries that already
        capture the 8 key dimensions of each trajectory.
        """
        # Format summary examples (use all, up to 10)
        summary_examples = []
        for i, ts in enumerate(trajectory_summaries):
            summary_examples.append(
                f"\n[Trajectory {i + 1}] "
                f"(reward={ts['reward_score']:.3f}, "
                f"task_type={ts['task_type']})\n"
                f"Task: {ts['task']}\n"
                f"Summary:\n{ts['summary']}\n"
            )

        # Collect existing skill titles (for deduplication hint)
        existing_titles = [
            s['title']
            for s in current_skills.get('general_skills', [])
        ]
        for task_type, skills in current_skills.get(
            'task_specific_skills', {}
        ).items():
            for s in skills:
                existing_titles.append(
                    f"[{task_type}] {s.get('title', '')}"
                )
        for m in current_skills.get('common_mistakes', []):
            existing_titles.append(
                f"[mistake] {m.get('description', '')}"
            )
        for tool_entry in current_skills.get(
            'tool_skills', []
        ):
            tn = tool_entry.get('tool_name', '')
            for s in tool_entry.get('skills', []):
                existing_titles.append(
                    f"[tool:{tn}] {s.get('title', '')}"
                )

        existing_task_types = list(
            current_skills.get(
                'task_specific_skills', {}
            ).keys()
        )
        existing_tool_names = [
            t.get('tool_name', '')
            for t in current_skills.get('tool_skills', [])
        ]
        failure_task_types = list(set(
            ts.get('task_type', 'unknown')
            for ts in trajectory_summaries
        ))

        max_total = self.max_new_skills_per_update * 4
        example_ids = ", ".join(
            f'"dyn_{next_dyn_idx + j:03d}"'
            for j in range(min(max_total, 12))
        )

        return f"""Analyze these SUMMARIZED failed agent trajectories and suggest NEW skills to add to the skill bank.
Each trajectory has already been summarized by an AI assistant, capturing key dimensions including task type, planning behavior, reasoning quality, tool usage, self-evaluation, errors, and failure reasons.

You should generate skills for ALL applicable layers of the skill bank.

{self._format_skill_format_instructions(skill_format)}

FAILED TRAJECTORY SUMMARIES:
{''.join(summary_examples)}

EXISTING SKILL TITLES (avoid duplicating these):
{existing_titles}

EXISTING TASK TYPES: {existing_task_types}
EXISTING TOOL NAMES: {existing_tool_names}
FAILURE TASK TYPES: {failure_task_types}

## Output Requirements

Return a JSON object (NOT an array) with the following four keys:

1. **"general_skills"**: Array of 0-{self.max_new_skills_per_update} new general skills that apply broadly across task types.
2. **"task_specific_skills"**: Object mapping task_type to array of 0-{self.max_new_skills_per_update} skills specific to that task type. Only use existing task types: {existing_task_types}. Focus on the failure task types: {failure_task_types}.
3. **"common_mistakes"**: Array of 0-{self.max_new_skills_per_update} new common mistakes to avoid, each with "description", "how_to_avoid", and optionally "tags_affected" (list of tag names).
4. **"tool_skills"**: Object mapping tool_name to array of 0-{self.max_new_skills_per_update} new tool-specific skills. Only use existing tool names: {existing_tool_names}.

{self._format_multi_layer_schema_instructions(skill_format, next_dyn_idx)}

Use sequential skill_ids starting from: {example_ids}
For common_mistakes, use "mistake_id" instead of "skill_id".

Focus on the COMMON PATTERNS across multiple failed trajectories. Prioritize skills that would prevent the most frequent failure modes.

Return ONLY a JSON object, no other text.
{self._format_multi_layer_example(skill_format, next_dyn_idx, existing_task_types, existing_tool_names)}
"""

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _next_dyn_index(current_skills: Dict) -> int:
        """Scan the skill bank for existing ``dyn_NNN`` IDs and return the
        next unused integer index (1-based).

        Scans all layers: general_skills, task_specific_skills,
        common_mistakes, and tool_skills (per-tool skills).
        """
        max_idx = 0
        pattern = re.compile(r'^dyn_(\d+)$')

        for skill in current_skills.get('general_skills', []):
            m = pattern.match(skill.get('skill_id', ''))
            if m:
                max_idx = max(max_idx, int(m.group(1)))

        for skills in current_skills.get('task_specific_skills', {}).values():
            for skill in skills:
                m = pattern.match(skill.get('skill_id', ''))
                if m:
                    max_idx = max(max_idx, int(m.group(1)))

        for mistake in current_skills.get('common_mistakes', []):
            m = pattern.match(mistake.get('mistake_id', '') or mistake.get('skill_id', ''))
            if m:
                max_idx = max(max_idx, int(m.group(1)))

        for tool_entry in current_skills.get('tool_skills', []):
            for skill in tool_entry.get('skills', []):
                m = pattern.match(skill.get('skill_id', ''))
                if m:
                    max_idx = max(max_idx, int(m.group(1)))

        return max_idx + 1

    @staticmethod
    def _reassign_dyn_ids(skills: List[Dict], start_idx: int) -> List[Dict]:
        """Replace whatever skill_id/mistake_id values the LLM returned with
        guaranteed-unique ``dyn_NNN`` IDs starting from *start_idx*.

        Handles both regular skills (``skill_id``) and common mistakes
        (``mistake_id``).  If an item has ``mistake_id``, only ``mistake_id``
        is updated; otherwise ``skill_id`` is updated.
        """
        reassigned = []
        for i, skill in enumerate(skills):
            updated = dict(skill)
            new_id = f"dyn_{start_idx + i:03d}"
            if 'mistake_id' in updated:
                updated['mistake_id'] = new_id
            else:
                updated['skill_id'] = new_id
            reassigned.append(updated)
        return reassigned

    def _build_analysis_prompt(
        self,
        failed_trajectories: List[Dict],
        current_skills: Dict,
        next_dyn_idx: int,
        skill_format: str = "tags",
    ) -> str:
        # Format failure examples (up to 5)
        failure_examples = []
        for i, traj in enumerate(failed_trajectories[:5]):
            reward_info = ""
            if 'reward_score' in traj:
                reward_info = f"Reward Score: {traj['reward_score']:.3f}\n"
            failure_examples.append(
                f"\nExample {i + 1}:\n"
                f"Task: {traj['task']}\n"
                f"Task Type: {traj['task_type']}\n"
                f"{reward_info}"
                f"Trajectory (last 5 steps):\n"
                f"{self._format_trajectory(traj['trajectory'][-5:])}\n"
            )

        # Collect all existing skill titles (for deduplication hint)
        existing_titles = [
            s['title'] for s in current_skills.get('general_skills', [])
        ]
        for task_type, skills in current_skills.get(
            'task_specific_skills', {}
        ).items():
            for s in skills:
                existing_titles.append(
                    f"[{task_type}] {s.get('title', '')}"
                )
        for m in current_skills.get('common_mistakes', []):
            existing_titles.append(f"[mistake] {m.get('description', '')}")
        for tool_entry in current_skills.get('tool_skills', []):
            tn = tool_entry.get('tool_name', '')
            for s in tool_entry.get('skills', []):
                existing_titles.append(f"[tool:{tn}] {s.get('title', '')}")

        # Collect existing task types and tool names
        existing_task_types = list(current_skills.get('task_specific_skills', {}).keys())
        existing_tool_names = [
            t.get('tool_name', '') for t in current_skills.get('tool_skills', [])
        ]

        # Collect unique task types from failures
        failure_task_types = list(set(
            t.get('task_type', 'unknown') for t in failed_trajectories
        ))

        # Show the LLM what IDs to use (generous range for multi-layer)
        max_total = self.max_new_skills_per_update * 4  # 4 layers
        example_ids = ", ".join(
            f'"dyn_{next_dyn_idx + j:03d}"'
            for j in range(min(max_total, 12))
        )

        return f"""Analyze these failed agent trajectories and suggest NEW skills to add to the skill bank.
You should generate skills for ALL applicable layers of the skill bank.

{self._format_skill_format_instructions(skill_format)}

FAILED TRAJECTORIES:
{''.join(failure_examples)}

EXISTING SKILL TITLES (avoid duplicating these):
{existing_titles}

EXISTING TASK TYPES: {existing_task_types}
EXISTING TOOL NAMES: {existing_tool_names}
FAILURE TASK TYPES: {failure_task_types}

## Output Requirements

Return a JSON object (NOT an array) with the following four keys:

1. **"general_skills"**: Array of 0-{self.max_new_skills_per_update} new general skills that apply broadly across task types.
2. **"task_specific_skills"**: Object mapping task_type to array of 0-{self.max_new_skills_per_update} skills specific to that task type. Only use existing task types: {existing_task_types}. Focus on the failure task types: {failure_task_types}.
3. **"common_mistakes"**: Array of 0-{self.max_new_skills_per_update} new common mistakes to avoid, each with "description", "how_to_avoid", and optionally "tags_affected" (list of tag names).
4. **"tool_skills"**: Object mapping tool_name to array of 0-{self.max_new_skills_per_update} new tool-specific skills. Only use existing tool names: {existing_tool_names}.

{self._format_multi_layer_schema_instructions(skill_format, next_dyn_idx)}

Use sequential skill_ids starting from: {example_ids}
For common_mistakes, use "mistake_id" instead of "skill_id".

Return ONLY a JSON object, no other text.
{self._format_multi_layer_example(skill_format, next_dyn_idx, existing_task_types, existing_tool_names)}
"""

    @staticmethod
    def _format_skill_format_instructions(skill_format: str) -> str:
        if skill_format == "naive":
            return ('Each skill should have a single "skills" string field that describes '
                    'the complete guidance for this skill in one paragraph.')
        else:
            return ('The agent system uses 5 tags in its workflow: <plan>, <think>, <tool_call>, <reflection>, <answer>.\n'
                    'Each skill MUST specify guidance for the relevant tags using a "tags" dict.')

    @staticmethod
    def _format_multi_layer_schema_instructions(skill_format: str, next_dyn_idx: int) -> str:
        skill_fields = (
            '- skills: a single string paragraph describing the complete guidance'
            if skill_format == 'naive'
            else ('- tags: a dict mapping tag names to guidance strings. Only include relevant tags.\n'
                  '  Valid tag names: "plan", "think", "tool_call", "reflection", "answer"')
        )
        return (
            'For general_skills and task_specific_skills, each skill must have:\n'
            '- skill_id: string (dyn_NNN format)\n'
            '- title: 3-5 words summarizing the skill\n'
            '- when_to_apply: when this skill is relevant\n'
            f'{skill_fields}\n\n'
            'For common_mistakes, each entry must have:\n'
            '- mistake_id: string (dyn_NNN format)\n'
            '- description: what the mistake is\n'
            '- how_to_avoid: actionable guidance to avoid this mistake\n'
            '- tags_affected: list of tag names affected (e.g. ["think", "tool_call"])\n\n'
            'For tool_skills, each skill must have:\n'
            '- skill_id: string (dyn_NNN format)\n'
            '- title: 3-5 words summarizing the tool usage skill\n'
            f'{skill_fields}'
        )

    @staticmethod
    def _format_multi_layer_example(
        skill_format: str,
        next_dyn_idx: int,
        task_types: List[str],
        tool_names: List[str],
    ) -> str:
        idx = next_dyn_idx
        task_type_example = task_types[0] if task_types else 'text2image'
        tool_name_example = tool_names[0] if tool_names else 'text2image_tool'

        if skill_format == 'naive':
            skill_body = f'"skills": "Complete guidance paragraph."'
            tool_skill_body = f'"skills": "Tool-specific usage guidance."'
        else:
            skill_body = ('"tags": {"think": "Guidance for think tag.", '
                         '"tool_call": "Guidance for tool_call tag."}')
            tool_skill_body = ('"tags": {"think": "Tool-specific think guidance.", '
                              '"tool_call": "Tool-specific usage guidance."}')

        return (
            f'Example output format:\n'
            f'{{\n'
            f'  "general_skills": [\n'
            f'    {{"skill_id": "dyn_{idx:03d}", "title": "Example Skill", '
            f'"when_to_apply": "When ...", {skill_body}}}\n'
            f'  ],\n'
            f'  "task_specific_skills": {{\n'
            f'    "{task_type_example}": [\n'
            f'      {{"skill_id": "dyn_{idx+1:03d}", "title": "Task Skill", '
            f'"when_to_apply": "When ...", {skill_body}}}\n'
            f'    ]\n'
            f'  }},\n'
            f'  "common_mistakes": [\n'
            f'    {{"mistake_id": "dyn_{idx+2:03d}", '
            f'"description": "What went wrong", '
            f'"how_to_avoid": "How to fix it", '
            f'"tags_affected": ["think", "tool_call"]}}\n'
            f'  ],\n'
            f'  "tool_skills": {{\n'
            f'    "{tool_name_example}": [\n'
            f'      {{"skill_id": "dyn_{idx+3:03d}", "title": "Tool Skill", '
            f'{tool_skill_body}}}\n'
            f'    ]\n'
            f'  }}\n'
            f'}}'
        )

    @staticmethod
    def _format_trajectory(steps: List[Dict]) -> str:
        lines = []
        for step in steps:
            action = step.get('action', 'unknown')
            obs = str(step.get('observation', ''))
            # Clean base64 image data before truncation
            obs = SkillUpdater._clean_base64_from_text(obs)
            obs = obs[:200]
            lines.append(f"  Action: {action}\n  Observation: {obs}")
        return '\n'.join(lines)

    @staticmethod
    def _validate_skill(s: Dict) -> bool:
        """Check if a skill dict has the minimum required fields.

        Relaxed validation: only requires skill_id and title.
        Content fields (tags/skills/principle) are optional — VLM may
        use different field names or structures.
        """
        if not isinstance(s, dict):
            return False
        if 'skill_id' not in s or 'title' not in s:
            print(f"[SkillUpdater] Validation failed: skill missing "
                  f"skill_id or title: {s}")
            return False
        # Accept skill as long as it has skill_id + title + any content
        has_content = (
            s.get('tags') or s.get('skills') or s.get('principle')
            or s.get('when_to_apply') or s.get('description')
        )
        if not has_content:
            print(f"[SkillUpdater] Validation warning: skill '{s.get('title')}' "
                  f"has no content fields, but accepting anyway")
        return True

    @staticmethod
    def _validate_mistake(m: Dict) -> bool:
        """Check if a common_mistake dict has the minimum required fields."""
        if not isinstance(m, dict):
            return False
        if 'mistake_id' not in m:
            print(f"[SkillUpdater] Validation failed: mistake missing "
                  f"mistake_id: {m}")
            return False
        if not m.get('description') and not m.get('how_to_avoid'):
            print(f"[SkillUpdater] Validation failed: mistake missing "
                  f"description: {m}")
            return False
        return True

    @classmethod
    def _parse_multi_layer_response(cls, response: str, skill_format: str = "tags") -> Dict[str, Any]:
        """Parse the LLM response as a multi-layer JSON object.

        Expected format::

            {
              "general_skills": [...],
              "task_specific_skills": { "task_type": [...] },
              "common_mistakes": [...],
              "tool_skills": { "tool_name": [...] }
            }

        Falls back to :meth:`_parse_skills_response` (flat array) if the
        response is a JSON array instead of an object.
        """
        result: Dict[str, Any] = {
            'general_skills': [],
            'task_specific_skills': {},
            'common_mistakes': [],
            'tool_skills': {},
        }
        try:
            # Strip <think>...</think> tags if present (Qwen3 thinking mode)
            import re as _re
            cleaned_response = _re.sub(
                r'<think>.*?</think>', '', response, flags=_re.DOTALL
            ).strip()
            if cleaned_response != response:
                print(f"[SkillUpdater] Stripped <think> tags from response "
                      f"({len(response)} -> {len(cleaned_response)} chars)")
                response = cleaned_response

            # Try parsing as JSON object first.
            # If '[' appears before '{', it's a flat array — skip to fallback.
            json_start_obj = response.find('{')
            json_start_arr = response.find('[')
            is_likely_array = (
                json_start_arr != -1
                and (json_start_obj == -1 or json_start_arr < json_start_obj)
            )

            json_start = json_start_obj
            json_end = response.rfind('}') + 1
            if not is_likely_array and json_start != -1 and json_end > json_start:
                json_text = response[json_start:json_end]
                try:
                    data = json.loads(json_text)
                except json.JSONDecodeError:
                    # Try json_repair as fallback
                    try:
                        from json_repair import repair_json
                        repaired = repair_json(json_text, return_objects=True)
                        if isinstance(repaired, dict):
                            data = repaired
                            print("[SkillUpdater] Used json_repair to fix malformed JSON")
                        else:
                            raise ValueError("repair_json did not return dict")
                    except Exception as repair_err:
                        print(f"[SkillUpdater] json_repair also failed: {repair_err}")
                        raise json.JSONDecodeError("repair failed", json_text, 0)
                if isinstance(data, dict):
                    # Parse general_skills
                    for s in data.get('general_skills', []):
                        if cls._validate_skill(s):
                            result['general_skills'].append(s)

                    # Parse task_specific_skills
                    ts = data.get('task_specific_skills', {})
                    if isinstance(ts, dict):
                        for task_type, skills_list in ts.items():
                            if not isinstance(skills_list, list):
                                continue
                            valid = [s for s in skills_list if cls._validate_skill(s)]
                            if valid:
                                result['task_specific_skills'][task_type] = valid

                    # Parse common_mistakes
                    for m in data.get('common_mistakes', []):
                        if cls._validate_mistake(m):
                            result['common_mistakes'].append(m)

                    # Parse tool_skills
                    tool_skills = data.get('tool_skills', {})
                    if isinstance(tool_skills, dict):
                        for tool_name, skills_list in tool_skills.items():
                            if not isinstance(skills_list, list):
                                continue
                            valid = [s for s in skills_list if cls._validate_skill(s)]
                            if valid:
                                result['tool_skills'][tool_name] = valid

                    total = (
                        len(result['general_skills'])
                        + sum(len(v) for v in result['task_specific_skills'].values())
                        + len(result['common_mistakes'])
                        + sum(len(v) for v in result['tool_skills'].values())
                    )
                    print(f"[SkillUpdater] Parsed multi-layer response: "
                          f"{len(result['general_skills'])} general, "
                          f"{sum(len(v) for v in result['task_specific_skills'].values())} task-specific, "
                          f"{len(result['common_mistakes'])} mistakes, "
                          f"{sum(len(v) for v in result['tool_skills'].values())} tool-skills "
                          f"(total={total})")
                    return result
        except json.JSONDecodeError as e:
            print(f"[SkillUpdater] JSON parse error: {e}")

        # Fallback: try parsing as a flat JSON array (legacy format)
        flat_skills = cls._parse_skills_response(response)
        if flat_skills:
            result['general_skills'] = flat_skills
            print(f"[SkillUpdater] Fallback: parsed flat array with "
                  f"{len(flat_skills)} skills → all added to general_skills")
        else:
            print(f"[SkillUpdater] WARNING: failed to parse response as "
                  f"multi-layer object or flat array. "
                  f"Response preview: {response[:300]}")
        return result

    @staticmethod
    def _parse_skills_response(response: str) -> List[Dict]:
        """Extract a JSON array of skills from the LLM response.

        Accepts three skill formats:
          - **tags format** (``tags`` dict with per-tag guidance)
          - **naive format** (``skills`` single string field)
          - **legacy format** (``principle`` string)

        A valid skill must have ``skill_id``, ``title``, and at least one of
        ``tags``, ``skills``, or ``principle``.
        """
        try:
            json_start = response.find('[')
            json_end = response.rfind(']') + 1
            if json_start != -1 and json_end > json_start:
                skills = json.loads(response[json_start:json_end])
                valid = []
                for s in skills:
                    if not isinstance(s, dict):
                        continue
                    if 'skill_id' not in s or 'title' not in s:
                        continue
                    # Must have tags (tags format), skills (naive), or principle (legacy)
                    if not s.get('tags') and not s.get('skills') and not s.get('principle'):
                        continue
                    valid.append(s)
                return valid
        except json.JSONDecodeError as e:
            print(f"[SkillUpdater] JSON parse error: {e}")
        return []

    # ================================================================== #
    # SA-GRPO (Skill-Aligned Bilevel GRPO) methods                        #
    # ================================================================== #

    def functional_gradient_skill_update(
        self,
        trajectories: List[Dict],
        advantages: List[float],
        rewards: List[float],
        current_skills: Dict,
        skill_format: str = "tags",
        eval_fn: Optional[Callable] = None,
        eval_tolerance: float = 0.02,
        top_k_trajectories: int = 5,
        semantic_dedup_threshold: float = 0.85,
        shrink_on_fail: bool = True,
    ) -> Dict[str, Any]:
        """SA-GRPO S-step: functional gradient estimation + Trust Region filtering.

        Core differences from analyze_failures():
        - Uses ALL trajectories (not just failures) + advantage signals
        - Advantage-weighted positive/negative contrast (functional gradient direction)
        - Trust Region filtering (structural constraint + semantic dedup)
        - Eval gate ensures monotonic improvement

        Args:
            trajectories: All rollout trajectories (not just failures).
            advantages: GRPO advantage value for each trajectory.
            rewards: Raw reward value for each trajectory.
            current_skills: Current skill bank JSON dict.
            skill_format: Skill bank format ("tags"/"naive"/"tool_skills").
            eval_fn: Eval gate callback: eval_fn(S_candidate) -> float.
                     Returns average reward on validation set.
                     If None, skip Eval gate (accept update directly).
            eval_tolerance: Eval gate tolerance ε.
            top_k_trajectories: Top-K trajectories for positive/negative groups.
            semantic_dedup_threshold: Semantic dedup threshold.
            shrink_on_fail: Whether to try shrinking step size on Eval failure.

        Returns:
            Same format as analyze_failures() with additional sa_grpo_meta key.
        """
        # ── Phase A: Functional Gradient Estimation ────────────────

        # Step 1: Advantage-weighted grouping
        indexed = list(enumerate(zip(trajectories, advantages, rewards)))
        positive = [(i, t, a, r) for i, (t, a, r) in indexed if a > 0]
        negative = [(i, t, a, r) for i, (t, a, r) in indexed if a < 0]

        # Sort by |advantage| descending, take top-K
        positive.sort(key=lambda x: abs(x[2]), reverse=True)
        negative.sort(key=lambda x: abs(x[2]), reverse=True)
        top_positive = positive[:top_k_trajectories]
        top_negative = negative[:top_k_trajectories]

        if not top_positive and not top_negative:
            print("[SA-GRPO] No trajectories with non-zero advantage, skipping S-step")
            return self._empty_update_result(rollback=True)

        # Step 2: Compute next_dyn_idx
        next_dyn_idx = self._next_dyn_index(current_skills)

        # Step 2.5: Summarize trajectories if enabled (Plan B)
        if self.enable_trajectory_summarization:
            print("[SA-GRPO] Summarizing trajectories before "
                  "contrastive prompt construction...")
            all_trajs_to_summarize = (
                [(idx, traj, adv, rew, 'positive')
                 for idx, traj, adv, rew in top_positive]
                + [(idx, traj, adv, rew, 'negative')
                   for idx, traj, adv, rew in top_negative]
            )
            summaries = self._batch_summarize_trajectories(
                all_trajs_to_summarize
            )
        else:
            summaries = None

        # Step 3: Build ContrastivePrompt
        contrastive_prompt = self._build_contrastive_prompt(
            top_positive=top_positive,
            top_negative=top_negative,
            current_skills=current_skills,
            skill_format=skill_format,
            next_dyn_idx=next_dyn_idx,
            trajectory_summaries=summaries,
        )

        # Step 4: VLM generates skill candidates (with retry)
        import time as _time
        max_retries = 3
        raw_response = None
        candidates = None
        total_candidates = 0

        for attempt in range(1, max_retries + 1):
            try:
                _start = _time.time()
                # Use higher temperature on retries to encourage diverse output
                temp = 0.3 if attempt == 1 else 0.5 + (attempt - 2) * 0.2
                print(f"[SA-GRPO] Calling {self.model} for "
                      f"contrastive skill generation "
                      f"(attempt {attempt}/{max_retries}, temp={temp})...")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user",
                               "content": contrastive_prompt}],
                    max_tokens=self.max_tokens,
                    temperature=temp,
                )
                _elapsed = _time.time() - _start
                raw_response = response.choices[0].message.content
                print(f"[SA-GRPO] Response received in {_elapsed:.1f}s "
                      f"({len(raw_response)} chars)")
            except Exception as e:
                print(f"[SA-GRPO] Error calling {self.model} "
                      f"(attempt {attempt}): {e}")
                if attempt == max_retries:
                    return self._empty_update_result(rollback=True)
                continue

            candidates = self._parse_multi_layer_response(
                raw_response, skill_format
            )
            total_candidates = (
                len(candidates.get('general_skills', []))
                + sum(len(v) for v in candidates.get(
                    'task_specific_skills', {}).values())
                + len(candidates.get('common_mistakes', []))
                + sum(len(v) for v in candidates.get(
                    'tool_skills', {}).values())
            )
            if total_candidates > 0:
                break

            print(f"[SA-GRPO] Attempt {attempt}: VLM returned "
                  f"no valid candidates, raw response "
                  f"({len(raw_response)} chars): "
                  f"{raw_response[:300]}")
            if attempt < max_retries:
                print(f"[SA-GRPO] Retrying with higher temperature...")

        if total_candidates == 0:
            print("[SA-GRPO] All retries exhausted, VLM returned "
                  "no valid skill candidates, skipping S-step")
            print(f"[SA-GRPO] Last raw VLM response "
                  f"({len(raw_response) if raw_response else 0} chars): "
                  f"{raw_response[:500] if raw_response else 'N/A'}")
            return self._empty_update_result(
                rollback=True,
                meta={
                    'num_positive_trajectories': len(top_positive),
                    'num_negative_trajectories': len(top_negative),
                    'eval_score_new': None,
                    'eval_score_old': None,
                    'eval_passed': False,
                    'shrink_attempted': False,
                    'rollback': True,
                },
            )

        # ── Phase B: Trust Region Filtering ────────────────────────

        # Step 5: Structural constraint (reuse max_new_skills_per_update)
        for layer_key in ['general_skills', 'common_mistakes']:
            layer = candidates.get(layer_key, [])
            if len(layer) > self.max_new_skills_per_update:
                candidates[layer_key] = layer[:self.max_new_skills_per_update]

        for task_type, skills in candidates.get('task_specific_skills', {}).items():
            if len(skills) > self.max_new_skills_per_update:
                candidates['task_specific_skills'][task_type] = \
                    skills[:self.max_new_skills_per_update]

        for tool_name, skills in candidates.get('tool_skills', {}).items():
            if len(skills) > self.max_new_skills_per_update:
                candidates['tool_skills'][tool_name] = \
                    skills[:self.max_new_skills_per_update]

        # Step 6: Semantic dedup (against existing skills)
        candidates = self._semantic_dedup_candidates(
            candidates, current_skills, threshold=semantic_dedup_threshold
        )

        # Step 7: Reassign dyn_NNN IDs
        all_candidates_flat = self._flatten_candidates(candidates)
        if all_candidates_flat:
            reassigned = self._reassign_dyn_ids(
                all_candidates_flat, start_idx=next_dyn_idx
            )
            # Redistribute reassigned skills back to layers
            idx = 0
            n_general = len(candidates.get('general_skills', []))
            candidates['general_skills'] = reassigned[idx:idx + n_general]
            idx += n_general

            for task_type in list(
                candidates.get('task_specific_skills', {}).keys()
            ):
                n = len(candidates['task_specific_skills'][task_type])
                candidates['task_specific_skills'][task_type] = \
                    reassigned[idx:idx + n]
                idx += n

            n_mistakes = len(candidates.get('common_mistakes', []))
            candidates['common_mistakes'] = reassigned[idx:idx + n_mistakes]
            idx += n_mistakes

            for tool_name in list(
                candidates.get('tool_skills', {}).keys()
            ):
                n = len(candidates['tool_skills'][tool_name])
                candidates['tool_skills'][tool_name] = \
                    reassigned[idx:idx + n]
                idx += n

        # ── Phase C: Eval Gate ─────────────────────────────────────

        meta = {
            'num_positive_trajectories': len(top_positive),
            'num_negative_trajectories': len(top_negative),
            'eval_score_new': None,
            'eval_score_old': None,
            'eval_passed': True,  # default pass (when no eval_fn)
            'shrink_attempted': False,
            'rollback': False,
        }

        if eval_fn is not None:
            score_old = eval_fn(current_skills)
            meta['eval_score_old'] = score_old

            # Try full update
            score_new = eval_fn(
                self._merge_candidates(current_skills, candidates)
            )
            meta['eval_score_new'] = score_new

            if score_new >= score_old - eval_tolerance:
                meta['eval_passed'] = True
                print(f"[SA-GRPO] Eval gate PASSED: "
                      f"score_new={score_new:.4f} >= "
                      f"score_old={score_old:.4f} - ε={eval_tolerance}")
            else:
                print(f"[SA-GRPO] Eval gate FAILED: "
                      f"score_new={score_new:.4f} < "
                      f"score_old={score_old:.4f} - ε={eval_tolerance}")

                if shrink_on_fail:
                    # Shrink step: keep only top-1 per layer
                    meta['shrink_attempted'] = True
                    shrunk = self._shrink_candidates(candidates)
                    score_shrunk = eval_fn(
                        self._merge_candidates(current_skills, shrunk)
                    )

                    if score_shrunk >= score_old - eval_tolerance:
                        candidates = shrunk
                        meta['eval_score_new'] = score_shrunk
                        meta['eval_passed'] = True
                        print(f"[SA-GRPO] Shrink step PASSED: "
                              f"score={score_shrunk:.4f}")
                    else:
                        # Rollback: no update this time
                        meta['eval_passed'] = False
                        meta['rollback'] = True
                        print(f"[SA-GRPO] Shrink step FAILED: "
                              f"score={score_shrunk:.4f}, "
                              f"rolling back (no update)")
                        return self._empty_update_result(
                            rollback=True, meta=meta
                        )
                else:
                    meta['eval_passed'] = False
                    meta['rollback'] = True
                    print("[SA-GRPO] Eval gate FAILED and shrink disabled, "
                          "rolling back")
                    return self._empty_update_result(
                        rollback=True, meta=meta
                    )

        # Record update history for cumulative summary tracking
        total_generated = (
            len(candidates.get('general_skills', []))
            + sum(len(v) for v in candidates.get(
                'task_specific_skills', {}).values())
            + len(candidates.get('common_mistakes', []))
            + sum(len(v) for v in candidates.get(
                'tool_skills', {}).values())
        )
        self.update_history.append({
            'num_failures_analyzed': len(top_positive) + len(top_negative),
            'num_skills_generated': total_generated,
            'mode': 'sa_grpo',
            'layers': {
                'general': len(candidates.get('general_skills', [])),
                'task_specific': {
                    k: len(v) for k, v in
                    candidates.get('task_specific_skills', {}).items()
                },
                'common_mistakes': len(
                    candidates.get('common_mistakes', [])
                ),
                'tool_skills': {
                    k: len(v) for k, v in
                    candidates.get('tool_skills', {}).items()
                },
            },
        })

        candidates['sa_grpo_meta'] = meta
        return candidates

    # ── SA-GRPO helper methods ────────────────────────────────────

    def _build_contrastive_prompt(
        self,
        top_positive: List[tuple],
        top_negative: List[tuple],
        current_skills: Dict,
        skill_format: str = "tags",
        next_dyn_idx: int = 1,
        trajectory_summaries: Optional[Dict[tuple, str]] = None,
    ) -> str:
        """Build advantage-weighted positive/negative contrastive prompt
        (SA-GRPO Phase A core).

        Core differences from _build_analysis_prompt():
        - Includes both positive and negative trajectories (not just failures)
        - Each trajectory annotated with advantage value as weight
        - Asks VLM to extract advantage-weighted behavioral differences
        """
        sections = []

        # Header
        sections.append(
            "You are a skill analysis expert for a visual generation "
            "agent system.\n"
            "Analyze the following agent trajectories with their "
            "advantage scores.\n"
            "Advantage > 0 means the trajectory performed BETTER "
            "than average.\n"
            "Advantage < 0 means the trajectory performed WORSE "
            "than average.\n"
            "|Advantage| indicates the strength of the signal — "
            "higher magnitude = more important.\n"
        )

        # Positive trajectories
        sections.append(
            "## HIGH-ADVANTAGE TRAJECTORIES "
            "(behaviors to REINFORCE):\n"
        )
        for rank, (idx, traj, adv, rew) in enumerate(top_positive, 1):
            task_type = traj.get('task_type', 'unknown')
            task_desc = traj.get('task', 'N/A')
            # Use summary if available (Plan B), otherwise raw trajectory
            if trajectory_summaries and ('positive', rank - 1) in trajectory_summaries:
                trajectory_text = (
                    f"  [SUMMARIZED] "
                    f"{trajectory_summaries[('positive', rank - 1)]}"
                )
            else:
                trajectory_text = \
                    self._format_trajectory_for_prompt(traj)
            sections.append(
                f"### Trajectory #{rank} "
                f"[advantage={adv:+.3f}, reward={rew:.3f}] "
                f"(task_type: {task_type})\n"
                f"Task: {task_desc}\n"
                f"{trajectory_text}\n"
            )

        # Negative trajectories
        sections.append(
            "## LOW-ADVANTAGE TRAJECTORIES "
            "(behaviors to AVOID):\n"
        )
        for rank, (idx, traj, adv, rew) in enumerate(top_negative, 1):
            task_type = traj.get('task_type', 'unknown')
            task_desc = traj.get('task', 'N/A')
            # Use summary if available (Plan B), otherwise raw trajectory
            if trajectory_summaries and ('negative', rank - 1) in trajectory_summaries:
                trajectory_text = (
                    f"  [SUMMARIZED] "
                    f"{trajectory_summaries[('negative', rank - 1)]}"
                )
            else:
                trajectory_text = \
                    self._format_trajectory_for_prompt(traj)
            sections.append(
                f"### Trajectory #{rank} "
                f"[advantage={adv:+.3f}, reward={rew:.3f}] "
                f"(task_type: {task_type})\n"
                f"Task: {task_desc}\n"
                f"{trajectory_text}\n"
            )

        # Current skills (avoid duplication)
        existing_titles = []
        for s in current_skills.get('general_skills', []):
            existing_titles.append(s.get('title', ''))
        for cat_skills in current_skills.get(
            'task_specific_skills', {}
        ).values():
            for s in cat_skills:
                existing_titles.append(s.get('title', ''))
        for m in current_skills.get('common_mistakes', []):
            existing_titles.append(
                m.get('description', '')[:50]
            )
        for tool_entry in current_skills.get('tool_skills', []):
            for s in tool_entry.get('skills', []):
                existing_titles.append(s.get('title', ''))
        # Only show existing titles as a brief reference (not overwhelming)
        if len(existing_titles) > 15:
            sections.append(
                f"## EXISTING SKILL TITLES "
                f"(for reference, {len(existing_titles)} total — "
                f"avoid exact duplicates but similar skills with "
                f"different focus are acceptable):\n"
                f"{existing_titles[:15]} ... and {len(existing_titles) - 15} more\n"
            )
        else:
            sections.append(
                f"## EXISTING SKILL TITLES "
                f"(avoid exact duplicates, but similar skills with "
                f"different focus are acceptable):\n"
                f"{existing_titles}\n"
            )

        # Task types and tool names (for multi-layer output)
        task_types = list(
            current_skills.get('task_specific_skills', {}).keys()
        )
        tool_names = [
            t.get('tool_name', '')
            for t in current_skills.get('tool_skills', [])
        ]
        if task_types:
            sections.append(f"EXISTING_TASK_TYPES: {task_types}")
        if tool_names:
            sections.append(f"EXISTING_TOOL_NAMES: {tool_names}")

        # Collect task types from trajectories for example
        traj_task_types = list(set(
            t.get('task_type', 'unknown')
            for _, t, _, _ in (top_positive + top_negative)
            if t.get('task_type')
        ))

        # Generation instructions
        format_instructions = self._format_skill_format_instructions(
            skill_format
        )
        multi_layer_schema = \
            self._format_multi_layer_schema_instructions(
                skill_format, next_dyn_idx
            )
        # Add concrete example output format
        example_output = self._format_multi_layer_example(
            skill_format, next_dyn_idx,
            task_types=traj_task_types or task_types,
            tool_names=tool_names,
        )
        sections.append(
            f"\n## TASK:\n"
            f"Based on the advantage-weighted behavioral differences "
            f"between high-advantage and low-advantage trajectories, "
            f"generate NEW skills.\n\n"
            f"IMPORTANT: You MUST generate at least 3 new skills. "
            f"Even if existing skills partially cover the area, find "
            f"NEW angles, refinements, or specializations. "
            f"Analyze the specific behavioral patterns that distinguish "
            f"high-advantage from low-advantage trajectories and "
            f"create actionable skills to capture these patterns.\n\n"
            f"Key principles:\n"
            f"(1) Focus on the CONTRAST between positive and negative "
            f"behaviors — what did successful trajectories do differently?\n"
            f"(2) Weight your analysis by |advantage| — higher "
            f"magnitude signals are more important\n"
            f"(3) Skills should REINFORCE high-advantage patterns and "
            f"PREVENT low-advantage patterns\n"
            f"(4) Avoid exact duplicates of existing skills, but you CAN "
            f"create skills that refine, specialize, or extend existing "
            f"ones for the specific failure patterns observed\n"
            f"(5) Each skill must be actionable and specific\n"
            f"(6) If you cannot find completely new patterns, create "
            f"skills that address the specific error modes seen in "
            f"the low-advantage trajectories\n\n"
            f"{format_instructions}\n"
            f"{multi_layer_schema}\n\n"
            f"{example_output}\n\n"
            f"Return ONLY a JSON object with the multi-layer "
            f"structure, no other text. "
            f"Do NOT return empty arrays — you MUST generate at least "
            f"3 skills total across all categories."
        )

        return "\n".join(sections)

    # ── Trajectory Summarization (Plan B) ─────────────────────

    def _summarize_single_trajectory(
        self,
        traj: Dict,
        advantage: float,
        reward: float,
        group: str,
    ) -> str:
        """Summarize a single trajectory by calling VLM.

        Produces a concise summary (≤ summary_max_tokens) that captures:
        - Task goal and type
        - Key actions taken (tool calls, parameters)
        - Critical decision points and outcomes
        - Final result and why it succeeded/failed

        Args:
            traj: Trajectory dict with 'task', 'task_type', 'trajectory'/'steps'.
            advantage: GRPO advantage value.
            reward: Raw reward value.
            group: 'positive' or 'negative' (for context in prompt).

        Returns:
            Summary string, or fallback truncated text on error.
        """
        task_desc = traj.get('task', 'N/A')
        task_type = traj.get('task_type', 'unknown')

        # Build full trajectory text (with generous but bounded length)
        steps = traj.get('trajectory', [])
        if not steps:
            steps = traj.get('steps', [])

        traj_lines = []
        total_chars = 0
        for step in steps:
            if isinstance(step, dict):
                action = step.get('action', step.get('role', ''))
                content = step.get(
                    'content', step.get('observation', '')
                )
                # Clean base64 image data to avoid polluting VLM input
                content = self._clean_base64_from_text(content)
                line = f"  {action}: {content}"
            elif isinstance(step, str):
                line = f"  {self._clean_base64_from_text(step)}"
            else:
                continue
            # Per-step hard limit to avoid single huge step
            if len(line) > 2000:
                line = line[:2000] + "...[truncated]"
            total_chars += len(line)
            traj_lines.append(line)
            # Total trajectory text hard limit
            if total_chars > self.max_trajectory_chars_for_summary:
                traj_lines.append(
                    "  ...[remaining steps truncated for "
                    "summarization]"
                )
                break

        full_trajectory_text = "\n".join(traj_lines) if traj_lines \
            else "(no trajectory data)"

        group_label = (
            "HIGH-ADVANTAGE (better than average)"
            if group == 'positive'
            else "LOW-ADVANTAGE (worse than average)"
        )

        summary_prompt = (
            "You are a trajectory analysis assistant for a visual "
            "generation agent system.\n"
            "The agent uses 5 workflow tags: <plan>, <think>, "
            "<tool_call>, <reflection>, <answer>.\n"
            "Skills in this system are organized into 4 layers:\n"
            "  1. general_skills: broadly applicable skills\n"
            "  2. task_specific_skills: skills for specific task "
            "types (e.g. text2single_image, image_editing)\n"
            "  3. common_mistakes: frequent errors to avoid\n"
            "  4. tool_skills: tool-specific usage skills "
            "(e.g. text2image_tool, image2image_tool)\n\n"
            f"## TRAJECTORY INFO\n"
            f"- Task: {task_desc}\n"
            f"- Task Type: {task_type}\n"
            f"- Advantage: {advantage:+.3f} ({group_label})\n"
            f"- Reward: {reward:.3f}\n\n"
            f"## FULL TRAJECTORY ({len(traj_lines)} lines):\n"
            f"{full_trajectory_text}\n\n"
            f"## TASK:\n"
            f"Summarize this trajectory concisely. Your summary "
            f"MUST cover ALL of the following dimensions to "
            f"preserve information needed for skill extraction:\n\n"
            f"1. **Task & Type**: What was the agent trying to "
            f"do? What task type is this (e.g. text2single_image, "
            f"multi_image, image_editing)?\n"
            f"2. **Planning behavior** (<plan> tag): How did the "
            f"agent plan its approach? Was the plan reasonable, "
            f"complete, or flawed?\n"
            f"3. **Reasoning quality** (<think> tag): How did the "
            f"agent reason before actions? Did it correctly "
            f"analyze the situation?\n"
            f"4. **Tool usage** (<tool_call> tag): Which tools "
            f"were called (exact tool names like text2image_tool, "
            f"image2image_tool, etc.)? What were the key "
            f"parameters (especially prompts)? Were tool choices "
            f"appropriate?\n"
            f"5. **Self-evaluation** (<reflection> tag): How did "
            f"the agent evaluate its outputs? Was the reflection "
            f"accurate? Did it catch real issues?\n"
            f"6. **Final answer** (<answer> tag): How did the "
            f"agent present its final result?\n"
            f"7. **Errors & mistakes**: What specific errors "
            f"occurred? Which tags were affected? (e.g. wrong "
            f"tool in <tool_call>, poor analysis in <reflection>)\n"
            f"8. **Outcome**: Why did this trajectory "
            f"{'succeed' if group == 'positive' else 'fail or underperform'}?\n\n"
            f"Keep the summary under 400 words. "
            f"Be specific about tool names, parameters, "
            f"and error messages. "
            f"Structure the summary by the dimensions above. "
            f"Do NOT generate skills — just summarize."
        )

        max_retries = 3
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                _start = time.time()
                print(
                    f"[SA-GRPO] Summarizing trajectory "
                    f"(attempt {attempt}/{max_retries}, "
                    f"group={group})..."
                )
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user",
                               "content": summary_prompt}],
                    max_tokens=self.summary_max_tokens,
                    temperature=0.1,  # Low temp for factual summary
                )
                _elapsed = time.time() - _start
                summary = response.choices[0].message.content.strip()
                print(
                    f"[SA-GRPO] Trajectory summary generated in "
                    f"{_elapsed:.1f}s ({len(summary)} chars, "
                    f"group={group})"
                )
                # Validate summary is not empty or garbage
                if len(summary) < 20:
                    print(
                        f"[SA-GRPO] WARNING: Summary too short "
                        f"({len(summary)} chars), using fallback. "
                        f"Raw: {summary[:100]}"
                    )
                    return self._format_trajectory_for_prompt(traj)
                return summary
            except Exception as e:
                last_error = e
                print(
                    f"[SA-GRPO] Error summarizing trajectory "
                    f"(attempt {attempt}/{max_retries}): {e}"
                )
                if attempt < max_retries:
                    wait_sec = attempt * 5  # Backoff: 5s, 10s
                    print(
                        f"[SA-GRPO] Retrying in {wait_sec}s "
                        f"(VLM may be queued)..."
                    )
                    time.sleep(wait_sec)

        print(
            f"[SA-GRPO] All {max_retries} retries exhausted for "
            f"trajectory summarization: {last_error}, "
            f"using fallback truncated text"
        )
        return self._format_trajectory_for_prompt(traj)

    def _batch_summarize_trajectories(
        self,
        trajs_with_meta: List[tuple],
    ) -> Dict[tuple, str]:
        """Batch-summarize trajectories using concurrent VLM calls.

        Args:
            trajs_with_meta: List of (idx, traj, advantage, reward, group)
                where group is 'positive' or 'negative'.

        Returns:
            Dict mapping (group, rank) -> summary string.
            rank is 0-based index within each group.
        """
        summaries: Dict[tuple, str] = {}
        # Separate by group to maintain rank ordering
        positive_items = [
            item for item in trajs_with_meta
            if item[4] == 'positive'
        ]
        negative_items = [
            item for item in trajs_with_meta
            if item[4] == 'negative'
        ]

        all_tasks = []  # (group, rank, traj, adv, rew)
        for rank, (idx, traj, adv, rew, group) in enumerate(
            positive_items
        ):
            all_tasks.append(('positive', rank, traj, adv, rew))
        for rank, (idx, traj, adv, rew, group) in enumerate(
            negative_items
        ):
            all_tasks.append(('negative', rank, traj, adv, rew))

        if not all_tasks:
            return summaries

        print(
            f"[SA-GRPO] Batch summarizing {len(all_tasks)} "
            f"trajectories with max_workers="
            f"{self.summary_max_workers}..."
        )
        _batch_start = time.time()

        def _summarize_task(task):
            group, rank, traj, adv, rew = task
            summary = self._summarize_single_trajectory(
                traj, adv, rew, group
            )
            return (group, rank), summary

        with ThreadPoolExecutor(
            max_workers=self.summary_max_workers
        ) as executor:
            futures = {
                executor.submit(_summarize_task, task): task
                for task in all_tasks
            }
            for future in as_completed(futures):
                try:
                    key, summary = future.result()
                    summaries[key] = summary
                except Exception as e:
                    task = futures[future]
                    group, rank = task[0], task[1]
                    print(
                        f"[SA-GRPO] Failed to summarize "
                        f"trajectory ({group}, #{rank}): {e}"
                    )
                    # Fallback: use truncated raw trajectory
                    traj = task[2]
                    summaries[(group, rank)] = \
                        self._format_trajectory_for_prompt(traj)

        _batch_elapsed = time.time() - _batch_start
        print(
            f"[SA-GRPO] Batch summarization completed in "
            f"{_batch_elapsed:.1f}s "
            f"({len(summaries)}/{len(all_tasks)} succeeded)"
        )
        return summaries

    @staticmethod
    def _clean_base64_from_text(text: str) -> str:
        """Remove base64-encoded image data from text to avoid polluting VLM input.

        Replaces data:image/...;base64,... patterns and long base64-like
        strings with a short placeholder so the VLM can still understand
        that an image was present without being confused by raw bytes.
        """
        if not isinstance(text, str):
            text = str(text)
        # Replace data:image/xxx;base64,... patterns
        text = _BASE64_IMAGE_PATTERN.sub('[IMAGE_BASE64_DATA]', text)
        # Replace remaining long base64-like strings (e.g. raw base64 without prefix)
        text = _LONG_BASE64_PATTERN.sub('[LONG_ENCODED_DATA]', text)
        return text

    def _format_trajectory_for_prompt(self, traj: Dict) -> str:
        """Format a trajectory as text for the prompt (last 5 steps)."""
        steps = traj.get('trajectory', [])
        if not steps:
            steps = traj.get('steps', [])
        # Take last 5 steps
        recent_steps = steps[-5:] if len(steps) > 5 else steps
        lines = []
        for step in recent_steps:
            if isinstance(step, dict):
                action = step.get('action', step.get('role', ''))
                content = step.get(
                    'content', step.get('observation', '')
                )
                # Clean base64 image data before truncation
                content = self._clean_base64_from_text(content)
                # Truncate long content
                if len(str(content)) > 500:
                    content = str(content)[:500] + "..."
                lines.append(f"  {action}: {content}")
            elif isinstance(step, str):
                step = self._clean_base64_from_text(step)
                if len(step) > 500:
                    step = step[:500] + "..."
                lines.append(f"  {step}")
        return "\n".join(lines) if lines else \
            "  (no trajectory data)"

    def _semantic_dedup_candidates(
        self,
        candidates: Dict,
        current_skills: Dict,
        threshold: float = 0.85,
    ) -> Dict:
        """Semantic dedup: between candidates + between candidates and existing skills.

        Uses title similarity for dedup (can be upgraded to embedding cosine similarity later).
        """
        # Collect existing skill titles for comparison
        existing_titles = set()
        for s in current_skills.get('general_skills', []):
            existing_titles.add(
                s.get('title', '').lower().strip()
            )
        for cat_skills in current_skills.get(
            'task_specific_skills', {}
        ).values():
            for s in cat_skills:
                existing_titles.add(
                    s.get('title', '').lower().strip()
                )
        for m in current_skills.get('common_mistakes', []):
            existing_titles.add(
                m.get('description', '').lower().strip()[:50]
            )
        for tool_entry in current_skills.get('tool_skills', []):
            for s in tool_entry.get('skills', []):
                existing_titles.add(
                    s.get('title', '').lower().strip()
                )

        def _dedup_list(skills_list, id_field='skill_id'):
            """Dedup a skills list."""
            deduped = []
            seen_titles = set()
            for s in skills_list:
                title = s.get(
                    'title', s.get('description', '')
                ).lower().strip()
                # Check against existing skills
                if title in existing_titles:
                    print(f"[SA-GRPO] Dedup: '{title}' duplicates "
                          f"existing skill, removed")
                    continue
                # Check within candidates
                if title in seen_titles:
                    print(f"[SA-GRPO] Dedup: '{title}' duplicates "
                          f"another candidate, removed")
                    continue
                seen_titles.add(title)
                deduped.append(s)
            return deduped

        # Dedup each layer
        if 'general_skills' in candidates:
            candidates['general_skills'] = _dedup_list(
                candidates['general_skills']
            )
        if 'common_mistakes' in candidates:
            candidates['common_mistakes'] = _dedup_list(
                candidates['common_mistakes'], 'mistake_id'
            )
        for task_type in list(
            candidates.get('task_specific_skills', {}).keys()
        ):
            candidates['task_specific_skills'][task_type] = \
                _dedup_list(
                    candidates['task_specific_skills'][task_type]
                )
        for tool_name in list(
            candidates.get('tool_skills', {}).keys()
        ):
            candidates['tool_skills'][tool_name] = _dedup_list(
                candidates['tool_skills'][tool_name]
            )

        return candidates

    def _flatten_candidates(self, candidates: Dict) -> List[Dict]:
        """Flatten multi-layer candidates into a single list (for ID reassignment)."""
        flat = []
        flat.extend(candidates.get('general_skills', []))
        for skills in candidates.get(
            'task_specific_skills', {}
        ).values():
            flat.extend(skills)
        flat.extend(candidates.get('common_mistakes', []))
        for skills in candidates.get('tool_skills', {}).values():
            flat.extend(skills)
        return flat

    def _merge_candidates(
        self, current_skills: Dict, candidates: Dict
    ) -> Dict:
        """Merge candidates into current skill bank (for Eval gate evaluation).

        Does not modify original dicts, returns a deep copy of the merged result.
        """
        import copy
        merged = copy.deepcopy(current_skills)

        # Merge general_skills
        merged.setdefault('general_skills', []).extend(
            candidates.get('general_skills', [])
        )

        # Merge task_specific_skills
        for task_type, skills in candidates.get(
            'task_specific_skills', {}
        ).items():
            merged.setdefault(
                'task_specific_skills', {}
            ).setdefault(task_type, []).extend(skills)

        # Merge common_mistakes
        merged.setdefault('common_mistakes', []).extend(
            candidates.get('common_mistakes', [])
        )

        # Merge tool_skills
        for tool_name, skills in candidates.get(
            'tool_skills', {}
        ).items():
            tool_skills = merged.setdefault('tool_skills', [])
            found = False
            for entry in tool_skills:
                if entry.get('tool_name') == tool_name:
                    entry.setdefault('skills', []).extend(skills)
                    found = True
                    break
            if not found:
                tool_skills.append({
                    'tool_name': tool_name, 'skills': skills
                })

        return merged

    def _shrink_candidates(self, candidates: Dict) -> Dict:
        """Shrink step size: keep only the first candidate skill per layer."""
        shrunk = {
            'general_skills':
                candidates.get('general_skills', [])[:1],
            'task_specific_skills': {},
            'common_mistakes':
                candidates.get('common_mistakes', [])[:1],
            'tool_skills': {},
        }
        for task_type, skills in candidates.get(
            'task_specific_skills', {}
        ).items():
            if skills:
                shrunk['task_specific_skills'][task_type] = \
                    skills[:1]
        for tool_name, skills in candidates.get(
            'tool_skills', {}
        ).items():
            if skills:
                shrunk['tool_skills'][tool_name] = skills[:1]
        return shrunk

    def _empty_update_result(
        self, rollback: bool = False, meta: Dict = None
    ) -> Dict:
        """Return an empty update result (for skip or rollback)."""
        return {
            'general_skills': [],
            'task_specific_skills': {},
            'common_mistakes': [],
            'tool_skills': {},
            'sa_grpo_meta': meta or {
                'num_positive_trajectories': 0,
                'num_negative_trajectories': 0,
                'eval_score_new': None,
                'eval_score_old': None,
                'eval_passed': False,
                'shrink_attempted': False,
                'rollback': rollback,
            },
        }
