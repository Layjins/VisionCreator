"""
Lightweight skills-only memory system for vision agent.

Migrated from SkillRL/agent_system/memory/skills_only_memory.py with the
following changes:
  - Removed BaseMemory inheritance and its abstract method stubs
  - Default mode is "model_judge": a two-stage approach where the model
    itself first classifies the task type (using its own inference, no
    extra model needed), then only the relevant skills are
    injected into the prompt
  - All other methods (retrieve, format_for_prompt, embedding, dynamic update)
    are kept as-is from the original implementation

Supports four retrieval modes:
  - "model_judge" (default): two-stage approach — the model itself first
    classifies the task type via a lightweight classification prompt
    (using its own inference, no extra model needed), then only the
    matching category's skills are injected.  Most accurate + compact prompt.
  - "all_in_prompt": inject ALL task-specific skills grouped by category
    into the prompt.  The model decides which skills apply.  Accurate but
    verbose (prompt can be very long when skill bank is large).
  - "template": keyword-based task type detection + return all task-specific
    skills for the matched category (original behaviour, zero latency).
  - "embedding": encode the task description with Qwen3-Embedding-0.6B and
    rank both general and task-specific skills by cosine similarity, so only
    the top-k most relevant ones are injected into the prompt.
"""

import json
import os
from typing import Dict, Any, List, Optional, Callable


class SkillsOnlyMemory:
    """
    Lightweight memory system that only uses Claude-style skills.

    Retrieval mode is controlled by the ``retrieval_mode`` constructor argument:

    * ``"model_judge"`` (default) – **two-stage** approach.  Stage 1: the
      model itself classifies the user's task into one of the predefined
      task types using a lightweight classification prompt (using its own
      inference, no extra model needed).  Stage 2: only the skills
      matching the classified task type are injected into the vision agent
      prompt.  Most accurate + compact prompt.  Requires a ``classify_fn``
      callback to be passed to :meth:`retrieve`.

    * ``"all_in_prompt"`` – inject *all* task-specific skills grouped by
      category into the prompt.  The model itself decides which skills are
      relevant.  Accurate but can produce very long prompts when the skill
      bank is large.

    * ``"template"`` – keyword matching selects the task category;
      *all* task-specific skills for that category are returned, and the first
      ``top_k`` general skills are returned in document order.  No embedding
      model is needed.

    * ``"embedding"`` – the task description is encoded with a
      SentenceTransformer model (Qwen3-Embedding-0.6B by default).  Both
      general skills and task-specific skills (searched across **all**
      categories) are ranked by cosine similarity and the top-k are returned.
      Skill embeddings are pre-computed once and cached in memory.

    Hot-reload support
    ------------------
    When ``enable_hot_reload=True`` (default), the skill bank JSON file is
    monitored for external changes.  If the file's ``mtime`` changes between
    ``retrieve()`` calls, the skills are reloaded automatically.  This enables
    the following training-loop workflow without any Ray RPC complexity:

    1. Trainer saves ``updated_skills_step{N}.json`` **and** overwrites the
       original ``skills_json_path`` on disk.
    2. On the next rollout batch, each worker's ``SkillsOnlyMemory`` detects
       the change and reloads, picking up newly generated ``dyn_NNN`` skills.
    """

    # ------------------------------------------------------------------ #
    # Construction                                                         #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        skills_json_path: str,
        retrieval_mode: str = "model_judge",
        embedding_model_path: Optional[str] = None,
        task_specific_top_k: Optional[int] = None,
        enable_hot_reload: bool = True,
        max_general_skills: Optional[int] = None,
        max_task_specific_skills_per_type: Optional[int] = None,
        max_common_mistakes: Optional[int] = None,
        max_tool_skills_per_tool: Optional[int] = None,
        default_skill_score: float = 1.0,
    ):
        """
        Args:
            skills_json_path:     Path to Claude-style skills JSON file.
            retrieval_mode:       ``"model_judge"`` (default), ``"all_in_prompt"``,
                                  ``"template"``, or ``"embedding"``.
            embedding_model_path: Local path (or HF model ID) for the
                                  SentenceTransformer embedding model.  Only
                                  used when ``retrieval_mode="embedding"``.
                                  Defaults to ``"Qwen/Qwen3-Embedding-0.6B"``.
            task_specific_top_k:  Maximum number of task-specific skills to
                                  return.  ``None`` means *return all* in
                                  template/model_judge mode and use ``top_k``
                                  (general skills count) in embedding mode.
            enable_hot_reload:    If ``True`` (default), automatically reload
                                  the skill bank from disk when the JSON file
                                  is externally updated (e.g. by the trainer's
                                  dynamic skill update).  This is detected via
                                  file mtime comparison.
            max_general_skills:   Maximum number of ``general_skills``.
                                  When exceeded after adding new skills, the
                                  lowest-scored general skills are evicted.
                                  ``None`` means no limit.
            max_task_specific_skills_per_type:
                                  Maximum number of skills per task type in
                                  ``task_specific_skills``.  When a task type
                                  exceeds this limit after adding new skills,
                                  the lowest-scored skills in that type are
                                  evicted.  ``None`` means no limit.
            max_common_mistakes:  Maximum number of ``common_mistakes``.
                                  When exceeded after adding new mistakes,
                                  the lowest-scored mistakes are evicted.
                                  ``None`` means no limit.
            max_tool_skills_per_tool:
                                  Maximum number of skills per tool in
                                  ``tool_skills`` (only for tool_skills format).
                                  When a tool exceeds this limit after adding
                                  new skills, the lowest-scored skills in that
                                  tool are evicted.  ``None`` means no limit.
            default_skill_score:  Default score assigned to skills that don't
                                  have a ``"score"`` field.  Static skills from
                                  the initial JSON typically use this value.
        """
        if retrieval_mode not in ("model_judge", "all_in_prompt", "template", "embedding"):
            raise ValueError(
                f"retrieval_mode must be 'model_judge', 'all_in_prompt', 'template' or 'embedding', "
                f"got '{retrieval_mode}'"
            )

        if not os.path.exists(skills_json_path):
            raise FileNotFoundError(f"Skills file not found: {skills_json_path}")

        self._skills_json_path = skills_json_path
        self._enable_hot_reload = enable_hot_reload
        self._last_mtime: float = os.path.getmtime(skills_json_path)
        self._max_general_skills = max_general_skills
        self._max_task_specific_skills_per_type = max_task_specific_skills_per_type
        self._max_common_mistakes = max_common_mistakes
        self._max_tool_skills_per_tool = max_tool_skills_per_tool
        self._default_skill_score = default_skill_score

        with open(skills_json_path, 'r') as f:
            content = f.read()
        if not content.strip():
            # File is empty — likely being written by another process.
            # Retry a few times with a short delay.
            import time as _time
            for _retry in range(5):
                _time.sleep(0.5)
                with open(skills_json_path, 'r') as f:
                    content = f.read()
                if content.strip():
                    break
            if not content.strip():
                raise ValueError(
                    f"Skills JSON file is empty after retries: {skills_json_path}. "
                    f"This may indicate a concurrent write issue — check that "
                    f"save_skills() uses atomic writes."
                )
        self.skills = json.loads(content)

        # Ensure every skill has a "score" field (for size-limit eviction)
        self._ensure_scores()

        self.retrieval_mode = retrieval_mode
        self.embedding_model_path = embedding_model_path or "Qwen/Qwen3-Embedding-0.6B"
        # Sanitize task_specific_top_k: Hydra CLI may pass string "None"
        # instead of Python None (e.g. +...top_k_task_specific=None)
        self.task_specific_top_k = self._sanitize_top_k(task_specific_top_k)

        # Lazy-initialised embedding state (only used in embedding mode)
        self._embedding_model = None
        self._skill_embeddings_cache: Optional[Dict] = None

        # ---- Detect skill JSON format ----
        self.skill_format = self._detect_skill_format()

        self._log_skill_stats(retrieval_mode)

        # In embedding mode, pre-compute skill embeddings eagerly so the first
        # retrieve() call is not slower than subsequent ones.
        if retrieval_mode == "embedding":
            self._compute_skill_embeddings()

        # ---- model_judge 相关配置 ----
        self._rebuild_category_and_classify_cache()

    def _detect_skill_format(self) -> str:
        """Auto-detect the skill JSON format from the loaded data.

        Three formats are supported:
          - ``"tags"``: original format where each skill has a ``tags`` dict
            mapping tag names (plan/think/tool_call/reflection/answer) to
            guidance strings.  ``common_mistakes`` may have ``tags_affected``.
          - ``"tool_skills"``: same as ``tags`` format but with an additional
            top-level ``tool_skills`` list providing per-tool usage guidance.
          - ``"naive"``: each skill has a single ``skills`` string field
            (no per-tag breakdown).  ``common_mistakes`` have no
            ``tags_affected``.

        Returns:
            One of ``"tags"``, ``"tool_skills"``, or ``"naive"``.
        """
        # Check for tool_skills top-level key
        if self.skills.get('tool_skills'):
            return "tool_skills"
        # Check first general skill for format
        general = self.skills.get('general_skills', [])
        if general:
            first = general[0]
            if first.get('tags') and isinstance(first['tags'], dict):
                return "tags"
            if first.get('skills') and isinstance(first['skills'], str):
                return "naive"
        return "tags"  # fallback to original format

    @staticmethod
    def _sanitize_top_k(value):
        """Sanitize a top_k value that may come from Hydra CLI as a string.

        Hydra/OmegaConf converts ``+foo=None`` to the **string** ``"None"``
        instead of Python ``None``.  Similarly, ``+foo=5`` may arrive as
        ``"5"``.  This helper converts such values to the correct Python type.

        Returns:
            ``None`` if the value represents null, ``int`` otherwise.
        """
        if value is None:
            return None
        if isinstance(value, str):
            if value.lower() in ('none', 'null', ''):
                return None
            try:
                return int(value)
            except ValueError:
                print(f"[SkillsOnlyMemory] WARNING: invalid top_k value "
                      f"'{value}', treating as None")
                return None
        if isinstance(value, float):
            return int(value)
        return value  # already int or compatible type

    def _ensure_scores(self):
        """Ensure every skill in the bank has a ``score`` field.

        Skills loaded from the initial JSON typically don't have a score;
        they are assigned ``_default_skill_score`` (default 1.0).  Dynamically
        generated skills may already carry a score from the updater.
        """
        for skill in self.skills.get('general_skills', []):
            if 'score' not in skill:
                skill['score'] = self._default_skill_score
        for skills_list in self.skills.get('task_specific_skills', {}).values():
            for skill in skills_list:
                if 'score' not in skill:
                    skill['score'] = self._default_skill_score
        for mistake in self.skills.get('common_mistakes', []):
            if 'score' not in mistake:
                mistake['score'] = self._default_skill_score
        # tool_skills: ensure scores for per-tool skills
        for tool_entry in self.skills.get('tool_skills', []):
            for skill in tool_entry.get('skills', []):
                if 'score' not in skill:
                    skill['score'] = self._default_skill_score

    def enforce_size_limit(self) -> List[Dict]:
        """Enforce per-layer skill bank size limits by evicting lowest-scored skills.

        Four independent limits are enforced:
          - ``max_general_skills``: caps the number of ``general_skills``.
          - ``max_task_specific_skills_per_type``: caps the number of skills
            **per task type** in ``task_specific_skills``.
          - ``max_common_mistakes``: caps the number of ``common_mistakes``.
          - ``max_tool_skills_per_tool``: caps the number of skills **per tool**
            in ``tool_skills`` (only for tool_skills format).

        Eviction priority (within each layer):
          1. Dynamic skills (``dyn_NNN``) are evicted first — they are
             experimental and less proven than curated static skills.
          2. Among candidates with equal priority tier, the lowest-scored
             skill is evicted first.
          3. If scores are also equal, the most recently added skill (highest
             index) is evicted first (LIFO).

        Returns:
            List of evicted skill dicts (empty if no eviction was needed).
        """
        evicted = []

        # --- Layer 1: general_skills ---
        if self._max_general_skills is not None:
            general_list = self.skills.get('general_skills', [])
            if len(general_list) > self._max_general_skills:
                n_to_remove = len(general_list) - self._max_general_skills
                # Build sortable entries: (score, is_static, index, skill)
                entries = []
                for idx, skill in enumerate(general_list):
                    is_static = 0 if skill.get('skill_id', '').startswith('dyn_') else 1
                    score = skill.get('score', self._default_skill_score)
                    entries.append((score, is_static, idx, skill))
                # Sort: lowest score first, dyn_ before static, highest index first (LIFO)
                entries.sort(key=lambda x: (x[0], x[1], -x[2]))

                ids_to_remove = set()
                for i in range(min(n_to_remove, len(entries))):
                    skill = entries[i][3]
                    skill_id = skill.get('skill_id', f'unknown_gen_{i}')
                    ids_to_remove.add(skill_id)
                    evicted.append(skill)
                    print(f"[SkillsOnlyMemory] Evicting general skill: {skill_id} "
                          f"(score={skill.get('score', '?'):.2f})")

                if ids_to_remove:
                    self.skills['general_skills'] = [
                        s for s in general_list
                        if s.get('skill_id', '') not in ids_to_remove
                    ]

        # --- Layer 2: task_specific_skills (per type) ---
        if self._max_task_specific_skills_per_type is not None:
            for cat_key, skills_list in list(self.skills.get('task_specific_skills', {}).items()):
                if len(skills_list) > self._max_task_specific_skills_per_type:
                    n_to_remove = len(skills_list) - self._max_task_specific_skills_per_type
                    entries = []
                    for idx, skill in enumerate(skills_list):
                        is_static = 0 if skill.get('skill_id', '').startswith('dyn_') else 1
                        score = skill.get('score', self._default_skill_score)
                        entries.append((score, is_static, idx, skill))
                    entries.sort(key=lambda x: (x[0], x[1], -x[2]))

                    ids_to_remove = set()
                    for i in range(min(n_to_remove, len(entries))):
                        skill = entries[i][3]
                        skill_id = skill.get('skill_id', f'unknown_task_{i}')
                        ids_to_remove.add(skill_id)
                        evicted.append(skill)
                        print(f"[SkillsOnlyMemory] Evicting task skill ({cat_key}): "
                              f"{skill_id} (score={skill.get('score', '?'):.2f})")

                    if ids_to_remove:
                        self.skills['task_specific_skills'][cat_key] = [
                            s for s in skills_list
                            if s.get('skill_id', '') not in ids_to_remove
                        ]

        # --- Layer 3: common_mistakes ---
        if self._max_common_mistakes is not None:
            mistakes_list = self.skills.get('common_mistakes', [])
            if len(mistakes_list) > self._max_common_mistakes:
                n_to_remove = len(mistakes_list) - self._max_common_mistakes
                entries = []
                for idx, mistake in enumerate(mistakes_list):
                    is_static = 0 if mistake.get('mistake_id', '').startswith('dyn_') else 1
                    score = mistake.get('score', self._default_skill_score)
                    entries.append((score, is_static, idx, mistake))
                entries.sort(key=lambda x: (x[0], x[1], -x[2]))

                ids_to_remove = set()
                for i in range(min(n_to_remove, len(entries))):
                    mistake = entries[i][3]
                    mistake_id = mistake.get('mistake_id', f'unknown_mistake_{i}')
                    ids_to_remove.add(mistake_id)
                    evicted.append(mistake)
                    print(f"[SkillsOnlyMemory] Evicting common_mistake: {mistake_id} "
                          f"(score={mistake.get('score', '?'):.2f})")

                if ids_to_remove:
                    self.skills['common_mistakes'] = [
                        m for m in mistakes_list
                        if m.get('mistake_id', '') not in ids_to_remove
                    ]

        # --- Layer 4: tool_skills (per tool) ---
        if self._max_tool_skills_per_tool is not None:
            for tool_entry in self.skills.get('tool_skills', []):
                tool_name = tool_entry.get('tool_name', 'unknown')
                skills_list = tool_entry.get('skills', [])
                if len(skills_list) > self._max_tool_skills_per_tool:
                    n_to_remove = len(skills_list) - self._max_tool_skills_per_tool
                    entries = []
                    for idx, skill in enumerate(skills_list):
                        is_static = 0 if skill.get('skill_id', '').startswith('dyn_') else 1
                        score = skill.get('score', self._default_skill_score)
                        entries.append((score, is_static, idx, skill))
                    entries.sort(key=lambda x: (x[0], x[1], -x[2]))

                    ids_to_remove = set()
                    for i in range(min(n_to_remove, len(entries))):
                        skill = entries[i][3]
                        skill_id = skill.get('skill_id', f'unknown_ts_{i}')
                        ids_to_remove.add(skill_id)
                        evicted.append(skill)
                        print(f"[SkillsOnlyMemory] Evicting tool_skill ({tool_name}): "
                              f"{skill_id} (score={skill.get('score', '?'):.2f})")

                    if ids_to_remove:
                        tool_entry['skills'] = [
                            s for s in skills_list
                            if s.get('skill_id', '') not in ids_to_remove
                        ]

        if evicted:
            # Invalidate caches
            self._skill_embeddings_cache = None
            n_general = len(self.skills.get('general_skills', []))
            n_task = sum(len(v) for v in self.skills.get('task_specific_skills', {}).values())
            n_mistakes = len(self.skills.get('common_mistakes', []))
            n_tool_skills = sum(len(t.get('skills', [])) for t in self.skills.get('tool_skills', []))
            print(f"[SkillsOnlyMemory] Evicted {len(evicted)} skills to enforce "
                  f"size limits (general≤{self._max_general_skills}, "
                  f"per_type≤{self._max_task_specific_skills_per_type}, "
                  f"mistakes≤{self._max_common_mistakes}, "
                  f"per_tool≤{self._max_tool_skills_per_tool}). "
                  f"Remaining: {n_general} general + {n_task} task-specific "
                  f"+ {n_mistakes} mistakes + {n_tool_skills} tool-skills")

        return evicted

    def update_skill_scores(self, score_updates: Dict[str, float]):
        """Update scores for specific skills.

        Args:
            score_updates: Dict mapping ``skill_id`` → new score value.
                           Skills not in the bank are silently ignored.
        """
        if not score_updates:
            return

        updated = 0
        for skill in self.skills.get('general_skills', []):
            sid = skill.get('skill_id', '')
            if sid in score_updates:
                old = skill.get('score', self._default_skill_score)
                skill['score'] = score_updates[sid]
                print(f"[SkillsOnlyMemory] Score update: {sid} "
                      f"{old:.3f} → {score_updates[sid]:.3f}")
                updated += 1

        for skills_list in self.skills.get('task_specific_skills', {}).values():
            for skill in skills_list:
                sid = skill.get('skill_id', '')
                if sid in score_updates:
                    old = skill.get('score', self._default_skill_score)
                    skill['score'] = score_updates[sid]
                    print(f"[SkillsOnlyMemory] Score update: {sid} "
                          f"{old:.3f} → {score_updates[sid]:.3f}")
                    updated += 1

        if updated > 0:
            print(f"[SkillsOnlyMemory] Updated scores for {updated} skills")

    def _log_skill_stats(self, retrieval_mode: str):
        """Print a summary of the loaded skill bank."""
        n_general = len(self.skills.get('general_skills', []))
        n_task = sum(len(v) for v in self.skills.get('task_specific_skills', {}).values())
        n_mistakes = len(self.skills.get('common_mistakes', []))
        n_tool_skills = len(self.skills.get('tool_skills', []))
        extra = f", {n_tool_skills} tool-skills" if n_tool_skills else ""
        print(
            f"[SkillsOnlyMemory] Loaded skills: {n_general} general, "
            f"{n_task} task-specific, {n_mistakes} mistakes{extra}  "
            f"| retrieval_mode={retrieval_mode} | format={getattr(self, 'skill_format', 'unknown')}"
        )

    def _rebuild_category_and_classify_cache(self):
        """(Re)build task-type keys, category info, and classification prompt
        from the current ``self.skills`` dict.  Called on init and after
        hot-reload."""
        # 从 skill bank 中提取已有的 task_specific 类别作为候选
        self._task_type_keys: List[str] = list(
            self.skills.get('task_specific_skills', {}).keys()
        )

        # 从 JSON 动态提取类别信息（名称 + 描述），不再硬编码
        self._category_info: Dict[str, Dict[str, str]] = self._build_category_info()

        # 分类 system prompt 模板：让模型根据用户问题选择任务类型
        self._classify_system_prompt = self._build_classify_prompt()

    # ------------------------------------------------------------------ #
    # Hot-reload support                                                   #
    # ------------------------------------------------------------------ #

    def _maybe_hot_reload(self):
        """Check if the underlying JSON file was externally modified and
        reload if so.  This is called at the start of :meth:`retrieve` when
        ``enable_hot_reload=True``.

        The check is O(1) — a single ``os.path.getmtime()`` stat call.
        Reloads happen at most once per actual file change, so the amortised
        overhead during training is negligible.
        """
        if not self._enable_hot_reload:
            return
        try:
            current_mtime = os.path.getmtime(self._skills_json_path)
        except OSError:
            return  # file temporarily unavailable (e.g. being written)

        if current_mtime <= self._last_mtime:
            return  # no change

        # File has been updated — reload
        print(f"[SkillsOnlyMemory] Detected skill bank update on disk, "
              f"reloading from {self._skills_json_path} ...")
        try:
            with open(self._skills_json_path, 'r') as f:
                content = f.read()
            if not content.strip():
                print(f"[SkillsOnlyMemory] WARNING: skill bank file is empty "
                      f"(likely being written), skipping reload")
                return
            self.skills = json.loads(content)
            self._last_mtime = current_mtime

            # Re-detect format (may change if a different JSON is swapped in)
            self.skill_format = self._detect_skill_format()

            # Ensure all skills have score fields after reload
            self._ensure_scores()

            # Invalidate embedding cache
            self._skill_embeddings_cache = None

            # Rebuild category info and classify prompt
            self._rebuild_category_and_classify_cache()

            self._log_skill_stats(self.retrieval_mode)

            # In embedding mode, eagerly recompute embeddings
            if self.retrieval_mode == "embedding":
                self._compute_skill_embeddings()

        except Exception as e:
            print(f"[SkillsOnlyMemory] WARNING: hot-reload failed: {e}, "
                  f"continuing with stale skill bank")

    # ------------------------------------------------------------------ #
    # Model-judge task classification (model_judge mode)                   #
    # ------------------------------------------------------------------ #

    def _build_category_info(self) -> Dict[str, Dict[str, str]]:
        """从 skill bank JSON 动态提取每个类别的可读名称和描述。

        对每个 task_specific_skills 的 key:
          - readable_name: 将 key 中的下划线替换为空格并首字母大写
          - description: 从该类别的 skills 中提取所有 title 和 when_to_apply
            拼接成一段描述，帮助模型理解这个类别处理什么样的任务

        这样当 vision_agent_skills.json 修改类别/技能后，代码自动适配，
        不需要额外维护硬编码的类别列表。

        Returns:
            字典，key 为类别 key，value 为 {readable_name, description}
        """
        category_info: Dict[str, Dict[str, str]] = {}
        task_specific = self.skills.get('task_specific_skills', {})

        for key, skills_list in task_specific.items():
            # 可读名称：下划线 → 空格，首字母大写
            readable_name = key.replace('_', ' ').title()

            # 自动生成描述：仅从该类别 skills 的 when_to_apply 中提炼适用场景
            # 不列出技能标题，只需要 Apply when 信息即可进行任务分类
            skill_contexts = []
            for skill in skills_list:
                when = skill.get('when_to_apply', '').strip()
                if when:
                    skill_contexts.append(when)

            # 描述 = 仅适用场景
            if skill_contexts:
                description = f"Apply when: {'; '.join(skill_contexts)}."
            else:
                description = readable_name

            category_info[key] = {
                'readable_name': readable_name,
                'description': description,
            }

        return category_info

    def _build_classify_prompt(self) -> str:
        """构建任务分类的 system prompt。

        完全基于 skill bank JSON 中的 task_specific_skills 类别动态生成，
        包括类别列表和分类指南。当 JSON 修改任务类别后，代码自动适配，
        无需额外维护硬编码的任务列表。

        要求模型将预测的任务类型放到 <task_type></task_type> 标签内，
        这样即使模型额外输出了思考过程，也能通过标签准确提取任务类型。
        """
        lines = [
            "You are a task type classifier for a vision agent system.",
            "Given a user's request, classify it into exactly ONE of the following task types.",
            "You MUST wrap your predicted task type key in <task_type></task_type> tags.",
            "For example: <task_type>text2single_image</task_type>",
            "",
            "## Task Types",
        ]

        # 从 _category_info 动态生成类别列表和描述
        for key in self._task_type_keys:
            info = self._category_info.get(key, {})
            readable = info.get('readable_name', key.replace('_', ' ').title())
            description = info.get('description', '')
            lines.append(f"- `{key}`: {readable}")
            if description:
                lines.append(f"  {description}")

        lines.extend([
            "",
            "## Rules",
            "- If unsure, pick the closest match based on the skill descriptions above.",
            "- You MUST output the task type key wrapped in <task_type></task_type> tags.",
        ])
        return "\n".join(lines)

    def get_classify_messages(self, task_description: str) -> List[Dict[str, str]]:
        """构建分类阶段的 messages（供外部调用模型使用）。

        Args:
            task_description: 用户的原始任务描述。

        Returns:
            适合传入 chat completion API 的 messages 列表。
        """
        return [
            {"role": "system", "content": self._classify_system_prompt},
            {"role": "user", "content": task_description},
        ]

    def parse_task_type(self, model_response: str) -> Optional[str]:
        """解析模型的分类结果，提取 task_type key。

        解析优先级：
        1. 从 <task_type>...</task_type> 标签中提取（最可靠）
        2. 直接精确匹配（模型只输出了 key）
        3. 反引号格式匹配（如 `text2image`）
        4. 模糊匹配（从整个响应文本中查找已知 key）

        如果所有方式都匹配不到，返回 None。调用方收到 None 时
        不应注入 task skill，避免使用与用户问题不一致的 skill。

        Args:
            model_response: 模型返回的原始文本。

        Returns:
            匹配到的 task_type key，或 None（未匹配到）。
        """
        import re

        if not model_response:
            print("[SkillsOnlyMemory] WARNING: empty classification response, "
                  "skipping task skill injection")
            return None

        # 优先级1：从 <task_type>...</task_type> 标签提取
        tag_match = re.search(r'<task_type>\s*(\S+?)\s*</task_type>', model_response)
        if tag_match:
            tag_content = tag_match.group(1).strip().strip('`').strip()
            if tag_content in self._task_type_keys:
                return tag_content
            # 标签内容不在候选列表中，尝试模糊匹配
            tag_lower = tag_content.lower()
            for key in self._task_type_keys:
                if key in tag_lower:
                    return key

        # 优先级2：直接精确匹配（模型只输出了 key 或 `key`）
        response = model_response.strip().strip('`').strip()
        if response in self._task_type_keys:
            return response

        # 优先级3：模糊匹配 — 在整个响应文本中查找任何已知的 task_type key
        response_lower = response.lower()
        for key in self._task_type_keys:
            if key in response_lower:
                return key

        # 所有方式都匹配不到，返回 None（不使用 task skill）
        print(f"[SkillsOnlyMemory] WARNING: could not parse task type from "
              f"model response: '{model_response}', skipping task skill injection")
        return None

    # ------------------------------------------------------------------ #
    # Task-type detection (template mode fallback only)                    #
    # ------------------------------------------------------------------ #

    def _detect_task_type(self, task_description: str) -> str:
        """（仅 template 模式使用）根据关键词推断任务类型。
        
        注意：此方法仅在 retrieval_mode="template" 时调用，作为降级方案。
        推荐使用 model_judge 模式，由模型自身分类任务类型。
        """
        task_specific = self.skills.get('task_specific_skills', {})
        goal = task_description.lower()

        # Vision agent 任务类型关键词映射（与 reflect_v9.md 6 类任务对齐）
        # 注意：匹配顺序有先后 — 更具体的类型放前面，避免被更宽泛的类型抢先匹配
        type_keywords = {
            # 多图合成/编辑 → 多张参考图合成为 1 张（最具体，优先匹配）
            'multi_image_composition': [
                '合成', '合并', '融合', '拼合', '多图合成', '把image', '把图',
                'compose', 'composite', 'combine', 'merge', 'blend',
                'image 1', 'image 2', 'image1', 'image2',
            ],
            # 单图生多图 → 1 张参考图生成多张
            'image2multi_image': [
                '同一角色', '不同场景', '同一人物', '多个场景', '角色在',
                'same character', 'different scene', 'multiple scene',
                'same person in', 'same subject in',
            ],
            # 文生多图 → 纯文本生成多张图片
            'text2multi_image': [
                '漫画', '绘本', '连环画', '分镜', '多张', '多幅', '多页',
                '格漫画', '页绘本', 'comic', 'storyboard', 'picture book',
                'multiple image', 'multi-panel', 'multi panel',
                'series of', 'set of image', 'batch',
            ],
            # 单图编辑 → 基于 1 张参考图编辑
            'single_image_editing': [
                '编辑', '修改', '调整', '替换', '移除', '添加', '变成', '改为',
                'edit', 'modify', 'replace', 'remove', 'add to', 'change',
                'adjust', 'turn into', 'transform',
            ],
            # 物理规律视觉 → 生成符合物理规律的内容
            'physics_visual': [
                '物理', '重力', '流体', '倒水', '溅水', '反射', '折射', '烟雾',
                '火焰', '碰撞', '弹跳', '摔碎', '爆炸', '真实效果',
                'physics', 'gravity', 'fluid', 'pour', 'splash', 'reflection',
                'refraction', 'smoke', 'fire', 'collision', 'bounce', 'shatter',
                'realistic effect', 'physical',
            ],
            # 文生单图 → 纯文本生成单张图片（最宽泛，放最后）
            # 注意：key 必须与 skill bank JSON 中 task_specific_skills 的 key 一致
            'text2single_image': [
                '生成', '画', '创建图', '文生图', 'generate', 'create', 'draw',
                'text to image', 'text2image', 't2i',
            ],
        }

        for task_type, keywords in type_keywords.items():
            if task_type in task_specific:  # 只匹配 skill bank 中存在的类型
                if any(kw in goal for kw in keywords):
                    return task_type

        # Fallback: skill bank 中的第一个类型，或 'unknown'
        return next(iter(task_specific), 'unknown')

    # ------------------------------------------------------------------ #
    # Embedding helpers                                                    #
    # ------------------------------------------------------------------ #

    def _get_embedding_model(self):
        """Lazy-load the SentenceTransformer model (thread-safe for single process)."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for embedding retrieval. "
                    "Install with: pip install sentence-transformers"
                )
            print(f"[SkillsOnlyMemory] Loading embedding model: {self.embedding_model_path}")
            self._embedding_model = SentenceTransformer(self.embedding_model_path)
            print("[SkillsOnlyMemory] Embedding model ready.")
        return self._embedding_model

    @staticmethod
    def _skill_to_text(skill: Dict[str, Any]) -> str:
        """Concatenate the skill fields most useful for semantic matching.

        Supports three formats:
          - **tag-based format** (``tags`` dict with guidance per tag)
          - **naive format** (``skills`` single string field)
          - **legacy format** (``principle`` string)
        """
        parts = []
        title = skill.get('title', '').strip()
        if title:
            parts.append(title)

        # Tag-based format: tags dict
        tags = skill.get('tags')
        if isinstance(tags, dict) and tags:
            for _tag_name, guidance in tags.items():
                val = str(guidance).strip()
                if val:
                    parts.append(val)
        elif skill.get('skills') and isinstance(skill['skills'], str):
            # Naive format: single skills string
            val = skill['skills'].strip()
            if val:
                parts.append(val)
        else:
            # Legacy format: principle
            principle = skill.get('principle', '').strip()
            if principle:
                parts.append(principle)

        when = skill.get('when_to_apply', '').strip()
        if when:
            parts.append(when)
        return ". ".join(parts)

    def _compute_skill_embeddings(self) -> Dict:
        """
        Pre-compute and cache normalised embeddings for every skill.

        The cache holds:
          ``items``      – flat list of ``(kind, task_type, skill_dict)``
          ``embeddings`` – numpy array of shape ``(n_skills, dim)``
          ``n_general``  – how many of the first rows correspond to general skills
        """
        if self._skill_embeddings_cache is not None:
            return self._skill_embeddings_cache

        import numpy as np

        general_items = [
            ('general', None, s)
            for s in self.skills.get('general_skills', [])
        ]
        task_items = [
            ('task_specific', task_type, s)
            for task_type, skills in self.skills.get('task_specific_skills', {}).items()
            for s in skills
        ]
        all_items = general_items + task_items
        texts = [self._skill_to_text(item[2]) for item in all_items]

        model = self._get_embedding_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        self._skill_embeddings_cache = {
            'items': all_items,
            'embeddings': embeddings,
            'n_general': len(general_items),
        }
        print(
            f"[SkillsOnlyMemory] Cached embeddings for {len(all_items)} skills "
            f"({len(general_items)} general + {len(task_items)} task-specific)"
        )
        return self._skill_embeddings_cache

    def _embedding_retrieve(
        self,
        task_description: str,
        top_k_general: int,
        top_k_task_specific: int,
    ):
        """
        Retrieve the most relevant general and task-specific skills using
        cosine similarity between the task description and all cached skill
        embeddings.

        Args:
            task_description:   Free-form task goal string.
            top_k_general:      Number of general skills to return.
            top_k_task_specific: Number of task-specific skills to return
                                 (searched across **all** categories).

        Returns:
            Tuple of (general_skills, task_specific_skills).
        """
        import numpy as np

        cache = self._compute_skill_embeddings()
        model = self._get_embedding_model()

        query_emb = model.encode(
            [task_description],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]  # shape: (dim,)

        sims = cache['embeddings'] @ query_emb  # cosine similarity, shape: (n,)

        n_general = cache['n_general']
        general_sims = sims[:n_general]
        task_sims = sims[n_general:]

        # Top-k general skills
        general_idx = np.argsort(general_sims)[::-1][:top_k_general]
        general_skills = [cache['items'][int(i)][2] for i in general_idx]

        # Top-k task-specific skills (cross-category search)
        task_idx = np.argsort(task_sims)[::-1][:top_k_task_specific]
        task_skills = [cache['items'][n_general + int(i)][2] for i in task_idx]

        return general_skills, task_skills

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        task_description: str,
        top_k: int = 6,
        classify_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Retrieve skills for a given task description.

        Args:
            task_description: Current task goal string.
            top_k:            Number of *general* skills to include.
                              In embedding mode this also serves as the
                              default for task-specific skills when
                              ``task_specific_top_k`` is not set.
            classify_fn:      **Required for ``model_judge`` mode.**
                              A callable that takes a list of messages
                              (``[{role, content}, ...]``) and returns
                              the model's text response (a task type key).
                              This allows the caller to provide the model's
                              own inference function (SGLang engine for
                              training, same model's API for inference, etc.).
                              No extra model is needed — classification uses
                              the model itself.

        Returns:
            Dictionary with keys:
              - ``general_skills``       – list of skill dicts
              - ``task_specific_skills`` – list of skill dicts
              - ``task_specific_skills_by_category`` – dict (all_in_prompt mode only)
              - ``mistakes_to_avoid``    – list of common-mistake dicts
              - ``task_type``            – detected task type string
              - ``task_specific_examples`` – always ``[]`` (reserved)
              - ``retrieval_mode``       – which mode was used
        """
        # Hot-reload: check if the skill bank JSON was externally updated
        self._maybe_hot_reload()

        common_mistakes = self.skills.get('common_mistakes', [])[:5]

        # ----------------------------------------------------------------
        # model_judge mode: two-stage — classify first (using model itself), then retrieve
        # ----------------------------------------------------------------
        if self.retrieval_mode == "model_judge":
            if classify_fn is None:
                raise ValueError(
                    "model_judge mode requires a classify_fn callback. "
                    "Pass a callable that takes messages and returns model response text. "
                    "Classification uses the model itself, no extra model needed."
                )

            # Stage 1: 模型分类 — 用分类 prompt + 用户问题，让模型输出 task_type
            classify_messages = self.get_classify_messages(task_description)
            raw_response = classify_fn(classify_messages)
            task_type = self.parse_task_type(raw_response)

            # Stage 2: 根据 task_type 检索对应类别的 skills
            all_general = self.skills.get('general_skills', [])
            dynamic_skills = [s for s in all_general if s.get('skill_id', '').startswith('dyn_')]
            static_skills = [s for s in all_general if not s.get('skill_id', '').startswith('dyn_')]
            n_static = max(0, top_k - len(dynamic_skills))
            general_skills = dynamic_skills + static_skills[:n_static]

            # 如果分类失败（task_type 为 None），不注入 task skill，
            # 避免使用与用户问题不一致的 task skill
            if task_type is None:
                result = {
                    'general_skills': general_skills,
                    'task_specific_skills': [],
                    'mistakes_to_avoid': common_mistakes,
                    'task_type': 'unknown',
                    'task_specific_examples': [],
                    'retrieval_mode': 'model_judge',
                    'classify_raw_response': raw_response,
                    'classify_failed': True,  # 标记分类失败
                }
                if self.skill_format == "tool_skills":
                    result['tool_skills'] = self.skills.get('tool_skills', [])
                return result

            all_task_skills = self.skills.get('task_specific_skills', {}).get(task_type, [])
            if self.task_specific_top_k is not None:
                task_skills = all_task_skills[:self.task_specific_top_k]
            else:
                task_skills = all_task_skills

            result = {
                'general_skills': general_skills,
                'task_specific_skills': task_skills,
                'mistakes_to_avoid': common_mistakes,
                'task_type': task_type,
                'task_specific_examples': [],
                'retrieval_mode': 'model_judge',
                'classify_raw_response': raw_response,  # 保留原始分类响应用于调试
            }
            # Include tool_skills if present (tool_skills format)
            if self.skill_format == "tool_skills":
                result['tool_skills'] = self.skills.get('tool_skills', [])
            return result

        # ----------------------------------------------------------------
        # all_in_prompt mode: no task type detection, return ALL skills
        # grouped by category for the model to self-select
        # ----------------------------------------------------------------
        if self.retrieval_mode == "all_in_prompt":
            all_general = self.skills.get('general_skills', [])
            dynamic_skills = [s for s in all_general if s.get('skill_id', '').startswith('dyn_')]
            static_skills = [s for s in all_general if not s.get('skill_id', '').startswith('dyn_')]
            n_static = max(0, top_k - len(dynamic_skills))
            general_skills = dynamic_skills + static_skills[:n_static]

            # All task_specific_skills, grouped by category (dict structure)
            all_task_specific = self.skills.get('task_specific_skills', {})

            result = {
                'general_skills': general_skills,
                'task_specific_skills_by_category': all_task_specific,
                'task_specific_skills': [],  # compat with old interface
                'mistakes_to_avoid': common_mistakes,
                'task_type': 'all',
                'task_specific_examples': [],
                'retrieval_mode': 'all_in_prompt',
            }
            # Include tool_skills if present (tool_skills format)
            if self.skill_format == "tool_skills":
                result['tool_skills'] = self.skills.get('tool_skills', [])
            return result

        # ----------------------------------------------------------------
        # Embedding mode: semantic ranking of all skills
        # ----------------------------------------------------------------
        if self.retrieval_mode == "embedding":
            ts_top_k = self.task_specific_top_k if self.task_specific_top_k is not None else top_k
            general_skills, task_skills = self._embedding_retrieve(
                task_description=task_description,
                top_k_general=top_k,
                top_k_task_specific=ts_top_k,
            )
            # Still detect task type for bookkeeping / formatting labels
            task_type = self._detect_task_type(task_description)
            result = {
                'general_skills': general_skills,
                'task_specific_skills': task_skills,
                'mistakes_to_avoid': common_mistakes,
                'task_type': task_type,
                'task_specific_examples': [],
                'retrieval_mode': 'embedding',
            }
            if self.skill_format == "tool_skills":
                result['tool_skills'] = self.skills.get('tool_skills', [])
            return result

        # ----------------------------------------------------------------
        # Template mode: keyword detection + return (sub)set of category skills
        # ----------------------------------------------------------------
        task_type = self._detect_task_type(task_description)

        # Dynamic skills (dyn_NNN) are appended to the *end* of general_skills,
        # so a naive [:top_k] slice would silently drop all of them once the
        # static skill bank is larger than top_k.  Fix: always include every
        # dynamic skill, then fill the remaining budget with static skills.
        all_general = self.skills.get('general_skills', [])
        dynamic_skills = [s for s in all_general if s.get('skill_id', '').startswith('dyn_')]
        static_skills = [s for s in all_general if not s.get('skill_id', '').startswith('dyn_')]
        n_static = max(0, top_k - len(dynamic_skills))
        general_skills = dynamic_skills + static_skills[:n_static]

        all_task_skills = self.skills.get('task_specific_skills', {}).get(task_type, [])

        if self.task_specific_top_k is not None:
            task_skills = all_task_skills[:self.task_specific_top_k]
        else:
            task_skills = all_task_skills  # original behaviour: return all

        result = {
            'general_skills': general_skills,
            'task_specific_skills': task_skills,
            'mistakes_to_avoid': common_mistakes,
            'task_type': task_type,
            'task_specific_examples': [],
            'retrieval_mode': 'template',
        }
        if self.skill_format == "tool_skills":
            result['tool_skills'] = self.skills.get('tool_skills', [])
        return result

    # -- Tag names in output order (matches reflect_v9.md) --
    _TAG_ORDER = ['plan', 'think', 'tool_call', 'reflection', 'answer']
    _TAG_DISPLAY = {
        'plan':       '<plan>',
        'think':      '<think>',
        'tool_call':  '<tool_call>',
        'reflection': '<reflection>',
        'answer':     '<answer>',
    }

    def format_for_prompt(self, retrieved_memories: Dict[str, Any]) -> str:
        """Format retrieved skills into a block for prompt injection.

        The output format depends on ``self.skill_format``:

        * ``"tags"`` / ``"tool_skills"`` — organised by the five tags used in
          ``reflect_v9.md``.  If ``"tool_skills"``, an extra section for
          per-tool skills is appended.
        * ``"naive"`` — a flat list of skills (each with a single ``skills``
          string), grouped into General / Task-Specific / Mistakes sections.

        Supports legacy ``principle`` / ``when_to_apply`` format as fallback.

        Args:
            retrieved_memories: Dict returned by :meth:`retrieve`.

        Returns:
            Formatted string to append to the system prompt.
        """
        if self.skill_format == "naive":
            return self._format_naive(retrieved_memories)
        else:
            # "tags" and "tool_skills" share the tag-based formatting
            return self._format_tags(retrieved_memories)

    def _format_naive(self, retrieved_memories: Dict[str, Any]) -> str:
        """Format skills in naive mode (single `skills` string per skill)."""
        sections: List[str] = []
        mode = retrieved_memories.get('retrieval_mode', 'template')

        # General skills
        general_skills = retrieved_memories.get('general_skills', [])
        if general_skills:
            lines = ["### 通用技能指导"]
            for skill in general_skills:
                title = skill.get('title', '')
                content = skill.get('skills', '') or skill.get('principle', '')
                when = skill.get('when_to_apply', '')
                if content:
                    lines.append(f"- **{title}**：{content}")
                    if when:
                        lines.append(f"  _适用时机：{when}_")
            sections.append("\n".join(lines))

        # Task-specific skills
        if mode == "all_in_prompt":
            by_category = retrieved_memories.get(
                'task_specific_skills_by_category', {}
            )
            if by_category:
                lines = ["### 任务特定技能指导",
                         "_选择与当前任务类型匹配的技能:_"]
                for category, skills in by_category.items():
                    cat_info = self._category_info.get(category, {})
                    cat_name = cat_info.get('readable_name',
                                           category.replace('_', ' ').title())
                    lines.append(f"\n#### {cat_name}")
                    for skill in skills:
                        title = skill.get('title', '')
                        content = skill.get('skills', '') or skill.get('principle', '')
                        when = skill.get('when_to_apply', '')
                        if content:
                            lines.append(f"- **{title}**：{content}")
                            if when:
                                lines.append(f"  _适用时机：{when}_")
                sections.append("\n".join(lines))
        else:
            task_skills = retrieved_memories.get('task_specific_skills', [])
            if task_skills:
                task_type = retrieved_memories.get('task_type', 'unknown')
                cat_info = self._category_info.get(task_type, {})
                task_name = cat_info.get('readable_name',
                                        task_type.replace('_', ' ').title())
                lines = [f"### {task_name} 技能指导"]
                for skill in task_skills:
                    title = skill.get('title', '')
                    content = skill.get('skills', '') or skill.get('principle', '')
                    when = skill.get('when_to_apply', '')
                    if content:
                        lines.append(f"- **{title}**：{content}")
                        if when:
                            lines.append(f"  _适用时机：{when}_")
                sections.append("\n".join(lines))

        # Common mistakes
        mistakes = retrieved_memories.get('mistakes_to_avoid', [])
        if mistakes:
            lines = ["### 常见错误"]
            for m in mistakes:
                desc = m.get('description', '')
                fix = m.get('how_to_avoid', '')
                if desc:
                    lines.append(f"- **避免**：{desc}")
                    if fix:
                        lines.append(f"  **正确做法**：{fix}")
            sections.append("\n".join(lines))

        return ("\n\n".join(sections)
                if sections
                else "No relevant skills found for this task.")

    def _format_tags(self, retrieved_memories: Dict[str, Any]) -> str:
        """Format skills in tags mode (per-tag guidance) and tool_skills mode."""
        # Collect all skills into one flat list for tag-based formatting
        all_skills: List[Dict] = []

        general_skills = retrieved_memories.get('general_skills', [])
        all_skills.extend(general_skills)

        mode = retrieved_memories.get('retrieval_mode', 'template')
        task_type = retrieved_memories.get('task_type', 'unknown')

        if mode == "all_in_prompt":
            by_category = retrieved_memories.get(
                'task_specific_skills_by_category', {}
            )
            for _cat, skills in by_category.items():
                all_skills.extend(skills)
        else:
            task_skills = retrieved_memories.get('task_specific_skills', [])
            all_skills.extend(task_skills)

        mistakes = retrieved_memories.get('mistakes_to_avoid', [])

        # ---- Separate new-format (tags) vs legacy (principle) skills ----
        tag_skills: List[Dict] = []
        legacy_skills: List[Dict] = []
        for skill in all_skills:
            if skill.get('tags'):
                tag_skills.append(skill)
            else:
                legacy_skills.append(skill)

        sections: List[str] = []

        # ---- Tag-based output (new format) ----
        if tag_skills or mistakes:
            for tag_name in self._TAG_ORDER:
                entries: List[str] = []
                for skill in tag_skills:
                    guidance = skill.get('tags', {}).get(tag_name)
                    if guidance:
                        title = skill.get('title', '')
                        when = skill.get('when_to_apply', '')
                        entry = f"- **{title}**：{guidance}"
                        if when:
                            entry += f"\n  _适用时机：{when}_"
                        entries.append(entry)

                # Mistakes also map to tags
                if tag_name in ('think', 'tool_call', 'reflection',
                                'plan', 'answer'):
                    for m in mistakes:
                        affected = m.get('tags_affected', [])
                        if tag_name in affected:
                            desc = m.get('description', '')
                            fix = m.get('how_to_avoid', '')
                            if desc:
                                entry = f"- **避免**：{desc}"
                                if fix:
                                    entry += f"\n  **正确做法**：{fix}"
                                entries.append(entry)

                if entries:
                    tag_display = self._TAG_DISPLAY.get(tag_name, tag_name)
                    header = f"### {tag_display}标签技能指导"
                    sections.append(header + "\n" + "\n".join(entries))

        # ---- tool_skills section (only for tool_skills format) ----
        if self.skill_format == "tool_skills":
            tool_skills_section = self._format_tool_skills(
                retrieved_memories.get('tool_skills', [])
            )
            if tool_skills_section:
                sections.append(tool_skills_section)

        # ---- Legacy format fallback ----
        if legacy_skills:
            lines = ["### 通用技能原则"]
            for skill in legacy_skills:
                title = skill.get('title', '')
                principle = skill.get('principle', '')
                when = skill.get('when_to_apply', '')
                lines.append(f"- **{title}**：{principle}")
                if when:
                    lines.append(f"  _适用时机：{when}_")
            sections.append("\n".join(lines))

        # Legacy mistakes (without tags_affected)
        legacy_mistakes = [m for m in mistakes if not m.get('tags_affected')]
        if legacy_mistakes:
            lines = ["### 常见错误"]
            for m in legacy_mistakes:
                desc = m.get('description', '')
                fix = m.get('how_to_avoid', '')
                if desc:
                    lines.append(f"- **避免**：{desc}")
                    if fix:
                        lines.append(f"  **正确做法**：{fix}")
            sections.append("\n".join(lines))

        return ("\n\n".join(sections)
                if sections
                else "No relevant skills found for this task.")

    def _format_tool_skills(self, tool_skills: List[Dict]) -> str:
        """Format the tool_skills section for tool_skills format.

        Each tool has a name, description, and a list of skills (tag-based).
        Output is grouped by tool with per-tag guidance expanded.
        """
        if not tool_skills:
            return ""

        lines = ["### 工具使用技能"]
        for tool in tool_skills:
            tool_name = tool.get('tool_name', '')
            tool_desc = tool.get('description', '')
            lines.append(f"\n#### {tool_name}")
            if tool_desc:
                lines.append(f"_{tool_desc}_")

            for skill in tool.get('skills', []):
                title = skill.get('title', '')
                tags = skill.get('tags', {})
                if isinstance(tags, dict) and tags:
                    # Collect all tag guidance into one entry
                    guidance_parts = []
                    for tag_name in self._TAG_ORDER:
                        guidance = tags.get(tag_name)
                        if guidance:
                            tag_display = self._TAG_DISPLAY.get(tag_name, tag_name)
                            guidance_parts.append(f"[{tag_display}] {guidance}")
                    if guidance_parts:
                        lines.append(f"- **{title}**：")
                        for part in guidance_parts:
                            lines.append(f"  {part}")
                else:
                    # Fallback: skills string or principle
                    content = skill.get('skills', '') or skill.get('principle', '')
                    if content:
                        lines.append(f"- **{title}**：{content}")

        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Utility methods                                                      #
    # ------------------------------------------------------------------ #

    def __len__(self):
        tool_skills_count = sum(
            len(entry.get('skills', []))
            for entry in self.skills.get('tool_skills', [])
        )
        return (
            len(self.skills.get('general_skills', [])) +
            sum(len(v) for v in self.skills.get('task_specific_skills', {}).values()) +
            len(self.skills.get('common_mistakes', [])) +
            tool_skills_count
        )

    # ------------------------------------------------------------------ #
    # Dynamic update methods                                               #
    # ------------------------------------------------------------------ #

    def add_skills(self, new_skills: List[Dict], category: str = 'general') -> int:
        """
        Add new skills to the bank and invalidate the embedding cache.

        New skills without a ``score`` field will be assigned the default
        skill score.  After adding, :meth:`enforce_size_limit` is called
        automatically to evict low-scored skills if any layer exceeds its
        limit.

        Supports all four layers:

        Args:
            new_skills: List of skill dicts to add.
            category:   Target layer identifier:
                        - ``'general'`` → ``general_skills``
                        - ``'common_mistakes'`` → ``common_mistakes``
                        - ``'tool:<tool_name>'`` → ``tool_skills`` for given tool
                        - Any other string → ``task_specific_skills[category]``

        Returns:
            Number of skills actually added (duplicates are skipped).
        """
        added = 0
        existing_ids = self._get_all_skill_ids()

        for skill in new_skills:
            # For common_mistakes, the ID field is "mistake_id"
            if category == 'common_mistakes':
                skill_id = skill.get('mistake_id') or skill.get('skill_id')
            else:
                skill_id = skill.get('skill_id')

            if skill_id in existing_ids:
                print(f"[SkillsOnlyMemory] Skipping duplicate skill: {skill_id}")
                continue

            # Ensure the skill has a score field
            if 'score' not in skill:
                skill['score'] = self._default_skill_score

            if category == 'general':
                self.skills.setdefault('general_skills', []).append(skill)
            elif category == 'common_mistakes':
                self.skills.setdefault('common_mistakes', []).append(skill)
            elif category.startswith('tool:'):
                # Add to tool_skills for the specified tool
                tool_name = category[len('tool:'):]
                tool_skills_list = self.skills.setdefault('tool_skills', [])
                # Find existing tool entry or create new one
                tool_entry = None
                for entry in tool_skills_list:
                    if entry.get('tool_name') == tool_name:
                        tool_entry = entry
                        break
                if tool_entry is None:
                    tool_entry = {'tool_name': tool_name, 'description': '', 'skills': []}
                    tool_skills_list.append(tool_entry)
                tool_entry.setdefault('skills', []).append(skill)
            else:
                self.skills.setdefault('task_specific_skills', {}).setdefault(category, []).append(skill)
            added += 1
            print(f"[SkillsOnlyMemory] Added skill: {skill_id} - {skill.get('title', 'N/A')} "
                  f"→ {category} (score={skill.get('score', '?')})")

        if added > 0:
            # Invalidate embedding cache so it is recomputed on next retrieve
            self._skill_embeddings_cache = None
            # Enforce size limit — evict lowest-scored skills if over capacity
            self.enforce_size_limit()

        return added

    def remove_skill(self, skill_id: str) -> bool:
        """Remove a skill by ID and invalidate the embedding cache.

        Searches all four layers: general_skills, task_specific_skills,
        common_mistakes (matched by ``mistake_id`` or ``skill_id``), and
        tool_skills.
        """
        removed = False

        # --- general_skills ---
        original_len = len(self.skills.get('general_skills', []))
        self.skills['general_skills'] = [
            s for s in self.skills.get('general_skills', [])
            if s.get('skill_id') != skill_id
        ]
        if len(self.skills.get('general_skills', [])) < original_len:
            removed = True

        # --- task_specific_skills ---
        for task_type in self.skills.get('task_specific_skills', {}):
            original_len = len(self.skills['task_specific_skills'][task_type])
            self.skills['task_specific_skills'][task_type] = [
                s for s in self.skills['task_specific_skills'][task_type]
                if s.get('skill_id') != skill_id
            ]
            if len(self.skills['task_specific_skills'][task_type]) < original_len:
                removed = True

        # --- common_mistakes (uses mistake_id as primary key) ---
        original_len = len(self.skills.get('common_mistakes', []))
        self.skills['common_mistakes'] = [
            s for s in self.skills.get('common_mistakes', [])
            if s.get('mistake_id') != skill_id and s.get('skill_id') != skill_id
        ]
        if len(self.skills.get('common_mistakes', [])) < original_len:
            removed = True

        # --- tool_skills ---
        for tool_entry in self.skills.get('tool_skills', []):
            skills_list = tool_entry.get('skills', [])
            original_len = len(skills_list)
            tool_entry['skills'] = [
                s for s in skills_list
                if s.get('skill_id') != skill_id
            ]
            if len(tool_entry['skills']) < original_len:
                removed = True

        if removed:
            self._skill_embeddings_cache = None
            print(f"[SkillsOnlyMemory] Removed skill: {skill_id}")
        return removed

    def save_skills(self, path: str):
        """Persist the current skill bank to a JSON file.

        Uses atomic write (write to temp file + rename) to prevent readers
        from seeing an empty or partially-written file.
        """
        import tempfile
        parent_dir = os.path.dirname(path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        # Atomic write: write to a temp file in the same directory, then rename.
        # os.rename is atomic on POSIX when src and dst are on the same filesystem.
        fd, tmp_path = tempfile.mkstemp(
            dir=parent_dir, suffix='.tmp', prefix='.skills_'
        )
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(self.skills, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, path)  # atomic on POSIX
        except Exception:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        print(f"[SkillsOnlyMemory] Saved {len(self)} skills to {path}")

    def _get_all_skill_ids(self) -> set:
        """Collect all skill IDs across all layers for deduplication."""
        ids = set()
        for s in self.skills.get('general_skills', []):
            if s.get('skill_id'):
                ids.add(s['skill_id'])
        for task_skills in self.skills.get('task_specific_skills', {}).values():
            for s in task_skills:
                if s.get('skill_id'):
                    ids.add(s['skill_id'])
        for m in self.skills.get('common_mistakes', []):
            mid = m.get('mistake_id') or m.get('skill_id')
            if mid:
                ids.add(mid)
        for tool_entry in self.skills.get('tool_skills', []):
            for s in tool_entry.get('skills', []):
                if s.get('skill_id'):
                    ids.add(s['skill_id'])
        return ids

    def get_skill_count(self) -> Dict[str, int]:
        n_tool_skills = sum(
            len(t.get('skills', [])) for t in self.skills.get('tool_skills', [])
        )
        return {
            'general': len(self.skills.get('general_skills', [])),
            'task_specific': sum(len(v) for v in self.skills.get('task_specific_skills', {}).values()),
            'common_mistakes': len(self.skills.get('common_mistakes', [])),
            'tool_skills': n_tool_skills,
            'total': len(self),
        }
