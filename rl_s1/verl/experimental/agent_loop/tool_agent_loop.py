# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import copy
import json
import logging
import os
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.interactions.base import BaseInteraction
from verl.interactions.utils.interaction_registry import initialize_interactions_from_config
from verl.tools.schemas import ToolResponse
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class AgentState(Enum):
    PENDING = "pending"
    GENERATING = "generating"
    PROCESSING_TOOLS = "processing_tools"
    TERMINATED = "terminated"
    INTERACTING = "interacting"


class AgentData:
    """Encapsulates all state variables for the agent loop."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        image_data: Any,
        metrics: dict[str, Any],
        request_id: str,
        tools_kwargs: dict[str, Any],
        interaction: Optional[BaseInteraction] = None,
        interaction_kwargs: Optional[dict[str, Any]] = None,
    ):
        self.messages = messages
        self.image_data = image_data
        self.metrics = metrics
        self.request_id = request_id
        self.tools_kwargs = tools_kwargs
        self.interaction = interaction
        self.interaction_kwargs = interaction_kwargs or {}

        # State variables
        self.prompt_ids: list[int] = []
        self.response_ids: list[int] = []
        self.response_mask: list[int] = []
        self.response_logprobs: list[float] = []
        self.turn_scores: list[float] = []
        self.tool_rewards: list[float] = []
        self.user_turns = 0
        self.assistant_turns = 0

        # Temporary state for tool calls
        self.tool_calls: list[FunctionCall] = []


@register("tool_agent")
class ToolAgentLoop(AgentLoopBase):
    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        print("Performing class-level ToolAgentLoop initialization")

        # Initialize tools from config file
        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.max_user_turns = config.actor_rollout_ref.rollout.multi_turn.max_user_turns
        cls.max_assistant_turns = config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns
        cls.max_parallel_calls = config.actor_rollout_ref.rollout.multi_turn.max_parallel_calls
        cls.max_tool_response_length = config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length
        cls.tool_response_truncate_side = config.actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side
        tool_config_path = config.actor_rollout_ref.rollout.multi_turn.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        cls.tools = {tool.name: tool for tool in tool_list}
        cls.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]
        cls.tool_parser = ToolParser.get_tool_parser(config.actor_rollout_ref.rollout.multi_turn.format, cls.tokenizer)
        print(f"Initialized tools: {cls.tools}")

        cls.apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length
        cls.system_prompt = tokenizer.apply_chat_template(
            [{}], add_generation_prompt=False, tokenize=True, **cls.apply_chat_template_kwargs
        )
        # Initialize interactions from config file
        cls.interaction_config_file = config.actor_rollout_ref.rollout.multi_turn.interaction_config_path
        if cls.interaction_config_file:
            cls.interaction_map: dict[str, BaseInteraction] = cls._initialize_interactions(cls.interaction_config_file)

        # === SkillRL: initialize skill memory for skill augmentation ===
        cls.skill_memory = None
        cls._skill_top_k_general = 6
        skill_cfg = getattr(config.actor_rollout_ref.rollout, 'skill_augmentation', None)
        if skill_cfg is not None and getattr(skill_cfg, 'enable', False):
            skills_json_path = getattr(skill_cfg, 'skills_json_path', None)
            if skills_json_path and os.path.exists(skills_json_path):
                # Copy skill bank to working dir if configured
                working_dir = getattr(skill_cfg, 'working_skills_dir', None)
                if working_dir:
                    os.makedirs(working_dir, exist_ok=True)
                    working_path = os.path.join(
                        working_dir, os.path.basename(skills_json_path)
                    )
                    if not os.path.exists(working_path):
                        import shutil
                        shutil.copy2(skills_json_path, working_path)
                        print(f"[SkillRL-AgentLoop] Copied skill bank to working dir: "
                              f"{skills_json_path} -> {working_path}")
                    else:
                        print(f"[SkillRL-AgentLoop] Working skill bank already exists: "
                              f"{working_path}, reusing")
                    skills_json_path = working_path

                from verl.skills.skill_memory import SkillsOnlyMemory
                cls.skill_memory = SkillsOnlyMemory(
                    skills_json_path=skills_json_path,
                    retrieval_mode=getattr(skill_cfg, 'retrieval_mode', 'model_judge'),
                    embedding_model_path=getattr(skill_cfg, 'embedding_model_path', None),
                    task_specific_top_k=getattr(skill_cfg, 'top_k_task_specific', None),
                    max_general_skills=getattr(skill_cfg, 'max_general_skills', None),
                    max_task_specific_skills_per_type=getattr(skill_cfg, 'max_task_specific_skills_per_type', None),
                    max_common_mistakes=getattr(skill_cfg, 'max_common_mistakes', None),
                    max_tool_skills_per_tool=getattr(skill_cfg, 'max_tool_skills_per_tool', None),
                    default_skill_score=getattr(skill_cfg, 'default_skill_score', 1.0),
                )
                cls._skill_top_k_general = int(getattr(skill_cfg, 'top_k_general', 6) or 6)
                print(f"[SkillRL-AgentLoop] Skill augmentation enabled: {skills_json_path}")
            else:
                print(f"[SkillRL-AgentLoop] WARNING: Skill augmentation enabled but "
                      f"skills_json_path is invalid: {skills_json_path}")
        # === END SkillRL ===

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])

        # === SkillRL: inject skill block into system prompt ===
        if self.skill_memory is not None:
            messages = await self._inject_skill_block(messages)
        # === END SkillRL ===

        image_data = copy.deepcopy(kwargs.get("multi_modal_data", {}).get("image", None))
        metrics = {}
        request_id = uuid4().hex
        tools_kwargs = kwargs.get("tools_kwargs", {})

        # Initialize interaction if needed
        interaction = None
        interaction_kwargs = {}
        if self.interaction_config_file:
            interaction_kwargs = kwargs["extra_info"]["interaction_kwargs"]
            if "name" not in interaction_kwargs:
                raise ValueError("'name' key is required in interaction_kwargs")
            interaction_name = interaction_kwargs["name"]
            if interaction_name not in self.interaction_map:
                raise ValueError(
                    f"Interaction '{interaction_name}' not found in interaction_map. Available interactions: "
                    f"{list(self.interaction_map.keys())}"
                )
            interaction = self.interaction_map[interaction_name]
            await interaction.start_interaction(request_id, **interaction_kwargs)
        # Create AgentData instance to encapsulate all state
        agent_data = AgentData(
            messages=messages,
            image_data=image_data,
            metrics=metrics,
            request_id=request_id,
            tools_kwargs=tools_kwargs,
            interaction=interaction,
            interaction_kwargs=interaction_kwargs,
        )

        # State machine loop
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating_state(agent_data, sampling_params)
            elif state == AgentState.PROCESSING_TOOLS:
                state = await self._handle_processing_tools_state(agent_data)
            elif state == AgentState.INTERACTING:
                state = await self._handle_interacting_state(agent_data)
            else:
                logger.error(f"Invalid state: {state}")
                state = AgentState.TERMINATED

        # Finalize output
        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]
        multi_modal_data = {"image": agent_data.image_data} if agent_data.image_data is not None else {}
        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=agent_data.response_mask[: self.response_length],
            multi_modal_data=multi_modal_data,
            response_logprobs=agent_data.response_logprobs[: self.response_length]
            if agent_data.response_logprobs
            else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=agent_data.metrics,
            extra_fields={},
        )
        output.extra_fields.update({"turn_scores": agent_data.turn_scores, "tool_rewards": agent_data.tool_rewards})
        return output

    async def _classify_via_server(self, messages: list[dict[str, str]]) -> str:
        """Classify task type using the LLM server via server_manager.

        Used for model_judge mode stage 1: task type classification.
        Reuses the same model being trained, no external model needed.

        Args:
            messages: Classification prompt messages list
                      ``[{role:"system", content:...}, {role:"user", content:...}]``

        Returns:
            Model response text (should be a task_type key).
        """
        # Tokenize the classification messages.
        # IMPORTANT: Always use tokenizer (not processor) here because
        # classification messages are pure text (no images).  Qwen3-VL's
        # processor.apply_chat_template expects content to be a list of
        # typed dicts (e.g. [{"type":"text","text":"..."}]) and will raise
        # "string indices must be integers" when content is a plain string.
        input_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            ),
        )

        # Classification inference params: max_new_tokens set large enough to
        # accommodate the model's thinking process (<think>...</think>) + <task_type> tag.
        classify_params = {
            "max_new_tokens": 10000,
            "temperature": 0,      # greedy decoding for determinism
            "top_p": 1.0,
            "n": 1,
        }

        request_id = uuid4().hex
        output = await self.server_manager.generate(
            request_id=request_id,
            prompt_ids=input_ids,
            sampling_params=classify_params,
        )

        # Decode the output token ids to text
        text = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(output.token_ids, skip_special_tokens=True),
        )

        print(f"[SkillRL-AgentLoop] classify_via_server response ({len(output.token_ids)} tokens): "
              f"{text[:200]}{'...' if len(text) > 200 else ''}")
        return text.strip()

    async def _inject_skill_block(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Inject skill block into system prompt of messages.

        Mirrors the logic of SGLangRollout._inject_skill_block but adapted for
        the AgentLoop context where messages are dicts instead of raw_prompt arrays.

        Supports model_judge mode: uses the LLM server (via server_manager) for
        task type classification, then retrieves task-specific skills.
        """
        if self.skill_memory is None:
            return messages

        # Extract task_description from the first user message
        # (mirrors SGLangRollout._extract_task_description)
        task_description = ""
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    task_description = content
                elif isinstance(content, list):
                    task_description = " ".join(
                        item.get("text", "") for item in content
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                break

        if not task_description:
            print("[SkillRL-AgentLoop] No user message found, skipping skill injection")
            return messages

        # Build classify_fn for model_judge mode
        classify_fn = None
        _classify_error = None  # track classification error for logging
        if self.skill_memory.retrieval_mode == "model_judge":
            # Pre-classify asynchronously, then wrap the result as a sync callback
            # so that skill_memory.retrieve() can call classify_fn(messages) synchronously.
            classify_messages = self.skill_memory.get_classify_messages(task_description)
            try:
                raw_classify_response = await self._classify_via_server(classify_messages)
            except Exception as e:
                _classify_error = str(e)
                print(f"[SkillRL-AgentLoop] WARNING: model_judge classification failed: {e}, "
                      f"falling back to all_in_prompt mode")
                raw_classify_response = None

            if raw_classify_response is not None:
                # Wrap the pre-computed result as a sync callable
                classify_fn = lambda msgs: raw_classify_response
            else:
                # Classification failed, temporarily fall back to all_in_prompt
                original_mode = self.skill_memory.retrieval_mode
                self.skill_memory.retrieval_mode = "all_in_prompt"
                try:
                    retrieved = self.skill_memory.retrieve(
                        task_description=task_description,
                        top_k=self._skill_top_k_general,
                    )
                except Exception as e:
                    print(f"[SkillRL-AgentLoop] WARNING: Failed to retrieve skills: {e}")
                    return messages
                finally:
                    self.skill_memory.retrieval_mode = original_mode
                # Add error info so _format_and_inject can log the fallback reason
                retrieved['_classify_error'] = _classify_error
                retrieved['_original_mode'] = 'model_judge'
                return self._format_and_inject(messages, retrieved)

        # Retrieve relevant skills
        try:
            retrieved = self.skill_memory.retrieve(
                task_description=task_description,
                top_k=self._skill_top_k_general,
                classify_fn=classify_fn,
            )
        except Exception as e:
            print(f"[SkillRL-AgentLoop] WARNING: Failed to retrieve skills: {e}")
            return messages

        return self._format_and_inject(messages, retrieved)

    def _format_and_inject(
        self,
        messages: list[dict[str, Any]],
        retrieved: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Format skill block and inject into messages. Shared by all retrieval modes."""
        # Format skill block
        skill_block = self.skill_memory.format_for_prompt(retrieved)
        if not skill_block or skill_block == "No relevant skills found for this task.":
            return messages

        # Inject into the first system message, or prepend a new system message
        injected = False
        for i, msg in enumerate(messages):
            if msg.get("role") == "system":
                original_content = msg.get("content", "")
                messages[i] = {
                    **msg,
                    "content": f"{original_content}\n\n## Retrieved Skills\n{skill_block}"
                }
                injected = True
                break

        if not injected:
            messages.insert(0, {
                "role": "system",
                "content": f"## Retrieved Skills\n{skill_block}"
            })

        # === Detailed logging (matches sglang_rollout.py style) ===
        mode = retrieved.get('retrieval_mode', 'unknown')
        task_type = retrieved.get('task_type', 'unknown')
        general_skills = retrieved.get('general_skills', [])
        task_specific_skills = retrieved.get('task_specific_skills', [])
        mistakes = retrieved.get('mistakes_to_avoid', [])
        # Internal fields injected by _inject_skill_block for fallback logging
        _classify_error = retrieved.pop('_classify_error', None)
        _original_mode = retrieved.pop('_original_mode', None)

        print(f"\n{'='*80}")
        if _original_mode and _original_mode != mode:
            # Fallback from model_judge to all_in_prompt
            print(f"[SkillRL-AgentLoop Inject] mode={_original_mode}→{mode} (FALLBACK) | task_type={task_type}")
            if _classify_error:
                print(f"  ⚠ Classification error: {_classify_error}")
            print(f"  ⚠ model_judge classification FAILED, fell back to all_in_prompt mode")
        else:
            print(f"[SkillRL-AgentLoop Inject] mode={mode} | task_type={task_type}")

        # model_judge mode: print classification response details
        if retrieved.get('classify_raw_response'):
            raw_resp = retrieved['classify_raw_response']
            print(f"  classify_raw_response ({len(raw_resp)} chars):")
            # Print the full response for short ones, truncated for long ones
            if len(raw_resp) > 500:
                print(f"    {raw_resp[:500]}...")
            else:
                print(f"    {raw_resp}")
        if retrieved.get('classify_failed'):
            print(f"  ⚠ parse_task_type FAILED (could not extract task type from response), "
                  f"no task-specific skills injected")

        if general_skills:
            print(f"  General Skills ({len(general_skills)}):")
            for s in general_skills:
                sid = s.get('skill_id', 'N/A')
                title = s.get('title', 'N/A')
                score = s.get('score', 'N/A')
                print(f"    - [{sid}] {title}  (score={score})")

        # In all_in_prompt mode, task-specific skills are grouped by category
        if mode == 'all_in_prompt':
            by_category = retrieved.get('task_specific_skills_by_category', {})
            n_task_specific = sum(len(v) for v in by_category.values())
            if by_category:
                print(f"  Task-Specific Skills by category ({n_task_specific} total):")
                for cat, skills in by_category.items():
                    print(f"    [{cat}] ({len(skills)} skills):")
                    for s in skills:
                        sid = s.get('skill_id', 'N/A')
                        title = s.get('title', 'N/A')
                        score = s.get('score', 'N/A')
                        print(f"      - [{sid}] {title}  (score={score})")
            else:
                print(f"  Task-Specific Skills: (none)")
        else:
            if task_specific_skills:
                print(f"  Task-Specific Skills for '{task_type}' ({len(task_specific_skills)}):")
                for s in task_specific_skills:
                    sid = s.get('skill_id', 'N/A')
                    title = s.get('title', 'N/A')
                    score = s.get('score', 'N/A')
                    print(f"    - [{sid}] {title}  (score={score})")
            else:
                print(f"  Task-Specific Skills: (none)")

        if mistakes:
            print(f"  Mistakes to Avoid ({len(mistakes)}):")
            for m in mistakes:
                desc = m.get('description', 'N/A')
                print(f"    - {desc[:100]}")

        print(f"  Skill block length: {len(skill_block)} chars")
        print(f"{'='*80}\n")

        # Compact one-liner for grep/monitoring
        if mode == 'all_in_prompt':
            n_ts = n_task_specific
        else:
            n_ts = len(task_specific_skills)
        effective_mode = f"{_original_mode}→{mode}" if _original_mode and _original_mode != mode else mode
        print(
            f"[SkillRL-AgentLoop] "
            f"mode={effective_mode}, "
            f"task_type={task_type}, "
            f"general={len(general_skills)}, "
            f"task_specific={n_ts}, "
            f"mistakes={len(mistakes)}, "
            f"block_len={len(skill_block)}"
        )
        return messages

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Handle the pending state: prepare the prompt and start generation."""
        if self.processor is not None:
            raw_prompt = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    agent_data.messages,
                    tools=self.tool_schemas,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )
            model_inputs = self.processor(text=[raw_prompt], images=agent_data.image_data, return_tensors="pt")
            agent_data.prompt_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
        else:
            agent_data.prompt_ids = await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.apply_chat_template(
                    agent_data.messages,
                    tools=self.tool_schemas,
                    add_generation_prompt=True,
                    tokenize=True,
                    **self.apply_chat_template_kwargs,
                ),
            )
        return AgentState.GENERATING

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        """Handle the generating state: generate model response and check for tool calls."""
        add_messages: list[dict[str, Any]] = []

        with simple_timer("generate_sequences", agent_data.metrics):
            output = await self.server_manager.generate(
                request_id=agent_data.request_id,
                prompt_ids=agent_data.prompt_ids,
                sampling_params=sampling_params,
                image_data=agent_data.image_data,
            )

        agent_data.assistant_turns += 1
        agent_data.response_ids = output.token_ids
        agent_data.prompt_ids += agent_data.response_ids
        agent_data.response_mask += [1] * len(agent_data.response_ids)
        if output.log_probs:
            agent_data.response_logprobs += output.log_probs

        # Check termination conditions
        if not ignore_termination and len(agent_data.response_mask) >= self.response_length:
            return AgentState.TERMINATED
        if self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns:
            return AgentState.TERMINATED
        if self.max_user_turns and agent_data.user_turns >= self.max_user_turns:
            return AgentState.TERMINATED

        # Extract tool calls
        _, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids)

        # Handle interaction if needed
        if self.interaction_config_file:
            assistant_message = await self.loop.run_in_executor(
                None, lambda: self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True)
            )
            add_messages.append({"role": "assistant", "content": assistant_message})
            agent_data.messages.extend(add_messages)

        # Determine next state
        if agent_data.tool_calls:
            return AgentState.PROCESSING_TOOLS
        elif self.interaction_config_file:
            return AgentState.INTERACTING
        else:
            return AgentState.TERMINATED

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """Handle the processing tools state: execute tool calls and prepare tool responses."""
        add_messages: list[dict[str, Any]] = []
        new_images_this_turn: list[Any] = []  # Local variable instead of agent_data attribute

        tasks = []
        for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
            tasks.append(self._call_tool(tool_call, agent_data.tools_kwargs))

        with simple_timer("tool_calls", agent_data.metrics):
            responses = await asyncio.gather(*tasks)

        # Process tool responses and update multi_modal_data
        # Removed: agent_data.new_images_this_turn = []
        for tool_response, tool_reward, _ in responses:
            # Create message from tool response
            if tool_response.image or tool_response.video:
                # Multi-modal content with structured format
                if not getattr(self.processor, "image_processor", None):
                    raise ValueError(
                        "Multimedia data can only be processed by `processor`, but the processor is None. "
                        "This error is often caused if you are using a LLM model but your tool returns multimodal "
                        "data. Plase use a vlm as the base model."
                    )
                content = []
                if tool_response.image:
                    content.append({"type": "image"})
                if tool_response.video:
                    content.append({"type": "video"})
                if tool_response.text:
                    content.append({"type": "text", "text": tool_response.text})
                message = {"role": "tool", "content": content}
            else:
                # Text-only content
                message = {"role": "tool", "content": tool_response.text or ""}

            add_messages.append(message)
            agent_data.messages.extend(add_messages)

            # Handle image data
            if tool_response.image:
                # if agent_data.image_data is None:
                #     agent_data.image_data = []
                # elif not isinstance(agent_data.image_data, list):
                #     agent_data.image_data = [agent_data.image_data]

                # Add new image data
                if isinstance(tool_response.image, list):
                    # Ensure all elements in the list are valid image objects
                    for img in tool_response.image:
                        if img is not None:  # Add a check to ensure the image is not None
                            # agent_data.image_data.append(img)
                            new_images_this_turn.append(img)  # Using local variable
                else:
                    # Ensure the image is not None
                    if tool_response.image is not None:
                        # agent_data.image_data.append(tool_response.image)
                        new_images_this_turn.append(tool_response.image)  # Using local variable

            # Handle video data
            if tool_response.video:
                # Currently not supported, raise informative error
                logger.warning("Multimedia type 'video' is not currently supported. Only 'image' is supported.")
                raise NotImplementedError(
                    "Multimedia type 'video' is not currently supported. Only 'image' is supported."
                )

            if tool_reward is not None:
                agent_data.tool_rewards.append(tool_reward)

        # Update prompt with tool responses
        if self.processor is not None:
            raw_tool_response = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    add_messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )
            # Use only the new images from this turn for processing tool responses
            current_images = new_images_this_turn if new_images_this_turn else None  # Using local variable
            model_inputs = self.processor(text=[raw_tool_response], images=current_images, return_tensors="pt")
            response_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
        else:
            response_ids = await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.apply_chat_template(add_messages, add_generation_prompt=True, tokenize=True),
            )
        response_ids = response_ids[len(self.system_prompt) :]
        if len(agent_data.response_mask) + len(response_ids) >= self.response_length:
            return AgentState.TERMINATED

        # fix bug truncated bug
        if new_images_this_turn:
            if agent_data.image_data is None:
                agent_data.image_data = []
            elif not isinstance(agent_data.image_data, list):
                agent_data.image_data = [agent_data.image_data]
            for img in new_images_this_turn:
                agent_data.image_data.append(img)
        # Update prompt_ids and response_mask
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1
        return AgentState.GENERATING

    async def _handle_interacting_state(self, agent_data: AgentData) -> AgentState:
        """Handle the interacting state: get user input from interaction."""
        (
            should_terminate_sequence,
            interaction_responses,
            reward,
            metrics,
        ) = await agent_data.interaction.generate_response(
            agent_data.request_id, agent_data.messages, **agent_data.interaction_kwargs
        )
        agent_data.user_turns += 1

        add_messages: list[dict[str, Any]] = [{"role": "user", "content": interaction_responses}]
        agent_data.messages.extend(add_messages)

        if reward is not None:
            agent_data.turn_scores.append(reward)

        # Update prompt with user responses (similar to _handle_processing_tools_state)
        if self.processor is not None:
            raw_user_response = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    add_messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )
            model_inputs = self.processor(text=[raw_user_response], images=None, return_tensors="pt")
            response_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
        else:
            response_ids = await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.apply_chat_template(add_messages, add_generation_prompt=True, tokenize=True),
            )
        response_ids = response_ids[len(self.system_prompt) :]

        # Update prompt_ids and response_mask
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)

        # double check prompt
        # Check termination condition
        if should_terminate_sequence:
            return AgentState.TERMINATED
        else:
            return AgentState.GENERATING

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any]
    ) -> tuple[ToolResponse, float, dict]:
        """Call tool and return tool response."""
        tool, instance_id = None, None
        try:
            # TODO: append malformed tool_call to the prompt: invalid function name or arguments
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool = self.tools[tool_name]
            kwargs = tools_kwargs.get(tool_name, {})
            instance_id, _ = await tool.create(create_kwargs=kwargs.get("create_kwargs", {}))
            tool_execution_response, tool_reward, res = await tool.execute(instance_id, tool_args)
        except Exception as e:
            logger.warning(f"Error when executing tool: {e}")
            return (
                ToolResponse(
                    text=f"Error when executing tool: {e}",
                ),
                0.0,
                {},
            )
        finally:
            if tool and instance_id:
                await tool.release(instance_id)

        tool_response_text = tool_execution_response.text
        if tool_response_text and len(tool_response_text) > self.max_tool_response_length:
            if self.tool_response_truncate_side == "left":
                tool_response_text = tool_response_text[: self.max_tool_response_length] + "...(truncated)"
            elif self.tool_response_truncate_side == "right":
                tool_response_text = "(truncated)..." + tool_response_text[-self.max_tool_response_length :]
            else:
                length = self.max_tool_response_length // 2
                tool_response_text = tool_response_text[:length] + "...(truncated)..." + tool_response_text[-length:]

        # Create ToolResponse from tool execution result
        tool_response_kwargs = {"text": tool_response_text}

        # Add multimedia data if present
        for attr_name in ["image", "video"]:
            if hasattr(tool_execution_response, attr_name):
                attr_value = getattr(tool_execution_response, attr_name)
                if attr_value is not None:
                    tool_response_kwargs[attr_name] = attr_value

        return ToolResponse(**tool_response_kwargs), tool_reward, res

    @classmethod
    def _initialize_interactions(cls, interaction_config_file):
        """Initialize interactions from configuration.
        Returns:
            dict[str, BaseInteraction]: A dictionary mapping interaction names to interaction instances.
        """
        if interaction_config_file is None:
            return {}

        interaction_map = initialize_interactions_from_config(interaction_config_file)
        logger.info(f"Initialize interactions from configuration: interaction_map: {list(interaction_map.keys())}")
        return interaction_map
