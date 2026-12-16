# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

# TODO: move this file to verl.experimental.agent_loop after V1 is stable
"""TransferQueue adapter for AgentLoopManager and AgentLoopWorker"""

import asyncio
import logging
import os
from typing import Any

import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl.experimental.agent_loop import (
    AgentLoopManager,
    AgentLoopOutput,
    AgentLoopWorker,
    get_trajectory_info,
)
from verl.trainer.ppo.v1 import tq_schema
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

TQ_PIXEL_VALUES_DTYPE_ENV = "VERL_TQ_PIXEL_VALUES_DTYPE"
_TQ_PIXEL_VALUES_DEFAULT_DTYPE = "bfloat16"
_TQ_PIXEL_VALUES_KEYS = ("pixel_values", "pixel_values_videos")
_TQ_PIXEL_VALUES_DTYPE_ALIASES: dict[str, torch.dtype | None] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "none": None,
    "null": None,
    "keep": None,
    "original": None,
}


def parse_tq_pixel_values_dtype(dtype_spec: str | torch.dtype | None) -> torch.dtype | None:
    """Parse a TransferQueue pixel_values storage dtype specification.

    Returns a ``torch.dtype`` to cast floating-point pixel tensors to before TransferQueue
    storage, or ``None`` to keep the processor output dtype unchanged.
    """
    if dtype_spec is None:
        return None
    if isinstance(dtype_spec, torch.dtype):
        if not dtype_spec.is_floating_point:
            raise ValueError(f"TransferQueue pixel_values dtype must be floating-point, got {dtype_spec}")
        return dtype_spec
    if not isinstance(dtype_spec, str):
        raise ValueError(f"Unsupported tq_pixel_values_dtype type: {type(dtype_spec).__name__}")
    key = dtype_spec.strip().lower()
    if key.startswith("torch."):
        key = key.removeprefix("torch.")
    if key not in _TQ_PIXEL_VALUES_DTYPE_ALIASES:
        supported = ", ".join(sorted(_TQ_PIXEL_VALUES_DTYPE_ALIASES))
        raise ValueError(f"Unsupported tq_pixel_values_dtype={dtype_spec!r}; expected one of: {supported}")
    return _TQ_PIXEL_VALUES_DTYPE_ALIASES[key]


def resolve_tq_pixel_values_dtype(
    rollout_config: Any = None,
    *,
    env_var: str = TQ_PIXEL_VALUES_DTYPE_ENV,
) -> torch.dtype | None:
    """Resolve the TransferQueue pixel_values storage dtype from env override or rollout config.

    Precedence:
      1. ``VERL_TQ_PIXEL_VALUES_DTYPE`` environment variable (when set and non-empty).
      2. ``rollout_config.agent.tq_pixel_values_dtype`` (when present on the config).
      3. Default ``"bfloat16"``.
    """
    env_val = os.getenv(env_var)
    if env_val is not None and env_val.strip() != "":
        return parse_tq_pixel_values_dtype(env_val)

    agent_cfg = None
    if rollout_config is not None:
        agent_cfg = rollout_config.get("agent", None) if isinstance(rollout_config, dict) else getattr(
            rollout_config, "agent", None
        )
    if agent_cfg is not None:
        has_field = (
            "tq_pixel_values_dtype" in agent_cfg
            if hasattr(agent_cfg, "__contains__")
            else hasattr(agent_cfg, "tq_pixel_values_dtype")
        )
        if has_field:
            cfg_val = agent_cfg["tq_pixel_values_dtype"] if hasattr(agent_cfg, "__getitem__") else getattr(
                agent_cfg, "tq_pixel_values_dtype"
            )
            return parse_tq_pixel_values_dtype(cfg_val)

    return parse_tq_pixel_values_dtype(_TQ_PIXEL_VALUES_DEFAULT_DTYPE)


def cast_multi_modal_pixel_values(
    multi_modal_inputs: dict[str, Any],
    target_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """Cast floating-point ``pixel_values`` / ``pixel_values_videos`` tensors to ``target_dtype``.

    Non-pixel keys (e.g. ``image_grid_thw``, ``video_grid_thw``, ``images_seqlens``) and
    non-floating-point tensors are left untouched.
    """
    if not multi_modal_inputs or target_dtype is None:
        return multi_modal_inputs

    result = dict(multi_modal_inputs)
    for key in _TQ_PIXEL_VALUES_KEYS:
        val = result.get(key)
        if isinstance(val, torch.Tensor) and val.is_floating_point() and val.dtype != target_dtype:
            result[key] = val.to(dtype=target_dtype)
    return result


def apply_greedy_sampling_params(params: dict[str, Any]) -> None:
    # Greedy REMAX baselines are used for their rewards, not score-centering training heads.
    params.pop("topk_log_probs", None)
    params["top_p"] = 1.0
    params["top_k"] = -1
    params["temperature"] = 0


async def _settle_session_tasks(tasks: list[asyncio.Task[Any]]) -> list[BaseException]:
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [result for result in results if isinstance(result, BaseException)]


@ray.remote
class AgentLoopWorkerTQ(AgentLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn agent loop for each sample in the batch without waiting for the results."""
        validate = batch["validate"] if "validate" in batch else False
        batch.pop("validate", None)
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )
        # the trainer never consumes the sampler head on validation rollouts
        if config.topk_log_probs and not validate:
            sampling_params["topk_log_probs"] = config.topk_log_probs

        # override sampling params for validation
        if validate:
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["top_k"] = config.val_kwargs.top_k
            sampling_params["temperature"] = config.val_kwargs.temperature

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch:
            default_agent_loop = config.agent.default_agent_loop
            batch["agent_name"] = NonTensorData(default_agent_loop)

        trajectory_info = await get_trajectory_info(batch["global_steps"], batch["index"], validate)

        # create background tasks for each sample in the batch
        for i in range(len(batch)):
            # TODO(wuxibin): add trace support
            trace_this_sample = False
            prompt = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    prompt[k] = v[i]
                elif isinstance(v, NonTensorStack):
                    prompt[k] = v[i].data
                elif isinstance(v, NonTensorData):
                    prompt[k] = v.data
                else:
                    logger.exception(f"Unsupported type {type(v)} for key {k}")

            # “fire-and-forget” background tasks
            task = asyncio.create_task(
                self._run_prompt(prompt, sampling_params, trajectory=trajectory_info[i], trace=trace_this_sample)
            )
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    async def _run_session(
        self,
        *,
        uid: str,
        session_id: int,
        partition_id: str,
        sampling_params: dict,
        trajectory: dict,
        trace: bool,
        prompt: dict,
    ) -> None:
        key = tq_schema.session_key(uid, session_id)
        await tq.async_kv_put(
            key=key,
            partition_id=partition_id,
            tag=tq_schema.session_tag(tq_schema.SESSION_RUNNING, session_id),
        )
        try:
            await self._run_agent_loop(
                sampling_params,
                trajectory=trajectory,
                trace=trace,
                session_id=session_id,
                **prompt,
            )
        except Exception:
            await tq.async_kv_put(
                key=key,
                partition_id=partition_id,
                tag=tq_schema.session_tag(tq_schema.SESSION_FAILURE, session_id),
            )
            raise
        else:
            # Publish session completion only after all of its trajectory writes have finished.
            await tq.async_kv_put(
                key=key,
                partition_id=partition_id,
                tag=tq_schema.session_tag(tq_schema.SESSION_FINISHED, session_id),
            )

    async def _run_prompt(self, prompt: dict, sampling_params: dict, trajectory: dict, trace: bool = False) -> None:
        """Spawn multiple agent loops in parallel according to rollout.n or rollout.val_kwargs.n."""
        uid, partition_id = prompt["uid"], "train" if not trajectory["validate"] else "val"
        await tq.async_kv_put(
            key=uid, partition_id=partition_id, tag=tq_schema.prompt_status_tag(tq_schema.PROMPT_RUNNING)
        )
        tasks = []
        try:
            # NOTE: user can dynamically adjust n for each sample here, e.g according to task difficulty.
            config = self.config.actor_rollout_ref.rollout
            n = prompt.pop("__rollout_n__", config.n if not trajectory["validate"] else config.val_kwargs.n)
            do_sample = prompt.pop("__do_sample__", True)

            run_sampling_params = dict(sampling_params)
            if not trajectory["validate"] and not do_sample:
                apply_greedy_sampling_params(run_sampling_params)

            tasks = []
            for i in range(n):
                task = asyncio.create_task(
                    self._run_session(
                        uid=uid,
                        session_id=i,
                        partition_id=partition_id,
                        sampling_params=run_sampling_params,
                        trajectory=trajectory,
                        trace=trace,
                        prompt=prompt,
                    )
                )
                tasks.append(task)

            # Publish a terminal status only after every session settles, so no sibling can write after
            # the dataloader clears a failed group.
            session_errors = await _settle_session_tasks(tasks)
            if session_errors:
                for error in session_errors:
                    logger.error(
                        f"Error in _run_prompt for uid={uid}",
                        exc_info=(type(error), error, error.__traceback__),
                    )
                status = tq_schema.PROMPT_FAILURE
            else:
                status = tq_schema.PROMPT_FINISHED
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag=tq_schema.prompt_status_tag(status))
        except Exception as e:
            logger.exception(f"Error in _run_prompt: {e}")
            if tasks:
                await _settle_session_tasks(tasks)
            await tq.async_kv_put(
                key=uid, partition_id=partition_id, tag=tq_schema.prompt_status_tag(tq_schema.PROMPT_FAILURE)
            )

    async def _agent_loop_postprocess(
        self, output: AgentLoopOutput | list[AgentLoopOutput], validate, **kwargs
    ) -> None:
        """Put agent loop outputs into TransferQueue."""
        uid, session_id = kwargs["uid"], kwargs["session_id"]
        outputs = output if isinstance(output, list) else [output]
        if not outputs:
            logger.warning(f"Empty output for prompt {uid}_{session_id}")
            return

        await self._compute_score(outputs, kwargs=kwargs)

        final_output = outputs[-1]
        # TODO: Support output:list[AgentLoopOutput]
        await self._compute_teacher_logprobs(
            final_output,
            prompt_ids=final_output.prompt_ids,
            response_ids=final_output.response_ids,
            validate=validate,
            sample_kwargs=kwargs,
        )

        if final_output.reward_score is not None:
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]

        # Resolve TransferQueue pixel_values storage dtype once per postprocess call.
        rollout_cfg = getattr(self, "rollout_config", None)
        if rollout_cfg is None:
            actor_rollout_ref = getattr(getattr(self, "config", None), "actor_rollout_ref", None)
            rollout_cfg = getattr(actor_rollout_ref, "rollout", None)
        pixel_values_dtype = resolve_tq_pixel_values_dtype(rollout_cfg)

        # NOTE: agent loop may has multiple outputs, put each output into TransferQueue.
        keys, fields, tags = [], [], []
        for i, output in enumerate(outputs):
            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            input_ids = torch.cat([prompts, responses], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)
            multi_modal_inputs = cast_multi_modal_pixel_values(multi_modal_inputs, pixel_values_dtype)

            keys.append(tq_schema.trajectory_key(uid, session_id, i))
            field = output.as_dict()
            field.update(kwargs)
            # do not store raw image/video
            field.pop("multi_modal_data", None)
            # TODO: uniform response_mask and loss_mask
            field["loss_mask"] = field["response_mask"]
            field["input_ids"] = input_ids
            field["position_ids"] = position_ids
            field["multi_modal_inputs"] = multi_modal_inputs
            fields.append(field)
            prompt_len, response_len = field["prompts"].size(0), field["responses"].size(0)
            tags.append(
                {
                    "status": "success",
                    "prompt_len": prompt_len,
                    "response_len": response_len,
                    "seq_len": prompt_len + response_len,
                    # These tags are used for off-policy staleness control, if a trajectory
                    # spans too many global steps, we need to filter it out.
                    # global_steps: which global steps this sample is from dataloader
                    "global_steps": kwargs["global_steps"],
                    # min_global_steps: start generation model weights version of this trajectory
                    "min_global_steps": field["extra_fields"].get("min_global_steps"),
                    # max_global_steps: end generation model weights version of this trajectory
                    "max_global_steps": field["extra_fields"].get("max_global_steps"),
                }
            )

        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id="train" if not validate else "val",
        )


class AgentLoopManagerTQ(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = AgentLoopWorkerTQ
        # Streaming refills dispatch a few prompts at a time, so rotate the first worker across calls.
        self._next_worker = 0
        super().__init__(*args, **kwargs)

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        """Create agent loop manager."""
        instance = cls(*args, **kwargs)
        await instance._init_agent_loop_workers()
        return instance

    def generate_sequences(self, prompts: TensorDict) -> None:
        """
        Dispatch input batch to agent loop workers without blocking. Workers should put agent loop outputs
        into TransferQueue once an agent loop finished.

        Args:
            prompts (TensorDict): Input batch from train or validation dataset.
        """
        num_workers = len(self.agent_loop_workers)
        chunks = prompts.chunk(num_workers)
        start = self._next_worker
        self._next_worker = (start + len(chunks)) % num_workers
        ray.get(
            [
                self.agent_loop_workers[(start + i) % num_workers].generate_sequences.remote(chunk)
                for i, chunk in enumerate(chunks)
            ]
        )
