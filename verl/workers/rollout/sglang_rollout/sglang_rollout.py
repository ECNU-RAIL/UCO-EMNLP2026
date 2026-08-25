# sglang_rollout.py
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import os
import time
from copy import deepcopy
from json import JSONDecodeError
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig

# 直接导入 sglang 相关模块（不需要假模块了）
from . import sglang_patch
import sglang.srt.entrypoints.engine
from sglang.srt.managers.tokenizer_manager import (
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightsFromTensorReqInput,
)
from sglang.srt.openai_api.protocol import Tool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import (
    MultiprocessingSerializer,
    assert_pkg_version,
    get_ip,
    get_open_port,
    is_cuda,
    maybe_set_triton_cache_manager,
    set_prometheus_multiproc_dir,
    set_ulimit,
)

from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin

from verl import DataProto
from verl.interactions.base import BaseInteraction
from verl.interactions.utils.interaction_registry import initialize_interactions_from_config
from verl.third_party.sglang import parallel_state as sglang_ps
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionCallSchema, OpenAIFunctionParsedSchema, OpenAIFunctionToolCall
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.uco.rollout import append_student_observation, sequence_reward
from verl.utils.debug import GPUMemoryLogger
from verl.utils.net_utils import is_ipv6
from verl.utils.torch_functional import get_response_mask, pad_sequence_to_length
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.schemas import (
    AsyncRolloutRequest,
    AsyncRolloutRequestStateEnum,
    FinishReasonTypeEnum,
    Message,
)
from verl.workers.rollout.sglang_rollout.utils import broadcast_pyobj
import inspect


try:
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
except ImportError:
    from sglang.srt.function_call_parser import FunctionCallParser

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

# 继续原有的其余代码...
# patch to avoid issue https://github.com/sgl-project/sglang/issues/6723

def _set_envs_and_config(server_args: ServerArgs):
    # Set global environments
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["NCCL_CUMEM_ENABLE"] = "0"
    os.environ["NCCL_NVLS_ENABLE"] = str(int(server_args.enable_nccl_nvls))
    os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "4"
    os.environ["CUDA_MODULE_LOADING"] = "AUTO"

    # Set prometheus env vars
    if server_args.enable_metrics:
        set_prometheus_multiproc_dir()

    # Set ulimit
    set_ulimit()

    # Fix triton bugs
    if server_args.tp_size * server_args.dp_size > 1:
        # FIXME: remove this after https://github.com/triton-lang/triton/pull/4295 is used as a dependency.
        maybe_set_triton_cache_manager()

    # Check flashinfer version
    if server_args.attention_backend == "flashinfer":
        assert_pkg_version(
            "flashinfer_python",
            "0.2.5",
            "Please uninstall the old version and reinstall the latest version by following the instructions at https://docs.flashinfer.ai/installation.html.",
        )
    if is_cuda():
        assert_pkg_version(
            "sgl-kernel",
            "0.1.1",
            "Please reinstall the latest version with `pip install sgl-kernel --force-reinstall`",
        )

    # Set mp start method
    mp.set_start_method("spawn", force=True)


sglang.srt.entrypoints.engine._set_envs_and_config = _set_envs_and_config


# because chatCompletion is an async method, it makes the whole ray actor be an async actor
# which can not call loop.run_until_complete. So we need to make the engine to be an async class
class AsyncEngine(sglang.srt.entrypoints.engine.Engine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # default to use dummy load format, which need to reload weights in first time
        self._need_reload = True

    async def release_memory_occupation(self, tags: Optional[list[str]] = None):
        """Release GPU occupation temporarily."""
        if tags is None:
            obj = ReleaseMemoryOccupationReqInput()
        else:
            obj = ReleaseMemoryOccupationReqInput(tags=tags)
        return await self.tokenizer_manager.release_memory_occupation(obj, None)

    async def resume_memory_occupation(self, tags: Optional[list[str]] = None):
        """Resume GPU occupation."""
        # because __init__ is a sync method, it can not call the async release_memory_occupation
        # have to move release_memory_occupation from __init__ to here
        # For multi-stage awake, we run release weight and kv_cache when we resume weights for the first time.
        if self._need_reload:
            await self.release_memory_occupation()
            self._need_reload = False

        if tags is None:
            obj = ResumeMemoryOccupationReqInput()
        else:
            obj = ResumeMemoryOccupationReqInput(tags=tags)
        return await self.tokenizer_manager.resume_memory_occupation(obj, None)


# NOTE(sgm): add for verl. We can optimize it by making
#  the dataloader yield List[int] without padding.
def _pre_process_inputs(
    pad_token_id,
    prompt_token_ids: torch.Tensor,
) -> list[int]:
    # remove the left padding in the prompt token_id
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)[0][0]
    token_ids = prompt_token_ids[non_pad_index:].tolist()
    return token_ids


# NOTE(linjunrong): adhoc
def _post_process_outputs(processing_class, output):
    try:
        # This is when processing_class is a processor
        tokenizer = processing_class.tokenizer
    except AttributeError:
        try:
            # This is when processing_class is a tokenizer
            tokenizer = processing_class
        except AttributeError as e:
            raise ValueError(f"Cannot get tokenizer from processing_class {processing_class}") from e

    def _map_each_response(resp):
        output_token_logprobs = resp["meta_info"]["output_token_logprobs"]
        log_probs, output_token_ids = zip(*[(log_prob, token_ids) for log_prob, token_ids, _ in output_token_logprobs])
        return torch.tensor(output_token_ids), torch.tensor(log_probs)

    out_map = map(lambda x: _map_each_response(x), output)
    batched_output_token_ids = []
    batched_logprobs = []
    for output_token_ids, log_probs in out_map:
        batched_output_token_ids.append(output_token_ids)
        batched_logprobs.append(log_probs)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batched_output_token_ids = pad_sequence(batched_output_token_ids, batch_first=True, padding_value=pad_token_id)
    if len(batched_logprobs) > 0:
        batched_logprobs = pad_sequence(batched_logprobs, batch_first=True, padding_value=pad_token_id)
    return batched_output_token_ids, batched_logprobs


def get_tool_call_parser_type(processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin]) -> str:
    items = FunctionCallParser.ToolCallParserEnum.items()
    for parser_type, parser_cls in items:
        parser = parser_cls()
        try:
            # This is when processing_class is a tokenizer
            tokenizer_vocab = processing_class.get_vocab()
        except AttributeError:
            try:
                # This is when processing_class is a processor
                tokenizer_vocab = processing_class.tokenizer.get_vocab()
            except AttributeError as e:
                raise ValueError(f"Cannot get vocab from processing_class {processing_class}") from e

        if parser.bot_token.strip() in tokenizer_vocab and (parser.eot_token == "" or parser.eot_token.strip() in tokenizer_vocab):
            return parser_type
    else:
        raise ValueError(f"No tool call parser found for processing_class {processing_class}")


class SGLangRollout(BaseRollout):
    def __init__(
        self,
        actor_module: str,
        config: DictConfig,
        processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin],
        model_hf_config,
        port=None,
        trust_remote_code: bool = False,
        device_mesh: DeviceMesh | None = None,
        **kwargs,
    ):
        """Synchronized SGLang rollout engine."""
        super().__init__()
        self.config = config
        self._device_mesh_cpu = device_mesh
        os.environ.setdefault("SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK", "true")

        (
            self._tool_schemas,
            self._tool_map,
            self._tool_call_parser_type,
            self._sgl_tools,
            self._function_call_parser,
        ) = self._initialize_tools(config, processing_class)
        self.interaction_map: dict[str, BaseInteraction] = self._initialize_interactions(config)
        
        logger.info(f"[INIT] SGLangRollout initialization")
        logger.info(f"[INIT] interaction_map loaded: {list(self.interaction_map.keys()) if self.interaction_map else 'None'}")
        
        self._init_distributed_env(device_mesh_cpu=device_mesh, **kwargs)
        self._verify_config(model_hf_config=model_hf_config)
        self._init_inference_engine(trust_remote_code, actor_module, port)
        self._init_sampling_params(**kwargs)

        self.processing_class = processing_class

        try:
            self.pad_token_id = self.processing_class.pad_token_id
        except AttributeError:
            try:
                self.pad_token_id = self.processing_class.tokenizer.pad_token_id
            except AttributeError as e:
                raise ValueError(f"Cannot get pad_token_id from processing_class {self.processing_class}") from e
    def _init_distributed_env(self, device_mesh_cpu, **kwargs):
        self._device_mesh_cpu = device_mesh_cpu
        os.environ.setdefault("SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK", "true")
        self.tensor_parallel_size = self.config.get("tensor_model_parallel_size", 1)
        assert self.tensor_parallel_size <= dist.get_world_size(), "tensor parallel size should be less than or equal to the world size"
        self.train_tp = kwargs.get("train_tp", None)
        if self.train_tp is not None:
            os.environ["CUDA_TIMER_STREAM_KAFKA_ENABLE"] = "0"
            os.environ["MEGATRON_IMPORT_TIMERS"] = "0"
            train_tp = kwargs.get("train_tp", None)
            num_tp_per_train_tp = train_tp // self.tensor_parallel_size
            sglang_ps.initialize_parallel_state(
                tensor_model_parallel_size=self.tensor_parallel_size,
                num_tp_per_train_tp=num_tp_per_train_tp,
            )

        tp_size = self.tensor_parallel_size
        world_size = int(os.getenv("WORLD_SIZE", "-1"))

        if self._device_mesh_cpu is None:
            device_mesh_kwargs = dict(
                mesh_shape=(world_size // tp_size, tp_size, 1),
                mesh_dim_names=["dp", "tp", "pp"],
            )
            self._device_mesh_cpu = init_device_mesh("cpu", **device_mesh_kwargs)

        self._rank = self._device_mesh_cpu.get_rank()
        self._tp_rank = self._device_mesh_cpu["tp"].get_local_rank()
        self._tp_size = self._device_mesh_cpu["tp"].size()
        
        visible_devices = [None] * self._device_mesh_cpu.size(1)
        torch.distributed.all_gather_object(visible_devices, os.environ["CUDA_VISIBLE_DEVICES"], self._device_mesh_cpu.get_group("tp"))
        self.visible_devices_set = set(",".join(visible_devices).split(","))
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(sorted(list(self.visible_devices_set)))

    def _verify_config(self, model_hf_config):
        if not self.config.get("max_model_len", None):
            self.config.max_model_len = self.config.prompt_length + self.config.response_length
        assert self.config.max_model_len >= self.config.prompt_length + self.config.response_length
        assert model_hf_config.max_position_embeddings >= self.config.max_model_len
        
        if self.config.multi_turn.max_assistant_turns is None:
            self.config.multi_turn.max_assistant_turns = self.config.max_model_len // 3
        if self.config.multi_turn.max_user_turns is None:
            self.config.multi_turn.max_user_turns = self.config.max_model_len // 3

    def _init_inference_engine(self, trust_remote_code, actor_module, port):
        nnodes = -(-self._tp_size // len(self.visible_devices_set))
        ip = "127.0.0.1"
        sglang_port = get_open_port()

        [ip, sglang_port] = broadcast_pyobj(
            [ip, sglang_port],
            rank=self._rank,
            dist_group=self._device_mesh_cpu.get_group("tp"),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            force_cpu_device=False,
        )
        dist_init_addr = f"[{ip}]:{sglang_port}" if is_ipv6(ip) else f"{ip}:{sglang_port}"

        load_format = "dummy" if self.config.load_format.startswith("dummy") else self.config.load_format
        tp_size_per_node = self._tp_size // nnodes
        node_rank = self._tp_rank // tp_size_per_node
        first_rank_in_node = self._tp_rank % tp_size_per_node == 0

        if first_rank_in_node:
            rank = dist.get_rank()
            os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"

            engine_kwargs = {
                "model_path": actor_module,
                "dtype": self.config.dtype,
                "mem_fraction_static": 0.7,  # 降低内存使用比例
                "enable_memory_saver": True,
                "base_gpu_id": 0,
                "gpu_id_step": 1,
                "tp_size": self._tp_size,
                "node_rank": node_rank,
                "load_format": load_format,
                "dist_init_addr": dist_init_addr,
                "nnodes": nnodes,
                "trust_remote_code": trust_remote_code,
                "port": 30000 + rank,
                "mm_attention_backend": "fa3",
                "attention_backend": "fa3",
                "skip_tokenizer_init": self.config.mode == "async",
                "disable_cuda_graph": True,  # 禁用CUDA图
                "cuda_graph_max_bs": 16,  # 限制CUDA图的批次大小
            }
            
            self._engine = AsyncEngine(**engine_kwargs)
        else:
            self._engine = None

        self.sharding_manager = None
        self.is_sleep = True

    def _init_sampling_params(self, **kwargs):
        kwargs = dict(
            n=1,
            max_new_tokens=self.config.response_length,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
        )
        for k in self.config.keys():
            if hasattr(SamplingParams(), str(k)):
                kwargs[k] = self.config.get(k)
        self.sampling_params = kwargs

    def _initialize_tools(self, config, processing_class):
        """Initialize tools from configuration."""
        if config.multi_turn.tool_config_path is None:
            return [], {}, None, [], None

        tools_config_file = config.multi_turn.tool_config_path
        tool_list = initialize_tools_from_config(tools_config_file)

        logger.info(f"[INIT] Initialize tools: {[tool.name for tool in tool_list]}")
        tool_schemas = [tool.get_openai_tool_schema().model_dump() for tool in tool_list]
        tool_map = {tool.name: tool for tool in tool_list}
        tool_call_parser_type = get_tool_call_parser_type(processing_class)
        sgl_tools = [Tool.model_validate(tool_schema) for tool_schema in tool_schemas]
        function_call_parser = FunctionCallParser(sgl_tools, tool_call_parser_type)

        return (tool_schemas, tool_map, tool_call_parser_type, sgl_tools, function_call_parser)

    def _initialize_interactions(self, config):
        """Initialize interactions from configuration."""
        if config.multi_turn.interaction_config_path is None:
            return {}

        interaction_config_file = config.multi_turn.interaction_config_path
        interaction_map = initialize_interactions_from_config(interaction_config_file)

        logger.info(f"[INIT] Initialize interactions: {list(interaction_map.keys())}")
        return interaction_map

    @GPUMemoryLogger(role="sglang rollout", logger=logger)
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        logger.info(f"[GEN] Starting generate_sequences with multi_turn.enable={self.config.multi_turn.enable}")
        if self.config.multi_turn.enable:
            return self._req_level_generate_sequences(prompts, **kwargs)
        return self._batch_level_generate_sequences(prompts, **kwargs)

    @GPUMemoryLogger(role="sglang rollout", logger=logger)
    @torch.no_grad()
    def _batch_level_generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Generates sequences for a batch of prompts."""
        idx = prompts.batch["input_ids"]
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        eos_token_id = prompts.meta_info["eos_token_id"]
        batch_size = idx.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        if "raw_prompt_ids" not in non_tensor_batch:
            non_tensor_batch["raw_prompt_ids"] = np.array(
                [_pre_process_inputs(self.pad_token_id, idx[i]) for i in range(batch_size)],
                dtype=object,
            )

        if "multi_modal_data" in non_tensor_batch:
            sglang_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(
                non_tensor_batch.pop("raw_prompt_ids"),
                non_tensor_batch.pop("multi_modal_data"),
            ):
                sglang_inputs.append(
                    {
                        "prompt_token_ids": raw_prompt_ids,
                        "multi_modal_data": multi_modal_data,
                        "image_data": (multi_modal_data.get("image", None) if isinstance(multi_modal_data, dict) else None),
                    }
                )
        else:
            sglang_inputs = [{"prompt_token_ids": raw_prompt_ids} for raw_prompt_ids in non_tensor_batch.pop("raw_prompt_ids")]

        for input_data in sglang_inputs:
            if isinstance(input_data["prompt_token_ids"], np.ndarray):
                input_data["prompt_token_ids"] = input_data["prompt_token_ids"].tolist()
            elif not isinstance(input_data["prompt_token_ids"], list):
                raise TypeError(f"prompt_token_ids must be a list or numpy array, got {type(input_data['prompt_token_ids'])}")

        idx_list = [input_data["prompt_token_ids"] for input_data in sglang_inputs]
        image_list = [input_data.get("image_data", None) for input_data in sglang_inputs]

        do_sample = prompts.meta_info.get("do_sample", True)
        is_validate = prompts.meta_info.get("validate", False)

        request_sampling_params = self.sampling_params.copy()
        if not do_sample:
            request_sampling_params.update(
                {
                    "n": 1,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                    "repetition_penalty": 1.0,
                    "temperature": 0,
                    "top_p": 1,
                    "top_k": -1,
                    "ignore_eos": False,
                    "min_new_tokens": 0,
                    "max_new_tokens": self.config.response_length,
                    "skip_special_tokens": True,
                    "spaces_between_special_tokens": True,
                }
            )
        elif is_validate:
            request_sampling_params.update(
                {
                    "top_k": self.config.val_kwargs.top_k,
                    "top_p": self.config.val_kwargs.top_p,
                    "temperature": self.config.val_kwargs.temperature,
                    "n": 1,
                }
            )

        request_sampling_params.update(kwargs)

        if self._tp_rank == 0:
            loop = asyncio.get_event_loop()
            output = loop.run_until_complete(
                self._engine.async_generate(
                    prompt=None,
                    sampling_params=request_sampling_params,
                    return_logprob=True,
                    input_ids=idx_list,
                    image_data=image_list,
                )
            )
        else:
            output = None

        dist.barrier()
        [output] = broadcast_pyobj(
            data=[output],
            rank=self._rank,
            dist_group=self._device_mesh_cpu["tp"].get_group(),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            force_cpu_device=False,
        )
        out = _post_process_outputs(self.processing_class, output)

        response = out[0].to(idx.device)
        rollout_log_probs = None
        if self.config.calculate_log_probs:
            rollout_log_probs = out[1].to(idx.device)

        if response.shape[1] < self.config.response_length:
            response = pad_sequence_to_length(response, self.config.response_length, self.pad_token_id)
            if self.config.calculate_log_probs:
                rollout_log_probs = pad_sequence_to_length(rollout_log_probs, self.config.response_length, self.pad_token_id)
        
        if request_sampling_params.get("n", 1) > 1 and do_sample:
            idx = idx.repeat_interleave(request_sampling_params["n"], dim=0)
            attention_mask = attention_mask.repeat_interleave(request_sampling_params["n"], dim=0)
            position_ids = position_ids.repeat_interleave(request_sampling_params["n"], dim=0)
            batch_size = batch_size * request_sampling_params["n"]
            _non_tensor_batch = {}
            for key, val in non_tensor_batch.items():
                _non_tensor_batch[key] = np.repeat(val, request_sampling_params["n"], axis=0)
        else:
            _non_tensor_batch = non_tensor_batch
            
        seq = torch.cat([idx, response], dim=-1)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).repeat(batch_size, 1)
        if position_ids.dim() == 3:
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)

        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )
        if self.config.calculate_log_probs:
            batch["rollout_log_probs"] = rollout_log_probs

        if self._engine is not None:
            fc_res = self._engine.flush_cache()
            if inspect.isawaitable(fc_res):
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                loop.run_until_complete(fc_res)

        return DataProto(batch=batch, non_tensor_batch=_non_tensor_batch)

    async def _async_rollout_a_request(
        self,
        req: AsyncRolloutRequest,
        do_sample: bool = True,
        is_validate: bool = False,
        **kwargs,
    ) -> AsyncRolloutRequest:
        """异步处理单个请求的rollout"""
        assert self._tp_rank == 0, "only the master process can call this function"
        
        logger.info(f"[ROLLOUT] Starting request {req.request_id}, has interaction_kwargs: {bool(req.interaction_kwargs)}")
        
        _req = deepcopy(req)
        finish_reason_type = None
        output = None

        image_data = None
        video_data = None
        if _req.multi_modal_data is not None and isinstance(_req.multi_modal_data, dict):
            if "image" in _req.multi_modal_data and _req.multi_modal_data["image"]:
                image_data = _req.multi_modal_data["image"]
            if "video" in _req.multi_modal_data and _req.multi_modal_data["video"]:
                video_data = _req.multi_modal_data["video"]

        current_turns = 0
        user_turns = 0
        user_turn_rewards = []

        request_sampling_params = self.sampling_params.copy()
        if not do_sample:
            request_sampling_params.update(
                {
                    "n": 1,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                    "repetition_penalty": 1.0,
                    "temperature": 0,
                    "top_p": 1,
                    "top_k": -1,
                    "ignore_eos": False,
                    "min_new_tokens": 0,
                    "max_new_tokens": self.config.response_length,
                    "skip_special_tokens": True,
                    "spaces_between_special_tokens": True,
                }
            )
        elif is_validate:
            request_sampling_params.update(
                {
                    "top_k": self.config.val_kwargs.top_k,
                    "top_p": self.config.val_kwargs.top_p,
                    "temperature": self.config.val_kwargs.temperature,
                    "n": 1,
                }
            )

        request_sampling_params.update(kwargs)

        try:
            while current_turns < self.config.multi_turn.max_assistant_turns:
                logger.debug(f"[ROLLOUT] Turn {current_turns}, State: {_req.state}")
                
                if _req.state == AsyncRolloutRequestStateEnum.PENDING:
                    await self._handle_pending_state(_req)
                    _req.state = AsyncRolloutRequestStateEnum.RUNNING
                    
                elif _req.state == AsyncRolloutRequestStateEnum.TOOL_CALLING:
                    if _req.messages[-1].tool_calls is not None:
                        parsed_tool_calls = _req.messages[-1].tool_calls
                        tool_call_results = await asyncio.gather(
                            *[
                                self._tool_map[tool_call.function.name].execute(
                                    _req.request_id,
                                    tool_call.function.arguments,
                                    **_req.tools_kwargs[tool_call.function.name].get("execute_kwargs", {}),
                                )
                                for tool_call in parsed_tool_calls
                            ]
                        )
                        _req.add_tool_response_messages(self.processing_class, [resp for resp, _, _ in tool_call_results])
                        for tool_call, (resp, reward, metrics) in zip(parsed_tool_calls, tool_call_results):
                            _req.update_metrics(metrics, tool_call.function.name)
                        if len(_req.input_ids) >= self.config.max_model_len:
                            finish_reason_type = FinishReasonTypeEnum.STOP
                            break
                        _req.state = AsyncRolloutRequestStateEnum.RUNNING
                    else:
                        raise ValueError(f"Unexpected tool calling last message state: {_req.messages[-1]}")
                        
                elif _req.state == AsyncRolloutRequestStateEnum.RUNNING:
                    if len(_req.get_generation_prompt_ids(self.processing_class)) + 1 >= self.config.max_model_len:
                        finish_reason_type = FinishReasonTypeEnum.LENGTH
                        break
                    
                    output = await self._handle_engine_call(_req, request_sampling_params, image_data=image_data)
                    content = output["text"]
                    finish_reason_type = FinishReasonTypeEnum.from_str(output["meta_info"]["finish_reason"]["type"])
                    current_turns += 1
                    
                    if finish_reason_type == FinishReasonTypeEnum.LENGTH:
                        _req.add_assistant_message(self.processing_class, content)
                        break
                    else:
                        if self._function_call_parser and self._function_call_parser.has_tool_call(content):
                            finish_reason_type = FinishReasonTypeEnum.TOOL_CALL
                            _req.state = AsyncRolloutRequestStateEnum.TOOL_CALLING
                            try:
                                normed_content, tool_calls = self._function_call_parser.parse_non_stream(content)
                            except (JSONDecodeError, AttributeError):
                                normed_content = content
                                tool_calls = []
                            parsed_tool_calls = []
                            for tool_call in tool_calls:
                                function, has_decode_error = OpenAIFunctionCallSchema.from_openai_function_parsed_schema(
                                    OpenAIFunctionParsedSchema(
                                        name=tool_call.name,
                                        arguments=tool_call.parameters,
                                    )
                                )
                                if has_decode_error:
                                    continue
                                parsed_tool_calls.append(
                                    OpenAIFunctionToolCall(
                                        id=str(tool_call.tool_index),
                                        function=function,
                                    )
                                )
                            if len(parsed_tool_calls) > 0:
                                _req.add_assistant_message(self.processing_class, normed_content, tool_calls=parsed_tool_calls)
                            else:
                                _req.add_assistant_message(self.processing_class, content)
                                finish_reason_type = FinishReasonTypeEnum.STOP
                                _req.state = AsyncRolloutRequestStateEnum.COMPLETED
                                break
                        else:
                            _req.add_assistant_message(self.processing_class, content)
                            
                            # 检查是否启用交互
                            if (_req.interaction_kwargs and self.interaction_map and 
                                user_turns < self.config.multi_turn.max_user_turns and 
                                current_turns < self.config.multi_turn.max_assistant_turns):
                                _req.state = AsyncRolloutRequestStateEnum.INTERACTING
                            else:
                                break
                
                # Modified INTERACTING state handling with scaffold reward support
                elif _req.state == AsyncRolloutRequestStateEnum.INTERACTING:
                    user_turns += 1
                    messages = [{"role": x.role, "content": x.content} for x in _req.messages]
                    
                    interaction_name = _req.interaction_kwargs.get("name", "teacherstudent")
                    
                    if interaction_name not in self.interaction_map:
                        logger.error(f"Interaction '{interaction_name}' not found")
                        break
                    
                    interaction = self.interaction_map[interaction_name]
                    
                    # The actor output is the teacher action; the interaction returns
                    # the fixed student's next observation.
                    student_observation = await interaction.generate_response(
                        _req.request_id, 
                        messages, 
                        self.processing_class,
                        init_instance=_req.interaction_kwargs if user_turns == 1 else None
                    )
                    
                    # Unpack response with better error handling
                    if isinstance(student_observation, tuple) and len(student_observation) == 4:
                        should_terminate, observation_text, reward, metrics = student_observation
                        
                        # Record reward with more detail
                        user_turn_rewards.append(float(reward))
                        
                        # Log both progress and scaffold components if available
                        if 'r_progress' in metrics and 'r_scaffold' in metrics:
                            logger.info(f"[INTERACTION] Turn {user_turns}: total_reward={reward:.4f} "
                                       f"(progress={metrics['r_progress']:.4f}, scaffold={metrics['r_scaffold']:.4f})")
                        else:
                            logger.info(f"[INTERACTION] Turn {user_turns}: reward={reward:.4f}")
                        
                        # Store detailed metrics
                        _req.interacting_metrics[f"turn_{user_turns}"] = metrics
                        _req.interacting_metrics[f"turn_{user_turns}_reward_breakdown"] = {
                            "total": float(reward),
                            "r_progress": metrics.get("r_progress", 0.0),
                            "r_scaffold": metrics.get("r_scaffold", 0.0),
                            "actual_scaffold_level": metrics.get("actual_scaffold_level", None),
                            "target_scaffold_level": metrics.get("target_scaffold_level", None),
                            "is_in_zpd": metrics.get("is_in_zpd", False),
                        }
                    else:
                        logger.error(f"Unexpected student observation format: {type(student_observation)}")
                        should_terminate = True
                        observation_text = ""
                        reward = 0.0
                        metrics = {}
                        user_turn_rewards.append(0.0)
                    
                    if observation_text:
                        append_student_observation(_req, self.processing_class, observation_text)

                    if should_terminate:
                        finish_reason_type = FinishReasonTypeEnum.STOP
                        _req.state = AsyncRolloutRequestStateEnum.COMPLETED
                        break
                    else:
                        if len(_req.input_ids) >= self.config.max_model_len:
                            finish_reason_type = FinishReasonTypeEnum.STOP
                            break
                        else:
                            _req.state = AsyncRolloutRequestStateEnum.RUNNING
        
        except Exception as e:
            logger.error(f"[ROLLOUT] Error: {e}")
            import traceback
            traceback.print_exc()
            finish_reason_type = FinishReasonTypeEnum.STOP
            _req.state = AsyncRolloutRequestStateEnum.COMPLETED

        if current_turns >= self.config.multi_turn.max_assistant_turns:
            finish_reason_type = FinishReasonTypeEnum.STOP

        # 计算工具奖励
        async def calc_reward_and_release_fn(name: str, tool: BaseTool):
            reward = await tool.calc_reward(_req.request_id, **_req.tools_kwargs[name].get("calc_reward_kwargs", {}))
            await tool.release(_req.request_id, **_req.tools_kwargs[name].get("release_kwargs", {}))
            return name, reward

        tool_reward_tasks = []
        for name in _req.tools_kwargs.keys():
            tool = self._tool_map[name]
            tool_reward_tasks.append(calc_reward_and_release_fn(name, tool))
        tool_reward_scores = await asyncio.gather(*tool_reward_tasks)
        tool_reward_scores = dict(tool_reward_scores)
        
        # 合并所有奖励
        all_rewards = {**tool_reward_scores}
        if user_turn_rewards:
            all_rewards["user_turn_rewards"] = user_turn_rewards
            logger.info(f"[REWARD] Request {_req.request_id}: {len(user_turn_rewards)} turn rewards, avg: {sum(user_turn_rewards)/len(user_turn_rewards):.4f}")
        
        _req.finalize(self.processing_class, all_rewards, finish_reason_type)
        logger.info(f"[ROLLOUT] Request {_req.request_id} completed with {current_turns} turns")

        return _req

    async def _handle_engine_call(self, _req: AsyncRolloutRequest, sampling_params: dict, image_data: Optional[list[Any]] = None) -> dict:
        generation_prompt_ids = _req.get_generation_prompt_ids(self.processing_class)
        return await self._handle_engine_generate(generation_prompt_ids, sampling_params, image_data)

    async def _handle_engine_generate(self, generation_prompt_ids: list[int], sampling_params: dict, image_data: Optional[list[Any]] = None) -> dict:
        max_new_tokens = min(self.config.response_length, self.config.max_model_len - len(generation_prompt_ids) - 1)
        kwargs = sampling_params.copy()
        kwargs["max_new_tokens"] = max_new_tokens
        kwargs["n"] = 1
        
        if generation_prompt_ids and isinstance(generation_prompt_ids[0], int):
            generation_prompt_ids = [generation_prompt_ids]
            
        output = await self._engine.async_generate(
            input_ids=generation_prompt_ids,
            sampling_params=kwargs,
            return_logprob=False,
            image_data=image_data,
        )
        
        if isinstance(output, list) and len(output) > 0:
            return output[0]
        
        return output

    async def _handle_pending_state(self, _req: AsyncRolloutRequest) -> AsyncRolloutRequest:
        logger.debug(f"[PENDING] Handling pending state for request {_req.request_id}")
        
        if _req.tool_schemas is not None:
            tool_creation_coroutines = []
            for tool_schema in _req.tool_schemas:
                tool = self._tool_map[tool_schema.function.name]
                create_kwargs = _req.tools_kwargs[tool.name].get("create_kwargs", {})
                tool_creation_coroutines.append(tool.create(_req.request_id, **create_kwargs))
            await asyncio.gather(*tool_creation_coroutines)
            
        if _req.interaction_kwargs and self.interaction_map:
            interaction_kwargs = _req.interaction_kwargs
            interaction_name = interaction_kwargs.get("name", "teacherstudent")
            
            if interaction_name not in self.interaction_map:
                logger.error(f"Interaction '{interaction_name}' not found. Available: {list(self.interaction_map.keys())}")
                raise ValueError(f"Interaction '{interaction_name}' not found")

            interaction = self.interaction_map[interaction_name]
            # 检查 instance_id 是否已经在 kwargs 中
            if 'instance_id' in interaction_kwargs:
                # instance_id 已经在 kwargs 中，直接调用
                await interaction.start_interaction(**interaction_kwargs)
            else:
                # instance_id 不在 kwargs 中，作为第一个参数传递
                await interaction.start_interaction(_req.request_id, **interaction_kwargs)

    @GPUMemoryLogger(role="sglang rollout", logger=logger)
    @torch.no_grad()
    def generate_sequences_with_tools(self, prompts: DataProto, **kwargs) -> DataProto:
        logger.warning("`generate_sequences_with_tools` is deprecated, use `generate_sequences`")
        return self._req_level_generate_sequences(prompts, **kwargs)

    @GPUMemoryLogger(role="sglang rollout", logger=logger)
    @torch.no_grad()
    def _req_level_generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        logger.info(f"[REQ-LEVEL] Starting request level generation")
        
        do_sample = prompts.meta_info.get("do_sample", True)
        is_validate = prompts.meta_info.get("validate", False)
        tgt_device = prompts.batch["input_ids"].device
        
        if self._tp_rank == 0:
            req_list = self._preprocess_prompt_to_async_rollout_requests(
                prompts,
                n=1 if is_validate else self.config.n,
            )
            logger.info(f"[REQ-LEVEL] Created {len(req_list)} requests")
            
            loop = asyncio.get_event_loop()
            output_req_list = loop.run_until_complete(
                asyncio.gather(
                    *[self._async_rollout_a_request(req, do_sample, is_validate, **kwargs) for req in req_list],
                )
            )
            
            sorted_output_req_list = sorted(output_req_list, key=lambda x: (x.batch_data_id, x.rollout_offset))
        else:
            sorted_output_req_list = None

        dist.barrier()
        [sorted_output_req_list] = broadcast_pyobj(
            data=[sorted_output_req_list],
            rank=self._rank,
            dist_group=self._device_mesh_cpu["tp"].get_group(),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            force_cpu_device=False,
        )
        
        # 验证奖励传递
        non_empty_rewards = sum(1 for req in sorted_output_req_list 
                            if hasattr(req, 'reward_scores') and 
                            isinstance(req.reward_scores, dict) and 
                            "user_turn_rewards" in req.reward_scores and 
                            req.reward_scores["user_turn_rewards"])
        if non_empty_rewards > 0:
            logger.info(f"[REQ-LEVEL] {non_empty_rewards}/{len(sorted_output_req_list)} requests have user_turn_rewards")
        else:
            logger.warning(f"[REQ-LEVEL] No requests have user_turn_rewards! Check if multi-turn dialogue is working")

        # Construct batch data
        prompt_ids, response_ids = [], []
        prompt_attention_mask, response_attention_mask = [], []
        prompt_position_ids, response_position_ids = [], []
        prompt_loss_mask, response_loss_mask = [], []
        messages = []
        reward_scores = []
        
        # Modified: Process multi-turn rewards with scaffold support
        multi_turn_rewards = {}
        has_any_rewards = False
        
        for idx, req in enumerate(sorted_output_req_list):
            assert req.state == AsyncRolloutRequestStateEnum.COMPLETED
            
            prompt_ids.append(torch.tensor(req.prompt_ids, dtype=torch.int, device=tgt_device))
            response_ids.append(torch.tensor(req.response_ids, dtype=torch.int, device=tgt_device))
            prompt_attention_mask.append(torch.tensor(req.prompt_attention_mask, dtype=torch.int, device=tgt_device))
            response_attention_mask.append(torch.tensor(req.response_attention_mask, dtype=torch.int, device=tgt_device))
            prompt_position_ids.append(torch.tensor(req.prompt_position_ids, dtype=torch.int, device=tgt_device))
            response_position_ids.append(torch.tensor(req.response_position_ids, dtype=torch.int, device=tgt_device))
            prompt_loss_mask.append(torch.tensor(req.prompt_loss_mask, dtype=torch.int, device=tgt_device))
            response_loss_mask.append(torch.tensor(req.response_loss_mask, dtype=torch.int, device=tgt_device))
            messages.append({"messages": req.messages})
            reward_scores.append(req.reward_scores)
            
            # Extract scaffold and progress rewards separately
            if isinstance(req.reward_scores, dict) and "user_turn_rewards" in req.reward_scores:
                turn_rewards = req.reward_scores["user_turn_rewards"]
                if turn_rewards:
                    discount_gamma = float(getattr(self.config.multi_turn, "discount_gamma", 0.95))
                    rollout_return = sequence_reward(turn_rewards, gamma=discount_gamma)
                    if idx == 0:  # 只打印第一个样本的详细信息
                        logger.info(f"[DEBUG] Sample 0 turn_rewards: {turn_rewards}")
                        logger.info(f"[DEBUG] Sample 0 discounted_return: {rollout_return}")
                        logger.info(f"[DEBUG] Sample 0 interacting_metrics: {req.interacting_metrics}")
                    # Extract scaffold and progress rewards if available
                    scaffold_rewards = []
                    progress_rewards = []
                    for turn_key in req.interacting_metrics:
                        if turn_key.endswith("_reward_breakdown"):
                            breakdown = req.interacting_metrics[turn_key]
                            if "r_scaffold" in breakdown:
                                scaffold_rewards.append(breakdown["r_scaffold"])
                            if "r_progress" in breakdown:
                                progress_rewards.append(breakdown["r_progress"])
                    
                    multi_turn_rewards[idx] = {
                        'reward': rollout_return,
                        'scaffold_rewards': scaffold_rewards,
                        'progress_rewards': progress_rewards,
                    }
                    has_any_rewards = True

        # Pad sequences
        prompt_ids = pad_sequence(prompt_ids, batch_first=True, padding_value=self.pad_token_id)
        prompt_ids = pad_sequence_to_length(prompt_ids, self.config.prompt_length, self.pad_token_id, left_pad=True)
        response_ids = pad_sequence(response_ids, batch_first=True, padding_value=self.pad_token_id)
        response_ids = pad_sequence_to_length(response_ids, self.config.response_length, self.pad_token_id)

        prompt_attention_mask = pad_sequence(prompt_attention_mask, batch_first=True, padding_value=0)
        prompt_attention_mask = pad_sequence_to_length(prompt_attention_mask, self.config.prompt_length, 0, left_pad=True)
        response_attention_mask = pad_sequence(response_attention_mask, batch_first=True, padding_value=0)
        response_attention_mask = pad_sequence_to_length(response_attention_mask, self.config.response_length, 0)

        prompt_position_ids = pad_sequence(prompt_position_ids, batch_first=True, padding_value=0)
        prompt_position_ids = pad_sequence_to_length(prompt_position_ids, self.config.prompt_length, 0, left_pad=True)

        prompt_loss_mask = pad_sequence(prompt_loss_mask, batch_first=True, padding_value=0)
        prompt_loss_mask = pad_sequence_to_length(prompt_loss_mask, self.config.prompt_length, 0, left_pad=True)
        response_loss_mask = pad_sequence(response_loss_mask, batch_first=True, padding_value=0)
        response_loss_mask = pad_sequence_to_length(response_loss_mask, self.config.response_length, 0)

        response_length = response_ids.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=response_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).repeat(len(sorted_output_req_list), 1)
        response_position_ids = prompt_position_ids[:, -1:] + delta_position_id

        input_ids = torch.cat((prompt_ids, response_ids), dim=-1)
        attention_mask = torch.cat((prompt_attention_mask, response_attention_mask), dim=-1)
        position_ids = torch.cat((prompt_position_ids, response_position_ids), dim=-1)
        loss_mask = torch.cat((prompt_loss_mask, response_loss_mask), dim=-1)

        # 【关键修改】只有当确实有奖励时才创建并添加rewards到batch
        batch_dict = {
            "prompts": prompt_ids,
            "responses": response_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
        }

        # 始终创建rewards字段以保持数据结构一致性
        token_rewards = torch.zeros((len(sorted_output_req_list), self.config.response_length), dtype=torch.float32, device=tgt_device)

        # 只有当有实际奖励时才填充非零值
        if has_any_rewards:
            for idx, req in enumerate(sorted_output_req_list):
                if idx in multi_turn_rewards:
                    reward_info = multi_turn_rewards[idx]
                    rollout_return = reward_info['reward']
                    
                    # 使用response_attention_mask获取实际响应长度
                    try:
                        actual_response_length = int(response_attention_mask[idx].sum().item())
                        actual_response_length = min(actual_response_length, self.config.response_length)
                        actual_response_length = max(1, actual_response_length)
                    except:
                        actual_response_length = len(req.response_ids) if req.response_ids else 200
                        actual_response_length = min(actual_response_length, self.config.response_length)
                        actual_response_length = max(1, actual_response_length)
                    
                    # 将奖励分配到最后一个有效token
                    token_rewards[idx, actual_response_length - 1] = rollout_return
                    
                    # Log scaffold vs progress rewards if available
                    if reward_info.get('scaffold_rewards') and reward_info.get('progress_rewards'):
                        logger.info(f"[ROLLOUT] Sample {idx}: discounted return: {rollout_return:.4f}, "
                                f"scaffold: {np.mean(reward_info['scaffold_rewards']):.4f}, "
                                f"progress: {np.mean(reward_info['progress_rewards']):.4f}")
                    else:
                        logger.info(f"[ROLLOUT] Sample {idx}: discounted return: {rollout_return:.4f}")
            
            logger.info(f"[ROLLOUT] Added rewards to batch, shape: {token_rewards.shape}, non-zero: {int((token_rewards != 0).sum().item())}")
        else:
            logger.warning(f"[ROLLOUT] No actual rewards computed - using zero rewards")

        # 始终添加rewards字段
        batch_dict["rewards"] = token_rewards


        batch = TensorDict(batch_dict, batch_size=len(sorted_output_req_list))

        if self._engine is not None and self._tp_rank == 0:
            fc_res = self._engine.flush_cache()
            if inspect.isawaitable(fc_res):
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                loop.run_until_complete(fc_res)

        # Modified: Pass scaffold information in batch
        mtr_list = [multi_turn_rewards.get(i, {}) for i in range(len(sorted_output_req_list))]
        non_tensor_batch = {
            "messages": np.array(messages, dtype=object),
            "reward_scores": np.array(reward_scores, dtype=object),
            "multi_turn_rewards": np.array(mtr_list, dtype=object),
            "interacting_metrics": np.array([req.interacting_metrics for req in sorted_output_req_list], dtype=object),
        }
        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)

    def _preprocess_prompt_to_async_rollout_requests(self, prompts: DataProto, n: int) -> list[AsyncRolloutRequest]:
        assert "raw_prompt" in prompts.non_tensor_batch
        req_list = []
        
        logger.info(f"[PREPROCESS] Processing {len(prompts.non_tensor_batch['raw_prompt'])} samples")
        
        # 检查 interaction_kwargs
        has_interaction_kwargs = 'interaction_kwargs' in prompts.non_tensor_batch
        if has_interaction_kwargs:
            logger.info(f"[PREPROCESS] Found interaction_kwargs in data")
        else:
            logger.warning(f"[PREPROCESS] No interaction_kwargs found, will use defaults")
        
        multi_modal_data_list = prompts.non_tensor_batch.get("multi_modal_data", [None] * len(prompts.non_tensor_batch["raw_prompt"]))
        
        for data_idx, (raw_prompt, multi_modal_data) in enumerate(zip(prompts.non_tensor_batch["raw_prompt"], multi_modal_data_list)):
            for rollout_offset in range(n):
                if self._tool_schemas:
                    _tools_kwargs = prompts.non_tensor_batch["tools_kwargs"][data_idx]
                    _tool_schemas = [self._tool_map[k].get_openai_tool_schema() for k in _tools_kwargs.keys()]
                    _input_ids = None
                    _attention_mask = None
                else:
                    _input_ids = _pre_process_inputs(self.pad_token_id, prompts.batch["input_ids"][data_idx])
                    _attention_mask = _pre_process_inputs(0, prompts.batch["attention_mask"][data_idx])
                    _tools_kwargs = {}
                    _tool_schemas = None
    
                # Modified: Ensure interaction parameters are properly passed
                _interaction_kwargs = {}
                
                if has_interaction_kwargs:
                    _interaction_kwargs = prompts.non_tensor_batch["interaction_kwargs"][data_idx]
                    if data_idx == 0:
                        logger.info(f"[PREPROCESS] Sample 0 interaction_kwargs: {_interaction_kwargs}")
                    
                    # 【关键添加】确保scaffold参数存在
                    if "use_scaffold" not in _interaction_kwargs:
                        _interaction_kwargs["use_scaffold"] = True
                    if "scaffold_alpha" not in _interaction_kwargs:
                        _interaction_kwargs["scaffold_alpha"] = 0.1
                    if "scaffold_c" not in _interaction_kwargs:
                        _interaction_kwargs["scaffold_c"] = 1.0
                    if "reward_combination_weight" not in _interaction_kwargs:
                        _interaction_kwargs["reward_combination_weight"] = 0.5
                elif self.config.multi_turn.enable and self.interaction_map:
                    # 创建默认值
                    problem_content = ""
                    if raw_prompt and len(raw_prompt) > 0:
                        if isinstance(raw_prompt[0], dict) and "content" in raw_prompt[0]:
                            problem_content = raw_prompt[0]["content"]
                        elif hasattr(raw_prompt[0], "content"):
                            problem_content = raw_prompt[0].content
                    
                    # Add scaffold configuration
                    _interaction_kwargs = {
                        "name": "teacherstudent",
                        "problem": problem_content,
                        "ground_truth": "",  # This should be filled if available
                        "instance_id": f"instance_{data_idx}_{rollout_offset}",
                        # Add scaffold configuration
                        "use_scaffold": self.config.multi_turn.get("use_scaffold", True),
                        "scaffold_alpha": self.config.multi_turn.get("scaffold_alpha", 1.0),
                        "scaffold_c": self.config.multi_turn.get("scaffold_c", 0.2),
                        "reward_combination_weight": self.config.multi_turn.get("reward_combination_weight", 0.5),
                    }
    
                req = AsyncRolloutRequest(
                    batch_data_id=data_idx,
                    rollout_offset=rollout_offset,
                    request_id=str(uuid4()),
                    state=AsyncRolloutRequestStateEnum.PENDING,
                    messages=raw_prompt.tolist() if hasattr(raw_prompt, 'tolist') else raw_prompt,
                    multi_modal_data=multi_modal_data,
                    tool_schemas=_tool_schemas,
                    tools_kwargs=_tools_kwargs,
                    interaction_kwargs=_interaction_kwargs,
                    interacting_metrics={},
                    input_ids=_input_ids,
                    response_ids=[],
                    attention_mask=_attention_mask,
                    response_attention_mask=[],
                    response_position_ids=[],
                    response_loss_mask=[],
                    reward_scores={},
                    max_prompt_len=self.config.prompt_length,
                    max_response_len=self.config.response_length,
                    max_model_len=min(self.config.max_model_len, self.config.prompt_length + self.config.response_length),
                    use_inference_chat_template=self.config.multi_turn.use_inference_chat_template,
                    tokenization_sanity_check_mode=self.config.multi_turn.tokenization_sanity_check_mode,
                    processing_class=self.processing_class,
                )
    
                req_list.append(req)
        
        logger.info(f"[PREPROCESS] Created {len(req_list)} requests")
        return req_list

    async def chat_completion(self, json_request):
        assert self._tp_rank == 0
        _input_ids = []
        _attention_mask = []
        _position_ids = []
        _tool_schemas = []
        _tools_kwargs = {}

        req = AsyncRolloutRequest(
            request_id=str(uuid4()),
            state=AsyncRolloutRequestStateEnum.PENDING,
            messages=[Message.model_validate(msg) for msg in json_request["messages"]],
            tool_schemas=_tool_schemas,
            tools_kwargs=_tools_kwargs,
            input_ids=_input_ids,
            prompt_ids=_input_ids,
            response_ids=[],
            attention_mask=_attention_mask,
            prompt_attention_mask=_attention_mask,
            response_attention_mask=[],
            position_ids=_position_ids,
            prompt_position_ids=_position_ids,
            response_position_ids=[],
            loss_mask=[0] * len(_input_ids),
            prompt_loss_mask=[0] * len(_input_ids),
            response_loss_mask=[],
            reward_scores={},
            max_prompt_len=self.config.prompt_length,
            max_response_len=self.config.response_length,
            max_model_len=min(self.config.max_model_len, self.config.prompt_length + self.config.response_length),
            use_inference_chat_template=self.config.multi_turn.use_inference_chat_template,
            tokenization_sanity_check_mode=self.config.multi_turn.tokenization_sanity_check_mode,
            processing_class=self.processing_class,
        )

        valid_sampling_params = {}
        temp_sampling_params = SamplingParams()
        for k, v in json_request.items():
            if k not in ["messages", "model", "tools"] and hasattr(temp_sampling_params, k):
                valid_sampling_params[k] = v
        output = await self._handle_engine_call(req, valid_sampling_params)
        
        if isinstance(output, dict):
            outputs = [output]
        else:
            outputs = output

        choices = []
        id = None
        for i, content in enumerate(outputs):
            choices.append(
                {
                    "index": i,
                    "message": {
                        "role": "assistant",
                        "content": content["text"],
                    },
                    "finish_reason": content["meta_info"]["finish_reason"]["type"],
                }
            )
            id = content["meta_info"]["id"]

        return {
            "id": "chatcmpl-" + id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": json_request.get("model", "sglang_model"),
            "choices": choices,
        }

    async def generate(self, prompt_ids: list[int], sampling_params: dict[str, Any], request_id: str) -> list[int]:
        request_sampling_params = self.sampling_params.copy()
        request_sampling_params.update(sampling_params)
        output = await self._handle_engine_generate(prompt_ids, request_sampling_params)
        return output["output_ids"]

    async def wake_up(self):
        if not self.is_sleep:
            return
        await self.sharding_manager.wake_up()
        self.is_sleep = False

    async def sleep(self):
        if self.is_sleep:
            return
        await self.sharding_manager.sleep()
        self.is_sleep = True
