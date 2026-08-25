# Copyright 2023-2024 SGLang Team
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
import logging
import time
from typing import Any, Dict, List

import ray
import ray.util  # 在文件开头导入
from omegaconf import DictConfig
from starlette.requests import Request
from starlette.responses import JSONResponse

from verl.workers.rollout.async_server import AsyncServerBase

logger = logging.getLogger(__file__)


@ray.remote(num_cpus=1)
class AsyncSglangServer(AsyncServerBase):
    def __init__(self, config: DictConfig, dp_size: int, dp_rank: int, wg_prefix: str):
        super().__init__()
        self.config = config.actor_rollout_ref
        self._tp_size = self.config.rollout.get("tensor_model_parallel_size", 1)
        self._dp_size = dp_size
        self._dp_rank = dp_rank
        self.wg_prefix = wg_prefix
        self.workers = []
        self.master_worker = None
        self._init_attempts = 0
        self._max_init_attempts = 10
        self._is_fused_worker = False  # 标记是否是FusedWorker模式

    async def init_engine(self):
        import torch
        torch.cuda.empty_cache()
        if self.workers:
            # avoid init twice
            logger.info(f"Workers already initialized for dp_rank={self._dp_rank}")
            return
        
        # 多次尝试初始化，等待workers启动
        while self._init_attempts < self._max_init_attempts:
            self._init_attempts += 1
            logger.info(f"Attempt {self._init_attempts} to initialize engine for dp_rank={self._dp_rank}")
            
            all_actors = ray.util.list_named_actors(all_namespaces=True)
            
            # 尝试两种可能的命名模式
            # 1. 标准WorkerDict模式: prefix + "WorkerDict_"
            # 2. FusedWorker模式: prefix + "FusedWorker_actor_rollout_critic_"
            
            matched_actors = []
            
            # 先尝试WorkerDict模式
            worker_dict_prefix = self.wg_prefix + "WorkerDict_"
            matched_actors = [actor for actor in all_actors if actor.get("name", "").startswith(worker_dict_prefix)]
            
            if matched_actors:
                logger.info(f"Found {len(matched_actors)} actors with WorkerDict prefix")
                self._is_fused_worker = False
            else:
                # 尝试FusedWorker模式
                fused_worker_prefix = self.wg_prefix + "FusedWorker_actor_rollout_critic_"
                matched_actors = [actor for actor in all_actors if actor.get("name", "").startswith(fused_worker_prefix)]
                if matched_actors:
                    logger.info(f"Found {len(matched_actors)} actors with FusedWorker prefix")
                    self._is_fused_worker = True
            
            if not matched_actors:
                logger.warning(f"No matched actors found. Available actors: {[a.get('name', '') for a in all_actors if self.wg_prefix in a.get('name', '')]}")
                await asyncio.sleep(2)  # 等待2秒后重试
                continue
            
            logger.info(f"Found {len(matched_actors)} matched actors, is_fused_worker={self._is_fused_worker}")
            
            for matched_actor in matched_actors:
                actor_name = matched_actor.get("name", "")
                logger.debug(f"Processing actor: {actor_name}")
                actor_name = matched_actor.get("name", "")
                logger.info(f"Processing actor: {actor_name}")
                
                try:
                    # 解析actor名称
                    # WorkerDict格式: prefix_WorkerDict_pgindex:localrank
                    # FusedWorker格式: prefix_FusedWorker_actor_rollout_critic_pgindex:localrank
                    
                    if "WorkerDict_" in actor_name:
                        # WorkerDict模式
                        name_parts = actor_name.replace(self.wg_prefix + "WorkerDict_", "")
                        fields = name_parts.split(":")
                    elif "FusedWorker_actor_rollout_critic_" in actor_name:
                        # FusedWorker模式
                        name_parts = actor_name.replace(self.wg_prefix + "FusedWorker_actor_rollout_critic_", "")
                        fields = name_parts.split(":")
                    else:
                        logger.warning(f"Unknown actor name format: {actor_name}")
                        continue
                    
                    if len(fields) != 2:
                        logger.warning(f"Invalid actor name format: {actor_name}, fields: {fields}")
                        continue
                    
                    pg_index = int(fields[0])
                    local_rank = int(fields[1])
                    
                    # 在FusedWorker模式下，所有的workers都属于同一个dp_rank
                    # 因为FusedWorker将actor和rollout合并在一起
                    # 这里我们需要根据local_rank来判断是否是当前dp_rank的worker
                    
                    if self._is_fused_worker:
                        # FusedWorker模式：local_rank就是dp_rank
                        if local_rank == self._dp_rank:
                            worker = ray.get_actor(**matched_actor)
                            self.workers.append(worker)
                            if self.master_worker is None:
                                logger.info(f"Setting master_worker for dp_rank={self._dp_rank} from actor {actor_name}")
                                self.master_worker = worker
                    else:
                        # WorkerDict模式：使用原来的逻辑
                        worker_dp_rank = (self._dp_size * pg_index + local_rank) // self._tp_size
                        logger.info(f"Actor {actor_name}: pg_index={pg_index}, local_rank={local_rank}, worker_dp_rank={worker_dp_rank}, my_dp_rank={self._dp_rank}")
                        
                        if worker_dp_rank == self._dp_rank:
                            worker = ray.get_actor(**matched_actor)
                            self.workers.append(worker)
                            
                            if self.master_worker is None and local_rank % self._tp_size == 0:
                                logger.info(f"Setting master_worker for dp_rank={self._dp_rank} from actor {actor_name}")
                                self.master_worker = worker
                
                except Exception as e:
                    logger.error(f"Error processing actor {actor_name}: {e}")
                    continue
            
            # 检查是否成功初始化
            if self.workers and self.master_worker:
                logger.info(f"Successfully initialized {len(self.workers)} workers for dp_rank={self._dp_rank}")
                # 如果是FusedWorker，检查它的方法
                if self._is_fused_worker:
                    try:
                        # 使用ray.util.inspect_actor而不是__dir__
                        actor_info = ray.util.inspect_actor(self.master_worker)
                        available_methods = list(actor_info['methods'].keys()) if 'methods' in actor_info else []
                        logger.info(f"FusedWorker available methods: {[m for m in available_methods if not m.startswith('_')]}")
                    except Exception as e:
                        logger.warning(f"Failed to inspect FusedWorker methods: {e}")
                return
            elif self.workers:
                # 如果有workers但没有master_worker，使用第一个worker
                self.master_worker = self.workers[0]
                logger.warning(f"No master worker found, using first worker for dp_rank={self._dp_rank}")
                return
            else:
                logger.warning(f"No workers found for dp_rank={self._dp_rank}. Retrying...")
                self.workers = []  # 清空workers列表
                self.master_worker = None
                await asyncio.sleep(2)
        
        # 如果所有尝试都失败
        raise RuntimeError(f"Failed to initialize workers for dp_rank={self._dp_rank} after {self._max_init_attempts} attempts. "
                          f"Found actors: {[a.get('name', '') for a in ray.util.list_named_actors(all_namespaces=True) if self.wg_prefix in a.get('name', '')]}")

    async def chat_completion(self, raw_request: Request):
        if not self.master_worker:
            raise RuntimeError(f"master_worker not initialized for dp_rank={self._dp_rank}")
            
        request = await raw_request.json()

        if self._is_fused_worker:
            # FusedWorker模式：需要使用不同的方法
            # 尝试调用rollout相关的方法
            try:
                output_future = self.master_worker.chat_completion.remote(request)
            except AttributeError:
                # 如果FusedWorker没有chat_completion方法，尝试其他方法
                # 或者返回一个错误
                logger.error(f"FusedWorker does not support chat_completion")
                return JSONResponse({"error": "FusedWorker does not support chat_completion"}, status_code=501)
        else:
            # 标准WorkerDict模式
            output_future = self.master_worker.chat_completion.remote(request)
        
        [outputs] = await asyncio.gather(output_future)
        return JSONResponse(outputs)

    async def generate(self, prompt_ids: List[int], sampling_params: Dict[str, Any], request_id: str) -> List[int]:
        if not self.master_worker:
            raise RuntimeError(f"master_worker not initialized for dp_rank={self._dp_rank}. Workers: {len(self.workers)}")
        
        if self._is_fused_worker:
            # FusedWorker模式：尝试直接调用generate方法
            # 如果FusedWorker不支持标准的generate接口，这将失败
            # 但这是最简单的尝试
            try:
                output = await self.master_worker.generate.remote(prompt_ids, sampling_params, request_id)
                return output
            except Exception as e:
                logger.error(f"FusedWorker does not support standard generate interface: {e}")
                # 返回空列表作为fallback
                # 这意味着FusedWorker模式可能不兼容async模式
                logger.error(f"FusedWorker is not compatible with async mode. Please use sync mode instead.")
                return []
        else:
            # 标准WorkerDict模式
            try:
                return await self.master_worker.generate.remote(prompt_ids, sampling_params, request_id)
            except Exception as e:
                logger.error(f"WorkerDict generation failed: {e}")
                raise RuntimeError(f"WorkerDict generation failed for dp_rank={self._dp_rank}: {e}")

    async def wake_up(self):
        if not self.config.rollout.free_cache_engine:
            return

        # FusedWorker不支持sleep/wake_up
        if self._is_fused_worker:
            logger.debug(f"FusedWorker mode does not support wake_up for dp_rank={self._dp_rank}")
            return

        if not self.workers:
            logger.warning(f"No workers to wake up for dp_rank={self._dp_rank}")
            return
        
        # 检查worker是否有wake_up方法
        try:
            tasks = [worker.wake_up.remote() for worker in self.workers]
            if tasks:
                await asyncio.gather(*tasks)
        except AttributeError:
            logger.debug(f"Workers do not have wake_up method for dp_rank={self._dp_rank}")
            # 静默失败，因为FusedWorker可能不支持这个方法

    async def sleep(self):
        if not self.config.rollout.free_cache_engine:
            return

        # FusedWorker不支持sleep/wake_up
        if self._is_fused_worker:
            logger.debug(f"FusedWorker mode does not support sleep for dp_rank={self._dp_rank}")
            return

        if not self.workers:
            logger.warning(f"No workers to sleep for dp_rank={self._dp_rank}")
            return
        
        # 检查worker是否有sleep方法
        try:
            tasks = [worker.sleep.remote() for worker in self.workers]
            if tasks:
                await asyncio.gather(*tasks)
        except AttributeError:
            logger.debug(f"Workers do not have sleep method for dp_rank={self._dp_rank}")
            # 静默失败，因为FusedWorker可能不支持这个方法
