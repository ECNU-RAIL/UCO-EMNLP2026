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

import inspect
import logging
import os
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import ray
from ray.experimental.state.api import get_actor
from ray.util import list_named_actors
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy

from verl.protocol import DataProto, _padding_size_key
from verl.single_controller.base import ClassWithInitArgs, ResourcePool, Worker, WorkerGroup
from verl.single_controller.base.decorator import MAGIC_ATTR, Dispatch

__all__ = ["Worker"]


def get_random_string(length: int) -> str:
    import random
    import string

    letters_digits = string.ascii_letters + string.digits
    return "".join(random.choice(letters_digits) for _ in range(length))


def func_generator(self, method_name, dispatch_fn, collect_fn, execute_fn, blocking):
    class Functor:
        def __call__(this, *args, **kwargs):
            args, kwargs = dispatch_fn(self, *args, **kwargs)
            padding_count = kwargs.pop(_padding_size_key, 0)
            output = execute_fn(method_name, *args, **kwargs)
            if blocking:
                output = ray.get(output)
            output = collect_fn(self, output)
            if padding_count > 0:
                if isinstance(output, DataProto):
                    indices = [i for i in range(len(output))][:-padding_count]
                    output = output.select_idxs(indices)
                elif isinstance(output, list):
                    output = output[:-padding_count]
            return output

    # use class type to pass the method_name to get a better observability
    return type(method_name, (Functor,), {})()


def sort_placement_group_by_node_ip(pgs: List[PlacementGroup]) -> List[PlacementGroup]:
    """
    Sort the placement groups by node ip, all bundles in a single placement group should be on the same node.

    FSDPCheckpointManager saves sharded model states and optimizer states in local storage, which requires RANK
    to be consistent across nodes when resume from checkpoint.

    With this function, if there's only one resource pool and there's no node change, RANK should be consistent
    across nodes in multiple ray jobs, even if the whole ray cluster is restarted.
    """
    node_ip = {node["NodeID"]: node["NodeManagerAddress"] for node in ray.nodes()}
    pg_ip = {}
    for pg in pgs:
        specs = ray._private.state.state.placement_group_table(pg.id)
        # all bunles should be on the same node
        node_id = specs["bundles_to_node_id"][0]
        pg_ip[pg.id] = node_ip[node_id]
    return sorted(pgs, key=lambda pg: pg_ip[pg.id])


class RayResourcePool(ResourcePool):
    def __init__(
        self,
        process_on_nodes: Optional[List[int]] = None,
        use_gpu: bool = True,
        name_prefix: str = None,
        max_colocate_count: int = 10,
        detached=False,
        accelerator_type: Optional[str] = None,
    ) -> None:
        super().__init__(process_on_nodes, max_colocate_count)
        self.use_gpu = use_gpu
        # print(f"in RayProcessDispatchConfiguration: name_prefix = {name_prefix}")
        self.name_prefix = get_random_string(length=6) if name_prefix is None else name_prefix
        self.pgs = None
        self.detached = detached
        self.accelerator_type = accelerator_type

    def get_placement_groups(self, strategy="STRICT_PACK", name=None, device_name="cuda"):
        if self.pgs is not None:
            return self.pgs

        pg_name_prefix = name if name else f"{self.name_prefix}verl_group_{'_'.join([str(count) for count in self._store])}:"
        # print(f"pg_name_prefix = {pg_name_prefix}")
        if device_name == "npu":
            device_name = "NPU"
        elif device_name == "cuda":
            device_name = "GPU"

        bundle = {"CPU": self.max_colocate_count}
        if self.use_gpu:
            bundle[device_name] = 1
            if self.accelerator_type is not None:
                bundle[self.accelerator_type] = 1e-4
        pg_scheme = [[bundle.copy() for _ in range(process_count)] for process_count in self._store]

        lifetime = "detached" if self.detached else None

        pgs = [placement_group(bundles=bundles, strategy=strategy, name=pg_name_prefix + str(idx), lifetime=lifetime) for idx, bundles in enumerate(pg_scheme)]

        ray.get([pg.ready() for pg in pgs])

        self.pgs = pgs
        return pgs


def extract_pg_from_exist(resource_pools: Dict[str, RayResourcePool], src_role_names: List[str], resource_pool: RayResourcePool) -> List:
    src_pgs = [pg for role_name, resource_pool in resource_pools.items() for pg in resource_pool.get_placement_groups() if role_name in src_role_names]

    sorted_src_pgs = sorted(src_pgs, key=lambda pg: pg.bundle_count, reverse=True)
    sorted_process_on_nodes = sorted([(val, idx) for idx, val in enumerate(resource_pool.store)], reverse=True)

    unsorted_pgs: List[Tuple[int, PlacementGroup]] = []
    searching_idx = 0
    for request_process, original_idx in sorted_process_on_nodes:
        assert searching_idx < len(sorted_src_pgs), f"no enough nodes for request: searching {searching_idx} th node"
        assert request_process <= sorted_src_pgs[searching_idx].bundle_count, f"requesting {request_process} processes, bundle count cannot satisfy"
        unsorted_pgs.append((original_idx, sorted_src_pgs[searching_idx]))
        searching_idx += 1

    return [pg for _, pg in sorted(unsorted_pgs)]


def merge_resource_pool(rp1: RayResourcePool, rp2: RayResourcePool) -> RayResourcePool:
    assert rp1.use_gpu == rp2.use_gpu, "Both RayResourcePool must either use_gpu or not"
    assert rp1.max_colocate_count == rp2.max_colocate_count, "Both RayResourcePool must has the same max_colocate_count"
    assert rp1.n_gpus_per_node == rp2.n_gpus_per_node, "Both RayResourcePool must has the same n_gpus_per_node"
    assert rp1.detached == rp2.detached, "Detached ResourcePool cannot be merged with non-detached ResourcePool"

    new_store = rp1.store + rp2.store

    merged = type(rp1)(new_store, rp1.use_gpu, f"{rp1.name_prefix}_{rp2.name_prefix}")
    merged.pgs = rp1.get_placement_groups() + rp2.get_placement_groups()

    return merged


class RayClassWithInitArgs(ClassWithInitArgs):
    """A wrapper class for Ray actors with initialization arguments.

    This class extends ClassWithInitArgs to provide additional functionality for
    configuring and creating Ray actors with specific resource requirements and
    scheduling strategies.
    """

    def __init__(self, cls, *args, **kwargs) -> None:
        # 如果传入的是 ActorOptionWrapper，保存它但也保存原始类
        if hasattr(cls, '__class__') and 'ActorOptionWrapper' in cls.__class__.__name__:
            self._actor_wrapper = cls  # 保存wrapper供后续使用
            # Ray没有直接暴露原始类，但我们可以通过创建新的remote来获取
            # 这是一个hack，但能工作
            import ray
            # 从模块中获取原始类名
            # ActorOptionWrapper的repr通常包含原始类名
            cls_repr = repr(cls)
            # 解析类名（这需要根据实际情况调整）
            # 临时解决方案：我们需要在调用时传入原始类
            raise ValueError(
                f"RayClassWithInitArgs received an ActorOptionWrapper instead of a class. "
                f"Please pass the original class, not the result of .options(). "
                f"Received: {cls_repr}"
            )
        
        super().__init__(cls, *args, **kwargs)
        self._options = {}
        self._additional_resource = {}

    def set_additional_resource(self, additional_resource):
        """Set additional resource requirements for the actor.

        Args:
            additional_resource: Dictionary specifying additional resource requirements
        """
        self._additional_resource = additional_resource

    def update_options(self, options: Dict):
        """Update the Ray actor creation options.

        Args:
            options: Dictionary of options to update
        """
        self._options.update(options)

    def __call__(self, placement_group, placement_group_bundle_idx, use_gpu: bool = True, num_gpus=1, sharing_with=None, device_name="cuda") -> Any:
        """Create and return a Ray actor with the configured options.

        Args:
            placement_group: Ray placement group for scheduling
            placement_group_bundle_idx: Index of the bundle in the placement group
            use_gpu: Whether to use GPU resources
            num_gpus: Number of GPUs to allocate
            sharing_with: Actor to share resources with
            device_name: Device for training

        Returns:
            A Ray actor handle with the configured options
        """
        if sharing_with is not None:
            target_node_id = ray.get(sharing_with.get_node_id.remote())
            cuda_visible_devices = ray.get(sharing_with.get_cuda_visible_devices.remote())
            options = {"scheduling_strategy": NodeAffinitySchedulingStrategy(node_id=target_node_id, soft=False)}
            return self.cls.options(**options).remote(*self.args, cuda_visible_devices=cuda_visible_devices, **self.kwargs)

        options = {"scheduling_strategy": PlacementGroupSchedulingStrategy(placement_group=placement_group, placement_group_bundle_index=placement_group_bundle_idx)}
        options.update(self._options)

        if use_gpu and device_name == "cuda":
            options["num_gpus"] = num_gpus
        if use_gpu and device_name == "npu":
            options["resources"] = {"NPU": num_gpus}

        if len(self._additional_resource) > 1:
            for k, v in self._additional_resource.items():
                options[k] = v

        # print("cls:", self.cls)
        # print("args: ", self.args)
        # print("kwargs: ", self.kwargs)
        return self.cls.options(**options).remote(*self.args, **self.kwargs)


class RayWorkerGroup(WorkerGroup):
    """A group of Ray workers that can be managed collectively.

    This class extends WorkerGroup to provide Ray-specific functionality for
    creating and managing groups of Ray actors with specific resource requirements
    and scheduling strategies.
    """

    def __init__(
        self,
        resource_pool: RayResourcePool = None,
        ray_cls_with_init: RayClassWithInitArgs = None,
        bin_pack: bool = True,
        name_prefix: str = None,
        detached=False,
        worker_names=None,
        worker_handles: List[ray.actor.ActorHandle] = None,
        ray_wait_register_center_timeout: int = 300,
        device_name="cuda",
        **kwargs,
    ) -> None:
        """Initialize a RayWorkerGroup.

        Args:
            resource_pool: Resource pool for worker allocation
            ray_cls_with_init: Class with initialization arguments for workers
            bin_pack: Whether to use strict bin packing for resource allocation
            name_prefix: Prefix for worker names
            detached: Whether workers should be detached
            worker_names: Names of existing workers to attach to
            ray_wait_register_center_timeout: Timeout for waiting on register center
            **kwargs: Additional keyword arguments
        """
        super().__init__(resource_pool=resource_pool, **kwargs)
        self.ray_cls_with_init = ray_cls_with_init
        self.name_prefix = get_random_string(length=6) if name_prefix is None else name_prefix
        self._ray_wait_register_center_timeout = ray_wait_register_center_timeout
        # Whether the WorkerGroup is a Colocate WorkerGroup created by FusedWorker.
        self.fused_worker_used = ray_cls_with_init.fused_worker_used
        # if a WorkerGroup is spawned from Colocate WorkerGroup, this indicates which sub-class is binded to this WorkerGroup.
        self.sub_cls_name = ""
        self.device_name = device_name
        self.profile_steps = kwargs.get("profile_steps", None)
        self.worker_nsight_options = kwargs.get("worker_nsight_options", None)
        if self.worker_nsight_options is not None and self.worker_nsight_options["capture-range-end"] is None:
            self.worker_nsight_options["capture-range-end"] = f"repeat-shutdown:{6 * len(self.profile_steps)}"

        if worker_names is not None and (not self.fused_worker_used):
            assert self._is_init_with_detached_workers
            self._worker_names = worker_names

        if self._is_init_with_detached_workers:
            self._init_with_detached_workers(worker_names=worker_names, worker_handles=worker_handles)
        else:
            self._init_with_resource_pool(resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init, bin_pack=bin_pack, detached=detached)

        if ray_cls_with_init is not None:
            self._bind_worker_method(self.ray_cls_with_init.cls, func_generator)

        self.wg_dict = None
        self.method_names = []

    def _is_worker_alive(self, worker: ray.actor.ActorHandle):
        """Check if a worker actor is still alive.

        Args:
            worker: Ray actor handle to check

        Returns:
            bool: True if the worker is alive, False otherwise
        """
        worker_state_dict = get_actor(worker._actor_id.hex())
        return worker_state_dict.get("state", "undefined") == "ALIVE" if worker_state_dict is not None else False

    def _init_with_detached_workers(self, worker_names, worker_handles):
        # ray.get_actor holds a weak reference to the actor, which causes actors garbage collected unexpectedly
        # if we only hold spawn RayWorkerGroup. By passing actor handle explicitly, spawn RayWorkerGroup have
        # strong reference to these actors.
        # https://github.com/ray-project/ray/pull/45699
        workers = worker_handles if worker_handles else [ray.get_actor(name=name) for name in worker_names]
        self._workers = workers
        self._world_size = len(worker_names)

    def _init_with_resource_pool(self, resource_pool, ray_cls_with_init, bin_pack, detached):
        """Initialize the worker group by creating new workers from a resource pool.

        Args:
            resource_pool: Resource pool for worker allocation
            ray_cls_with_init: Class with initialization arguments for workers
            bin_pack: Whether to use strict bin packing for resource allocation
            detached: Whether workers should be detached
        """
        use_gpu = resource_pool.use_gpu

        strategy = "PACK"
        if bin_pack:
            strategy = "STRICT_PACK"
        pgs = resource_pool.get_placement_groups(strategy=strategy, device_name=self.device_name)
        world_size = resource_pool.world_size
        self._world_size = world_size
        # cia.add_kwarg("_world_size", world_size)
        num_gpus = 1 / resource_pool.max_colocate_count

        rank = -1
        local_world_size = resource_pool.store[0]
        for pg_idx, pg in enumerate(sort_placement_group_by_node_ip(pgs)):
            assert local_world_size <= pg.bundle_count, f"when generating for {self.name_prefix}, for the "
            for local_rank in range(local_world_size):
                rank += 1

                # we pass in environment variable at option so that Worker can use environment variable to set
                env_vars = {
                    "WORLD_SIZE": str(world_size),
                    "RANK": str(rank),
                    "WG_PREFIX": self.name_prefix,
                    "WG_BACKEND": "ray",
                    "RAY_LOCAL_WORLD_SIZE": str(local_world_size),
                    "RAY_LOCAL_RANK": str(local_rank),
                }
                if rank != 0:
                    env_vars["MASTER_ADDR"] = self._master_addr
                    env_vars["MASTER_PORT"] = self._master_port

                import re

                cia_name = type(ray_cls_with_init.cls).__name__
                match = re.search(r"ActorClass\(([^)]+)\)", cia_name)  # ray.remote(Obj) -> "ActorClass(Obj)"
                cia_name = match.group(1) if match else cia_name  # "ActorClass(Obj)" -> "Obj"
                name = f"{self.name_prefix}{cia_name}_{pg_idx}:{local_rank}"  # e.g. Worker_2:5

                if self.profile_steps:
                    ray_cls_with_init.update_options(
                        {
                            "runtime_env": {
                                "env_vars": env_vars,
                                "nsight": self.worker_nsight_options,
                            },
                            "name": name,
                        }
                    )
                else:
                    ray_cls_with_init.update_options({"runtime_env": {"env_vars": env_vars}, "name": name})

                if detached:
                    ray_cls_with_init.update_options({"lifetime": "detached"})

                # create a worker
                worker = ray_cls_with_init(placement_group=pg, placement_group_bundle_idx=local_rank, use_gpu=use_gpu, num_gpus=num_gpus, device_name=self.device_name)
                self._workers.append(worker)
                self._worker_names.append(name)

                if rank == 0:
                    register_center_actor = None
                    actor_name = f"{self.name_prefix}_register_center"
                    start_time = time.time()

                    while time.time() - start_time < self._ray_wait_register_center_timeout:
                        if actor_name in list_named_actors():
                            register_center_actor = ray.get_actor(actor_name)
                            break

                        elapsed = int(time.time() - start_time)
                        if elapsed % 30 == 0:
                            logging.warning(
                                "Waiting for register center actor %s to be ready. Elapsed time: %s seconds out of %s seconds.",
                                actor_name,
                                elapsed,
                                self._ray_wait_register_center_timeout,
                            )
                        time.sleep(1)

                    if register_center_actor is None:
                        raise TimeoutError(
                            f"Failed to get register_center_actor {actor_name} "
                            f"in {list_named_actors(all_namespaces=True)} "
                            f"for {self._ray_wait_register_center_timeout} seconds. "
                            "Ensure that any lingering Ray resources from previous "
                            "runs are cleaned up (e.g., by restarting the Ray cluster), "
                            "or adjust the waiting time by modifying the config "
                            "`trainer.ray_wait_register_center_timeout`."
                        )

                    rank_zero_info = ray.get(register_center_actor.get_rank_zero_info.remote())
                    self._master_addr, self._master_port = rank_zero_info["MASTER_ADDR"], rank_zero_info["MASTER_PORT"]
                    # print(f"rank_zero_info: {rank_zero_info}")
                    # print(f"master_addr: {self._master_addr}, master_port: {self._master_port}")

    @property
    def worker_names(self):
        return self._worker_names

    @classmethod
    def from_detached(
        cls,
        name_prefix=None,
        worker_names=None,
        worker_handles=None,
        ray_cls_with_init=None,
        **kwargs,
    ):
        """Create a worker group from existing detached workers.

        Args:
            name_prefix: Prefix for worker names
            worker_names: Names of existing workers to attach to
            ray_cls_with_init: Class with initialization arguments for workers

        Returns:
            A new RayWorkerGroup instance
        """
        worker_group = cls(resource_pool=None, ray_cls_with_init=ray_cls_with_init, name_prefix=name_prefix, worker_names=worker_names, worker_handles=worker_handles, **kwargs)
        return worker_group

    def spawn(self, prefix_set):
        """Spawn to a dictionary of worker groups, each with a subset of method with prefix.

        Args:
            prefix_set: Set of prefixes to create worker groups for

        Returns:
            Dictionary of worker groups keyed by prefix
        """
        if self.fused_worker_used:
            return self.spawn_fused(prefix_set)

        def _rebind_actor_methods(worker_group, actor_name):
            prefix: str = actor_name + "_"
            for method_name in dir(worker_group):
                if method_name.startswith(prefix):
                    # only valid when Python >= 3.9
                    original_method_name = method_name.removeprefix(prefix)
                    method = getattr(worker_group, method_name)
                    setattr(worker_group, original_method_name, method)

        new_worker_group_dict = {}
        for prefix in prefix_set:
            new_worker_group = self.from_detached(
                name_prefix=self.name_prefix,
                worker_names=self._worker_names,
                worker_handles=self._workers,
                ray_cls_with_init=self.ray_cls_with_init,
                profile_steps=self.profile_steps,
                worker_nsight_options=self.worker_nsight_options,
            )

            _rebind_actor_methods(new_worker_group, prefix)
            new_worker_group_dict[prefix] = new_worker_group
        return new_worker_group_dict

    def spawn_fused(self, prefix_set):
        """Create a dictionary of worker groups for fused workers.

        Args:
            prefix_set: Set of prefixes to create worker groups for

        Returns:
            Dictionary of worker groups keyed by prefix
        """
        wg_dict = dict()
        for key in prefix_set:
            new_wg = deepcopy(self)
            new_wg._bind_worker_method(self.ray_cls_with_init.cls.raw_cls_dict[key], func_generator)
            new_wg.sub_cls_name = key
            wg_dict[key] = new_wg
        return wg_dict

    def fuse(self, prefix_set):
        """Fuse multiple worker groups into the current worker group.

        Args:
            prefix_set: Set of prefixes to fuse into the worker group
        """
        if self.wg_dict is None:
            self.wg_dict = self.spawn(prefix_set)
        for role_name, role_wg in self.wg_dict.items():
            setattr(self, role_name, role_wg)
        self.method_names = self._bind_worker_method(self.ray_cls_with_init.cls, func_generator)

    def _execute_remote_single_worker(self, worker, method_name: str, *args, **kwargs):
        """Execute a method on a single worker remotely.

        Args:
            worker: The worker actor handle
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            Remote object reference to the method execution
        """
        if self.fused_worker_used and method_name not in self.method_names:
            remote_call = getattr(worker, self.fused_worker_execute_fn_name)
            return remote_call.remote(f"{self.sub_cls_name}_fwmn_{method_name}", *args, **kwargs)
        # fused worker not used
        remote_call = getattr(worker, method_name)
        return remote_call.remote(*args, **kwargs)

    def execute_rank_zero_sync(self, method_name: str, *args, **kwargs):
        """Execute a method on rank zero worker synchronously.

        Args:
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            Result of the method execution
        """
        return ray.get(self.execute_rank_zero_async(method_name, *args, **kwargs))

    def execute_rank_zero_async(self, method_name: str, *args, **kwargs):
        """Execute a method on rank zero worker asynchronously.

        Args:
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            Remote object reference to the method execution
        """
        return self._execute_remote_single_worker(self._workers[0], method_name, *args, **kwargs)

    def execute_rank_zero(self, method_name: str, *args, **kwargs):
        """Alias for execute_rank_zero_async.

        Args:
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            Remote object reference to the method execution
        """
        return self.execute_rank_zero_async(method_name, *args, **kwargs)

    def execute_all(self, method_name: str, *args, **kwargs):
        """Alias for execute_all_async.

        Args:
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            List of remote object references to the method executions
        """
        return self.execute_all_async(method_name, *args, **kwargs)

    def execute_all_sync(self, method_name: str, *args, **kwargs):
        """Execute a method on all workers synchronously.

        Args:
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            List of results from all workers
        """
        return ray.get(self.execute_all_async(method_name, *args, **kwargs))

    def execute_all_async(self, method_name: str, *args, **kwargs):
        """Execute a method on all workers asynchronously.

        Args:
            method_name: Name of the method to execute
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method

        Returns:
            List of remote object references to the method executions
        """
        # Here, we assume that if all arguments in args and kwargs are lists,
        # and their lengths match len(self._workers), we'll distribute each
        # element in these lists to the corresponding worker
        # print(f"execute_all_async: method {method_name}({args}, {kwargs})")
        length = len(self._workers)
        if all(isinstance(arg, list) for arg in args) and all(isinstance(kwarg, list) for kwarg in kwargs.values()):
            if all(len(arg) == length for arg in args) and all(len(kwarg) == length for kwarg in kwargs.values()):
                # print(f"splitting args and kwargs into {length} shards")
                result = []
                for i in range(length):
                    sliced_args = tuple(arg[i] for arg in args)
                    sliced_kwargs = {k: v[i] for k, v in kwargs.items()}
                    result.append(self._execute_remote_single_worker(self._workers[i], method_name, *sliced_args, **sliced_kwargs))
                return result

        return [self._execute_remote_single_worker(worker, method_name, *args, **kwargs) for worker in self._workers]

    def init_model(self):
        """Initialize the model in all workers.
        
        This method calls init_model on all workers in the group.
        
        Returns:
            List of results from all workers, or None if method doesn't exist
        """
        try:
            # 使用现有的execute_all_sync方法在所有worker上执行init_model
            return self.execute_all_sync('init_model')
        except AttributeError as e:
            # 如果worker没有init_model方法，记录警告但不报错
            print(f"Warning: Workers in {self.name_prefix} don't have init_model method: {e}")
            return None
        except Exception as e:
            # 捕获其他可能的错误
            print(f"Warning: Failed to initialize models in {self.name_prefix}: {e}")
            return None
    
    def generate_sequences(self, *args, **kwargs):
        """Generate sequences using all workers.
        
        This method delegates to execute_all_sync with 'generate_sequences' method name.
        """
        return self.execute_all_sync('generate_sequences', *args, **kwargs)
    
    def compute_log_prob(self, *args, **kwargs):
        """Compute log probabilities using all workers."""
        return self.execute_all_sync('compute_log_prob', *args, **kwargs)
    
    def compute_ref_log_prob(self, *args, **kwargs):
        """Compute reference log probabilities using all workers."""
        return self.execute_all_sync('compute_ref_log_prob', *args, **kwargs)
    
    def compute_values(self, *args, **kwargs):
        """Compute values using all workers."""
        return self.execute_all_sync('compute_values', *args, **kwargs)
    
    def update_actor(self, *args, **kwargs):
        """Update actor using all workers."""
        return self.execute_all_sync('update_actor', *args, **kwargs)
    
    def update_critic(self, *args, **kwargs):
        """Update critic using all workers."""
        return self.execute_all_sync('update_critic', *args, **kwargs)
    
    def save_checkpoint(self, *args, **kwargs):
        """Save checkpoint using rank zero worker."""
        return self.execute_rank_zero_sync('save_checkpoint', *args, **kwargs)
    
    def load_checkpoint(self, *args, **kwargs):
        """Load checkpoint using all workers."""
        return self.execute_all_sync('load_checkpoint', *args, **kwargs)
    
    def compute_rm_score(self, *args, **kwargs):
        """Compute reward model score using all workers."""
        return self.execute_all_sync('compute_rm_score', *args, **kwargs)
    
    
    @property
    def master_address(self):
        return self._master_addr

    @property
    def master_port(self):
        return self._master_port

    @property
    def workers(self):
        return self._workers

    @property
    def world_size(self):
        return self._world_size


"""
Utilities that enables creating workers inside the same ray.Actor,
with code written in separate ray.Actors.
"""


# deprecated, switching to FusedWorker
def _bind_workers_method_to_parent(cls, key, user_defined_cls):
    """
    Binds the methods of each worker to the WorkerDict.
    Note that we only bind public methods that are decorated by register
    """

    for method_name in dir(user_defined_cls):
        try:
            method = getattr(user_defined_cls, method_name)
            assert callable(method), f"{method_name} in {user_defined_cls} is not callable"
        except Exception:
            # if it is a property, it will fail because Class doesn't have instance property
            continue

        if hasattr(method, MAGIC_ATTR):

            def generate_function(name, key=key):
                def func(self, *args, **kwargs):
                    # dispatch to the actual worker
                    return getattr(self.worker_dict[key], name)(*args, **kwargs)

                async def async_func(self, *args, **kwargs):
                    # dispatch to the actual worker
                    return await getattr(self.worker_dict[key], name)(*args, **kwargs)

                wrapper = async_func if inspect.iscoroutinefunction(method) else func  # noqa: B023

                return wrapper

            func = generate_function(method_name)
            # pass MAGIC_ATTR for outer worker group
            attrs = getattr(method, MAGIC_ATTR)
            setattr(func, MAGIC_ATTR, attrs)
            try:
                # bind direct rollout method to class without prefix
                if attrs["dispatch_mode"] == Dispatch.DIRECT_ROLLOUT_METHOD and "rollout" in key:
                    assert not hasattr(cls, method_name), f"conflict direct rollout method {method_name} with role {key}"
                    setattr(cls, method_name, func)
                    print(f"bind role {key} method {method_name} to class {cls}")
                else:
                    method_name_with_prefix = key + "_" + method_name
                    setattr(cls, method_name_with_prefix, func)
            except Exception as e:
                raise ValueError(f"Fail to set method_name {method_name}") from e


def _unwrap_ray_remote(cls):
    """Unwrap Ray remote decorator to get the original class"""
    # 处理 RayClassWithInitArgs
    if hasattr(cls, 'cls'):
        cls = cls.cls
    
    # 处理 ActorOptionWrapper
    while hasattr(cls, '_original_class'):
        cls = cls._original_class
    
    # 处理其他包装
    if hasattr(cls, '__wrapped__'):
        return cls.__wrapped__
    elif hasattr(cls, '_cls'):
        return cls._cls
    
    # 如果都没有，返回原始类
    return cls



def _determine_fsdp_megatron_base_class(mros: List):
    """
    - megatron: base class should be MegatronWorker
    - fsdp: base class should be Worker
    """
    # 遍历所有 MRO 列表
    for mro in mros:
        # 在每个 MRO 中查找 Worker 或 MegatronWorker
        for cls in mro:
            if cls.__name__ == "MegatronWorker":
                return cls
            if cls.__name__ == "Worker":
                return cls
    
    # 如果在所有 MRO 中都没找到，使用默认的 Worker
    from verl.single_controller.base import Worker
    return Worker


# deprecated, switching to FusedWorker
def create_colocated_worker_cls(class_dict: dict[str, RayClassWithInitArgs]):
    """
    This function should return a class instance that delegates the calls to every
    cls in cls_dict
    """
    
    # 在函数开始就导入Worker，避免UnboundLocalError
    from verl.single_controller.base import Worker
    
    def get_original_class_from_ray_wrapper(wrapped_cls):
        """从Ray包装器中获取原始类"""
        
        # 如果已经是类，直接返回
        if isinstance(wrapped_cls, type) and 'ActorOptionWrapper' not in wrapped_cls.__name__:
            return wrapped_cls
        
        # ActorOptionWrapper的特殊处理
        # 检查私有属性（使用__dict__）
        if hasattr(wrapped_cls, '__dict__'):
            for key, value in wrapped_cls.__dict__.items():
                if isinstance(value, type):
                    print(f"Found class in __dict__['{key}']: {value}")
                    return value
        
        # 检查所有属性，包括私有的
        for attr_name in dir(wrapped_cls):
            try:
                attr_value = getattr(wrapped_cls, attr_name)
                if isinstance(attr_value, type) and attr_value.__module__ not in ['builtins', 'ray.actor']:
                    print(f"Found class at attribute '{attr_name}': {attr_value}")
                    return attr_value
            except:
                continue
        
        # 检查remote方法的闭包
        if hasattr(wrapped_cls, 'remote'):
            remote_method = wrapped_cls.remote
            if hasattr(remote_method, '__closure__') and remote_method.__closure__:
                for cell in remote_method.__closure__:
                    try:
                        cell_contents = cell.cell_contents
                        if isinstance(cell_contents, type):
                            print(f"Found class in remote closure: {cell_contents}")
                            return cell_contents
                        # 如果cell_contents本身也是一个包装器，递归检查
                        if hasattr(cell_contents, '__dict__'):
                            for key, value in cell_contents.__dict__.items():
                                if isinstance(value, type):
                                    print(f"Found class in closure.__dict__['{key}']: {value}")
                                    return value
                    except:
                        continue
        
        # 检查bind方法的闭包
        if hasattr(wrapped_cls, 'bind'):
            bind_method = wrapped_cls.bind
            if hasattr(bind_method, '__closure__') and bind_method.__closure__:
                for cell in bind_method.__closure__:
                    try:
                        cell_contents = cell.cell_contents
                        if isinstance(cell_contents, type):
                            print(f"Found class in bind closure: {cell_contents}")
                            return cell_contents
                    except:
                        continue
        
        # 使用inspect模块深入检查
        import inspect
        
        # 获取所有成员，包括私有的
        all_members = inspect.getmembers(wrapped_cls)
        for name, obj in all_members:
            if isinstance(obj, type) and obj.__name__ not in ['type', 'object', 'ActorOptionWrapper']:
                print(f"Found class via inspect at '{name}': {obj}")
                return obj
        
        # 检查ActorOptionWrapper类本身的属性
        wrapper_type = type(wrapped_cls)
        if hasattr(wrapper_type, '__init__'):
            init_method = wrapper_type.__init__
            if hasattr(init_method, '__closure__') and init_method.__closure__:
                for cell in init_method.__closure__:
                    try:
                        cell_contents = cell.cell_contents
                        if isinstance(cell_contents, type):
                            print(f"Found class in __init__ closure: {cell_contents}")
                            return cell_contents
                    except:
                        continue
        
        # 最后的尝试：使用gc模块查找引用
        import gc
        for obj in gc.get_referents(wrapped_cls):
            if isinstance(obj, type) and obj.__module__ not in ['builtins', 'ray.actor', 'typing']:
                print(f"Found class via gc.get_referents: {obj}")
                return obj
        
        # 如果所有方法都失败了，抛出详细错误
        raise ValueError(
            f"Cannot extract original class from {wrapped_cls}. "
            f"Type: {type(wrapped_cls)}, "
            f"Dir: {dir(wrapped_cls)}, "
            f"Dict: {wrapped_cls.__dict__ if hasattr(wrapped_cls, '__dict__') else 'No __dict__'}"
        )
    
    cls_dict = {}
    init_args_dict = {}
    
    # 首先，让我们看看是否可以使用FusedWorker方法
    # 检查是否应该使用create_colocated_worker_cls_fused
    all_have_fused_attr = all(
        hasattr(cls_wrapper, 'fused_worker_used') and cls_wrapper.fused_worker_used 
        for cls_wrapper in class_dict.values()
    )
    
    if all_have_fused_attr:
        # 如果所有的类都标记为使用fused worker，使用新的方法
        print("Using fused worker approach")
        return create_colocated_worker_cls_fused(class_dict)
    
    # 收集所有MRO以确定基类
    mro_list = []
    successfully_unwrapped = {}
    
    for key, cls_wrapper in class_dict.items():
        try:
            # 首先展开 RayClassWithInitArgs
            if hasattr(cls_wrapper, 'cls'):
                wrapped_cls = cls_wrapper.cls
                
                print(f"Attempting to unwrap {key}: type={type(wrapped_cls)}")
                
                # 从Ray wrapper中获取原始类
                actual_cls = get_original_class_from_ray_wrapper(wrapped_cls)
                
                print(f"Successfully unwrapped {key} to: {actual_cls}")
                
                # 保存成功解包的类
                successfully_unwrapped[key] = actual_cls
                
                # 获取 MRO
                if hasattr(actual_cls, '__mro__'):
                    mro_list.append(actual_cls.__mro__)
                    print(f"Found MRO for {key}: {[c.__name__ for c in actual_cls.__mro__]}")
                else:
                    print(f"Warning: Class {actual_cls} for {key} has no __mro__")
                    
        except Exception as e:
            print(f"Error processing {key}: {e}")
            import traceback
            traceback.print_exc()
            
            # 如果无法解包，尝试直接使用wrapped_cls
            # 这可能意味着我们需要使用不同的方法
            if hasattr(cls_wrapper, 'cls'):
                wrapped_cls = cls_wrapper.cls
                # 尝试直接使用，假设它是一个可以被ray.remote调用的对象
                successfully_unwrapped[key] = wrapped_cls
                print(f"Using wrapped class directly for {key}")
    
    # 如果没有成功解包任何类，尝试使用FusedWorker方法
    if not successfully_unwrapped:
        print("No classes successfully unwrapped, trying fused worker approach")
        return create_colocated_worker_cls_fused(class_dict)
    
    # 确定基类
    if not mro_list:
        print("Warning: No MRO found, using default Worker class")
        worker_cls = Worker
    else:
        worker_cls = _determine_fsdp_megatron_base_class(mro_list)
    
    # 验证worker_cls确实是Worker的子类
    if not issubclass(worker_cls, Worker):
        print(f"Warning: worker_cls {worker_cls} is not a subclass of Worker, using default Worker")
        worker_cls = Worker
    
    print(f"colocated worker base class {worker_cls}")

    # 处理每个类
    for key, cls_wrapper in class_dict.items():
        if key in successfully_unwrapped:
            cls_dict[key] = successfully_unwrapped[key]
            init_args_dict[key] = {"args": cls_wrapper.args, "kwargs": cls_wrapper.kwargs}
        else:
            print(f"Warning: Could not process {key}, skipping")

    if not cls_dict:
        raise ValueError("No classes could be successfully processed")

    assert cls_dict.keys() == init_args_dict.keys()

    # TODO: create a class with customizable name
    class WorkerDict(worker_cls):
        def __init__(self):
            super().__init__()
            self.worker_dict = {}
            for key, user_defined_cls in cls_dict.items():
                print(f"Creating worker for {key}")
                
                # 如果user_defined_cls是ActorOptionWrapper，我们需要特殊处理
                if 'ActorOptionWrapper' in str(type(user_defined_cls)):
                    # 这是一个wrapped class，我们需要用remote方法来创建实例
                    # 但在这里我们不能这样做，因为我们需要原始类
                    raise ValueError(f"Cannot instantiate ActorOptionWrapper for {key}")
                
                # 直接实例化类而不使用remote
                with patch.dict(os.environ, {"DISABLE_WORKER_INIT": "1"}):
                    try:
                        self.worker_dict[key] = user_defined_cls(
                            *init_args_dict[key].get("args", ()), 
                            **init_args_dict[key].get("kwargs", {})
                        )
                        print(f"Successfully created worker for {key}")
                    except Exception as e:
                        print(f"Error creating worker for {key}: {e}")
                        import traceback
                        traceback.print_exc()
                        raise

    # now monkey-patch the methods from inner class to WorkerDict
    for key, user_defined_cls in cls_dict.items():
        _bind_workers_method_to_parent(WorkerDict, key, user_defined_cls)

    remote_cls = ray.remote(WorkerDict)
    remote_cls = RayClassWithInitArgs(cls=remote_cls)
    return remote_cls








FusedWorkerCLSName = "FusedWorker"


def create_colocated_worker_raw_cls(class_dict: dict[str, RayClassWithInitArgs]):
    """
    This function returns a FusedWorker class.
    """
    # 提取原始类 - 关键修改在这里
    raw_cls_dict = {}
    for cls_name, cia in class_dict.items():
        # RayClassWithInitArgs 中的 cls 可能是 ActorOptionWrapper
        cls = cia.cls
        
        # 尝试从Ray的装饰器中获取原始类
        if hasattr(cls, '__ray_metadata__'):
            # Ray 2.x 的方式
            actual_cls = cls.__ray_metadata__.modified_class
        elif hasattr(cls, '_ray_class_dict') and 'cls' in cls._ray_class_dict:
            # 旧版本Ray的方式
            actual_cls = cls._ray_class_dict['cls']
        elif hasattr(cls, '__wrapped__'):
            # 标准Python装饰器
            actual_cls = cls.__wrapped__
        else:
            # 如果都不行，说明类已经被包装成ActorOptionWrapper了
            # 这种情况下，我们需要通过其他方式获取原始类
            # 最简单的方法是：要求调用者传入原始类
            print(f"Warning: Cannot extract original class for {cls_name}, using as-is")
            actual_cls = cls
        
        raw_cls_dict[cls_name] = actual_cls
    
    init_args_dict = {cls_name: cia.args for cls_name, cia in class_dict.items()}
    init_kwargs_dict = {cls_name: cia.kwargs for cls_name, cia in class_dict.items()}
    cls_names = list(class_dict.keys())

    # FusedWorker_Actor_Critic
    class_name_renamed = "_".join([FusedWorkerCLSName] + cls_names)

    class FusedWorker(Worker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cls_names = cls_names
            self.raw_cls_dict = raw_cls_dict
            self.init_args_dict = init_args_dict
            self.init_kwargs_dict = init_kwargs_dict
            self.fused_worker_dict = {}

            for cls_name, udc, ud_args, ud_kwargs in zip(
                self.cls_names, 
                self.raw_cls_dict.values(), 
                self.init_args_dict.values(), 
                self.init_kwargs_dict.values()
            ):
                with patch.dict(os.environ, {"DISABLE_WORKER_INIT": "1"}):
                    # 检查udc是否可调用
                    if not callable(udc):
                        # 如果不可调用，说明是ActorOptionWrapper
                        # 需要特殊处理
                        raise TypeError(
                            f"Class {cls_name} is not callable. "
                            f"This usually means it's an ActorOptionWrapper. "
                            f"Please ensure the original class is passed, not the .options() result. "
                            f"Type: {type(udc)}"
                        )
                    
                    udc._get_ray_actor_cls_name = lambda x, name_renamed=class_name_renamed: name_renamed
                    udc._get_ray_method_prefix = lambda x, name_prefixed=cls_name: f"{name_prefixed}_"
                    # 实例化原始类
                    self.fused_worker_dict[cls_name] = udc(*ud_args, **ud_kwargs)
                    setattr(self, cls_name, self.fused_worker_dict[cls_name])

            # injecting fused_worker to each sub worker so they can be aware of existence of each other
            for _, worker in self.fused_worker_dict.items():
                setattr(worker, Worker.fused_worker_attr_name, self.fused_worker_dict)

        def _fuw_execute(self, method_name: str, *args, **kwargs):
            # for fused_worker, method_name is in a form of "{cls_name}_fwmn_{method_name}"
            # where fwmn stands "fused worker method name"
            names = method_name.split("_fwmn_")
            cls_name = names[0]
            method_name = names[1]

            assert cls_name in self.fused_worker_dict, f"calling {cls_name}'s {method_name}, but {cls_name} not in fused_worker_dict"
            udc_method = getattr(self.fused_worker_dict[cls_name], method_name)
            return udc_method(*args, **kwargs)

    renamed_fused_worker_cls = type(class_name_renamed, (FusedWorker,), {})
    renamed_fused_worker_cls.is_fused_worker = True
    renamed_fused_worker_cls.raw_cls_dict = raw_cls_dict

    return renamed_fused_worker_cls




def create_colocated_worker_cls_fused(class_dict: dict[str, RayClassWithInitArgs]):
    """
    This function returns a RayClassWithInitArgs instance of FusedWorker, which is an replacement
    of `create_colocated_worker_cls`. WorkerGroup constructed using this class will be a colocated
    WorkerGroup, which will be referenced as `ColocateWorkerGroup` below.

    `ColocateWorkerGroup.spawn(prefix_set)`
        returns a dict of WorkerGroup {"class_name": WorkerGroup}, WorkerGroup in this dict will
        have methods of underlying class `class_name` attached.

    `ColocateWorkerGroup.fuse(prefix_set)`
        After executing this function, `ColocateWorkerGroup.{class_name}` will return WorkerGroup
        with methods of underlying class `class_name` attached.
    """
    raw_colocated_worker_cls = create_colocated_worker_raw_cls(class_dict)

    remote_cls = ray.remote(raw_colocated_worker_cls)
    cia = RayClassWithInitArgs(cls=remote_cls)
    cia.fused_worker_used = True

    return cia
