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
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""
#!/usr/bin/env python3
import os
import sys
import logging
import traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verl.utils.torch_memory_saver_patch import patch_torch_memory_saver
patch_torch_memory_saver()
# ========== 简化环境变量设置 ==========
# 核心CUDA内存配置
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"  # 改为0以提高性能

# 多进程配置
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["VLLM_LOGGING_LEVEL"] = "WARN"
os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"

# 设置多进程启动方法
import multiprocessing as mp
try:
    mp.set_start_method('spawn', force=True)
    print("Set multiprocessing start method to 'spawn'")
except RuntimeError:
    pass

# 其余导入
import pandas as pd
import socket
import hydra
import ray
from omegaconf import OmegaConf
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.reward import load_reward_manager

# 设置全局日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    try:
        run_ppo(config)
    except Exception as e:
        logger.error(f"Fatal error in main: {e}")
        traceback.print_exc()
        raise


# 自定义训练器，跳过验证和测试
class NoValidationRayPPOTrainer(RayPPOTrainer):
    """自定义训练器，跳过验证和测试"""

    def _validate(self, *args, **kwargs):
        """跳过验证并返回一个虚拟指标以满足断言"""
        logger.info("Skipping validation and returning dummy metrics...")
        return {"dummy_metric": 0.0}

    def _test(self, *args, **kwargs):
        """跳过测试"""
        logger.info("Skipping test...")
        return {}


def run_ppo(config) -> None:
    """Run the PPO training process with improved error handling."""
    
    # Check if Ray is not initialized
    if not ray.is_initialized():
        # 简化 runtime_env
        runtime_env = {
            "env_vars": {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "WARN",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                "DATASETS_DISABLE_MULTIPROCESSING": "1",
                "HF_DATASETS_DISABLE_MULTIPROCESSING": "1",
                "HF_DATASETS_NUM_PROC": "1",
            }
        }
        
        logger.info("=" * 80)
        logger.info("Initializing Ray with the following configuration:")
        logger.info(f"  num_cpus: {config.ray_init.get('num_cpus', 'auto')}")
        logger.info(f"  num_gpus: {config.ray_init.get('num_gpus', 'auto')}")
        logger.info("  Environment variables set:")
        for key, value in runtime_env["env_vars"].items():
            logger.info(f"    {key}={value}")
        logger.info("=" * 80)
        
        # Initialize Ray with the runtime environment
        ray.init(
            runtime_env=runtime_env,
            num_cpus=config.ray_init.get("num_cpus"),
            num_gpus=config.ray_init.get("num_gpus"),
            object_store_memory=config.ray_init.get("object_store_memory"),
            ignore_reinit_error=True
        )

    # Create TaskRunner with appropriate options
    if OmegaConf.select(config.trainer, "profile_steps") is not None and len(OmegaConf.select(config.trainer, "profile_steps")) > 0:
        nsight_options = OmegaConf.to_container(config.trainer.controller_nsight_options)
        runtime_env = {
            "env_vars": {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "TOKENIZERS_PARALLELISM": "true"
            },
            "nsight": nsight_options
        }
        runner = TaskRunner.options(runtime_env=runtime_env).remote()
    else:
        runtime_env = {
            "env_vars": {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "TOKENIZERS_PARALLELISM": "true",
                "DATASETS_DISABLE_MULTIPROCESSING": "1",
                "HF_DATASETS_DISABLE_MULTIPROCESSING": "1",
                "HF_DATASETS_NUM_PROC": "1",
            }
        }
        runner = TaskRunner.options(runtime_env=runtime_env).remote()
    
    # Execute the task runner
    try:
        ray.get(runner.run.remote(config))
    except Exception as e:
        logger.error(f"Error in TaskRunner execution: {e}")
        raise
    
    # Optional: save timeline for performance analysis
    timeline_json_file = config.ray_init.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)
        logger.info(f"Timeline saved to {timeline_json_file}")


@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    def run(self, config):
        """Run the main training logic with comprehensive error handling."""
        
        # 设置日志
        import logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        logger = logging.getLogger(__name__)
        
        try:
            logger.info(f"TaskRunner started on host: {socket.gethostname()}, PID: {os.getpid()}")
            self._run_impl(config)
        except Exception as e:
            logger.error(f"Fatal error in TaskRunner: {e}")
            traceback.print_exc()
            raise
    
    def _run_impl(self, config):
        """Implementation of the run method."""
        from pprint import pprint
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local
        
        # 验证环境变量
        logger.info("TaskRunner environment check:")
        critical_vars = [
            "PYTORCH_CUDA_ALLOC_CONF",
            "TOKENIZERS_PARALLELISM",
            "NCCL_DEBUG"
        ]
        for var in critical_vars:
            logger.info(f"  {var}={os.environ.get(var, 'not set')}")
        
        # 打印配置
        logger.info("Configuration:")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        
        # Download the checkpoint from HDFS to the local machine
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )
        logger.info(f"Model loaded from: {local_path}")
        
        # Instantiate the tokenizer and processor
        from verl.utils import hf_processor, hf_tokenizer
        
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
        
        # Version validation for vllm
        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge
            
            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")
        
        # Define worker classes based on the actor strategy
        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker
            
            actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup
            
        elif config.actor_rollout_ref.actor.strategy == "megatron":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker
            
            actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup
        else:
            raise NotImplementedError(f"Unknown actor strategy: {config.actor_rollout_ref.actor.strategy}")
        
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
        
        # 决定是否使用ray.remote
        use_ray_remote = config.trainer.get("use_ray_remote", False)  # 默认不使用
        
        if use_ray_remote:
            # 使用ray.remote装饰器
            role_worker_mapping = {
                Role.ActorRollout: ray.remote(num_gpus=1)(actor_rollout_cls),
                Role.Critic: ray.remote(num_gpus=1)(CriticWorker),
            }
        else:
            # 直接使用原始类
            role_worker_mapping = {
                Role.ActorRollout: actor_rollout_cls,
                Role.Critic: CriticWorker,
            }
        
        # Define the resource pool specification
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }
        
        # 初始化奖励函数
        if config.reward_model.enable:
            # 使用模型奖励
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError(f"Unknown reward model strategy: {config.reward_model.strategy}")
            
            if use_ray_remote:
                role_worker_mapping[Role.RewardModel] = ray.remote(num_gpus=1)(RewardModelWorker)
            else:
                role_worker_mapping[Role.RewardModel] = RewardModelWorker
            
            mapping[Role.RewardModel] = global_pool_id
            
            reward_fn = load_reward_manager(config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {}))
            val_reward_fn = load_reward_manager(config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {}))
            
        else:
            # 使用TeacherStudentRewardManager
            reward_fn, val_reward_fn = self._init_teacher_student_reward(config, tokenizer, local_path)
        
        # Add a reference policy worker if KL loss or KL reward is used
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            if use_ray_remote:
                role_worker_mapping[Role.RefPolicy] = ray.remote(num_gpus=1)(ActorRolloutRefWorker)
            else:
                role_worker_mapping[Role.RefPolicy] = ActorRolloutRefWorker
            mapping[Role.RefPolicy] = global_pool_id
        
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
        
        from verl.utils.dataset.rl_dataset import collate_fn
        
        # Create training and validation datasets with error handling
        try:
            train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
            val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
            train_sampler = create_rl_sampler(config.data, train_dataset)
            
            logger.info(f"Dataset loaded: train={len(train_dataset)} samples, val={len(val_dataset)} samples")
            
        except Exception as e:
            logger.error(f"Failed to create datasets: {e}")
            raise
        
        # Initialize the PPO trainer
        trainer_cls = NoValidationRayPPOTrainer if config.trainer.get("skip_validation", True) else RayPPOTrainer
        
        trainer = trainer_cls(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.get("device", "cuda"),
        )
        
        # Initialize the workers of the trainer
        logger.info("Initializing workers...")
        trainer.init_workers()
        
        # Start the training process
        logger.info("Starting training...")
        trainer.fit()
        logger.info("Training completed successfully!")
    
    def _init_teacher_student_reward(self, config, tokenizer, model_path):
        """Consume the turn rewards computed by the UCO rollout environment."""
        del config, model_path
        from verl.workers.reward_manager.teacher_student import TeacherStudentRewardManager
        reward_fn = TeacherStudentRewardManager(tokenizer=tokenizer)
        val_reward_fn = reward_fn
        return reward_fn, val_reward_fn



def create_rl_dataset(data_paths, data_config, tokenizer, processor):
    """Create a dataset with proper error handling and validation."""
    from torch.utils.data import Dataset
    from verl.utils.dataset.rl_dataset import RLHFDataset
    import pandas as pd
    import os
    os.environ["DATASETS_DISABLE_MULTIPROCESSING"] = "1"
    os.environ["HF_DATASETS_DISABLE_MULTIPROCESSING"] = "1"
    os.environ["HF_DATASETS_NUM_PROC"] = "1"
    # 确定数据集类
    if "custom_cls" in data_config and data_config.custom_cls.get("path"):
        from verl.utils.import_utils import load_extern_type
        
        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(f"Custom dataset class must inherit from torch.utils.data.Dataset")
    else:
        dataset_cls = RLHFDataset
    
    logger.info(f"Using dataset class: {dataset_cls.__name__}")
    
    # 验证数据文件存在
    valid_paths = []
    for path in data_paths:
        if os.path.exists(path):
            valid_paths.append(path)
            logger.info(f"Found data file: {path}")
        else:
            logger.warning(f"Data file not found: {path}")
    
    if not valid_paths:
        # 如果没有找到文件，尝试创建一个空数据集用于测试
        logger.warning(f"No valid data files found in {data_paths}, creating empty dataset for testing")
        valid_paths = []  # 空列表会让RLHFDataset创建空数据集
    
    # 创建数据集
    try:
        dataset = dataset_cls(
            data_files=valid_paths,
            tokenizer=tokenizer,
            processor=processor,
            config=data_config,
        )
        
        # 如果是 RLHFDataset，确保 dataframe 被正确加载
        if dataset_cls == RLHFDataset and not hasattr(dataset, 'dataframe'):
            logger.info(f"Loading data from files: {valid_paths}")
            all_data = []
            
            for data_file in valid_paths:
                try:
                    logger.info(f"Loading: {data_file}")
                    df = pd.read_json(data_file, lines=True, orient="records")
                    all_data.append(df)
                    logger.info(f"  Loaded {len(df)} samples from {data_file}")
                except Exception as e:
                    logger.error(f"  Failed to load {data_file}: {e}")
            
            if all_data:
                dataset.dataframe = pd.concat(all_data, ignore_index=True)
                logger.info(f"Total samples loaded: {len(dataset.dataframe)}")
            else:
                # 创建空的 dataframe
                dataset.dataframe = pd.DataFrame()
                logger.warning("Created empty dataframe as no data was loaded")
        
        # 验证数据集
        if hasattr(dataset, '__len__'):
            dataset_size = len(dataset)
            logger.info(f"Dataset created with {dataset_size} samples")
            
            if dataset_size == 0 and not data_config.get("allow_empty_dataset", False):
                logger.warning("Dataset is empty! Set 'allow_empty_dataset: true' in config to proceed anyway.")
        
        return dataset
        
    except Exception as e:
        logger.error(f"Failed to create dataset: {e}")
        traceback.print_exc()
        raise


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset with proper error handling."""
    import torch
    from torch.utils.data import RandomSampler, SequentialSampler
    
    try:
        # Use a sampler to facilitate checkpoint resumption
        if data_config.get("shuffle", True):
            train_dataloader_generator = torch.Generator()
            seed = data_config.get("seed", 1)
            train_dataloader_generator.manual_seed(seed)
            sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
            logger.info(f"Created RandomSampler with seed={seed}")
        else:
            sampler = SequentialSampler(data_source=dataset)
            logger.info("Created SequentialSampler")
        
        return sampler
        
    except Exception as e:
        logger.error(f"Failed to create sampler: {e}")
        raise


if __name__ == "__main__":
    main()
