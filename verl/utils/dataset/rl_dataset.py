# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import logging
import os
import re
from collections import defaultdict
from typing import List, Optional, Union
import json
import multiprocessing as mp
import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

import verl.utils.torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)


def collate_fn(data_list: list[dict]) -> dict:
    """
    Collate a batch of sample dicts into batched tensors and arrays.

    Args:
        data_list: List of dicts mapping feature names to torch.Tensor or other values.

    Returns:
        Dict where tensor entries are stacked into a torch.Tensor of shape
        (batch_size, *dims) and non-tensor entries are converted to
        np.ndarray of dtype object with shape (batch_size,).
    """
    # 添加调试信息
    print(f"\n[collate_fn] ========== Collating {len(data_list)} samples ==========")
    
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    
    # 检查第一个样本是否有 interaction_kwargs
    if len(data_list) > 0:
        first_sample_keys = list(data_list[0].keys())
        print(f"[collate_fn] First sample keys: {first_sample_keys}")
        if 'interaction_kwargs' in data_list[0]:
            print(f"[collate_fn] ✅ First sample has interaction_kwargs: {data_list[0]['interaction_kwargs']}")
        else:
            print(f"[collate_fn] ❌ First sample missing interaction_kwargs")

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)
    
    # 特别检查 interaction_kwargs
    if 'interaction_kwargs' in non_tensors:
        print(f"[collate_fn] ✅ Final batch has interaction_kwargs, count: {len(non_tensors['interaction_kwargs'])}")
    else:
        print(f"[collate_fn] ❌ Final batch missing interaction_kwargs")
    
    print(f"[collate_fn] Final batch keys: {list({**tensors, **non_tensors}.keys())}")
    print(f"[collate_fn] ==========================================\n")

    return {**tensors, **non_tensors}


class RLHFDataset(Dataset):
    """
    Load and preprocess RLHF data from Parquet files.

    - Caches files locally.
    - Reads into a HuggingFace Dataset and tokenizes prompts.
    - Optionally handles images/videos via a ProcessorMixin.
    - Filters prompts over a max length.
    - Supports resuming from checkpoints.

    Args:
        data_files (str or list): Path(s) to Parquet file(s).
        tokenizer (PreTrainedTokenizer): For the tokenization of text to token IDs.
        config (DictConfig): Options like cache_dir, prompt_key, max_prompt_length, truncation, etc.
        processor (ProcessorMixin, optional): Multimodal preprocessor for images/videos.
    """

    def __init__(
        self,
        data_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        #self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        #self.num_workers = min(self.num_workers, os.cpu_count())
        self.num_workers = 1
        if (
            os.environ.get("DATASETS_DISABLE_MULTIPROCESSING") == "1"
            or os.environ.get("HF_DATASETS_DISABLE_MULTIPROCESSING") == "1"
            or os.environ.get("HF_DATASETS_NUM_PROC") == "1"
            or "RAY_WORKER_ID" in os.environ  # 置身于 Ray worker
        ):
            self.num_workers = 1
        
        self.use_shm = config.get("use_shm", False)
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.serialize_dataset = False
        self._download()
        self._read_files_and_tokenize()

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir, use_shm=self.use_shm)

    def _read_files_and_tokenize(self):
        """
        Read parquet files and tokenize the prompts.
        """
        dataframes = []
        for parquet_file in self.data_files:
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)
        print(f"Dataset loaded. Total samples: {len(self.dataframe)}")
        
        # 检查是否在daemon进程中
        try:
            is_daemon = mp.current_process().daemon
        except:
            is_daemon = False
        
        # 如果在daemon进程中，使用单进程；否则使用多进程
        filter_num_workers = 1 if is_daemon else self.num_workers
        
        # filter out too long prompts
        if self.filter_overlong_prompts:
            print("Filtering out prompts longer than max_prompt_length...")
            tokenizer = self.tokenizer
            processor = self.processor
            prompt_key = self.prompt_key
            image_key = self.image_key
            video_key = self.video_key
            if processor is not None:
                from verl.utils.dataset.vision_utils import process_image, process_video
                def doc2len(doc) -> int:
                    messages = self._build_messages(doc)
                    raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                    images = [process_image(image) for image in messages.pop(image_key)] if image_key in messages else None
                    videos = [process_video(video) for video in messages.pop(video_key)] if video_key in messages else None
                    return len(processor(text=[raw_prompt], images=images, videos=videos)["input_ids"][0])
            else:
                def doc2len(doc) -> int:
                    return len(tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True))
            original_len = len(self.dataframe)
            
            # 使用修正后的num_proc
            self.dataframe = self.dataframe.filter(
                lambda doc: doc2len(doc) <= self.max_prompt_length,
                num_proc=filter_num_workers,  # 这里使用动态的worker数量
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )
            print(f"Finished filtering. Samples reduced from {original_len} to {len(self.dataframe)}")


    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        return len(self.dataframe)

    def _build_messages(self, example: dict):
        # Create a copy to avoid modifying the original dict from the dataset
        example_copy = copy.deepcopy(example)
        messages: list = example_copy.pop(self.prompt_key)

        if self.image_key in example_copy or self.video_key in example_copy:
            for message in messages:
                content = message["content"]
                content_list = []
                segments = re.split("(<image>|<video>)", content)
                segments = [item for item in segments if item != ""]
                for segment in segments:
                    if segment == "<image>":
                        content_list.append({"type": "image"})
                    elif segment == "<video>":
                        content_list.append({"type": "video"})
                    else:
                        content_list.append({"type": "text", "text": segment})

                message["content"] = content_list

        return messages

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # 添加调试信息
        print(f"\n[RLHFDataset.__getitem__] ========== Sample {item} ==========")
        
        row_dict: dict = self.dataframe[item]
        messages = self._build_messages(row_dict)
        model_inputs = {}

        if self.processor is not None:
            from verl.utils.dataset.vision_utils import process_image, process_video

            raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            multi_modal_data = {}

            images = None
            if self.image_key in row_dict and row_dict.get(self.image_key, None) is not None:
                images = [process_image(image) for image in row_dict.pop(self.image_key)]
                multi_modal_data["image"] = images

            videos = None
            if self.video_key in row_dict and row_dict.get(self.video_key, None) is not None:
                videos = [process_video(video) for video in row_dict.pop(self.video_key)]
                multi_modal_data["video"] = [video.numpy() for video in videos]

            model_inputs = self.processor(text=[raw_prompt], images=images, videos=videos, return_tensors="pt")

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            if "second_per_grid_ts" in model_inputs:
                model_inputs.pop("second_per_grid_ts")

            # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
            row_dict["multi_modal_data"] = multi_modal_data
            row_dict["multi_modal_inputs"] = dict(model_inputs)

            # second_per_grid_ts isn't used for training, just for mrope
            row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        else:
            raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        # get prompts with chat template
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt  # array of strings

        # ✅ 关键修改：正确处理 extra_info 中的数据
        extra_info = row_dict.get("extra_info", {})
        
        # 如果 extra_info 是字符串，需要解析
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
                print(f"[RLHFDataset] Parsed extra_info from string")
            except:
                print(f"[RLHFDataset] Failed to parse extra_info as JSON")
                extra_info = {}
        
        print(f"[RLHFDataset] extra_info type: {type(extra_info)}")
        print(f"[RLHFDataset] extra_info keys: {list(extra_info.keys()) if extra_info else 'None'}")
        
        # 提取各种 kwargs
        index = extra_info.get("index", item)  # 使用item作为默认index
        tools_kwargs = extra_info.get("tools_kwargs", {})
        need_tools_kwargs = extra_info.get("need_tools_kwargs", self.need_tools_kwargs)
        
        # ✅ 关键修改：提取和创建 interaction_kwargs
        interaction_kwargs = extra_info.get("interaction_kwargs", {})
        
        # 如果没有 interaction_kwargs 或为空，创建默认值
        if not interaction_kwargs:
            # 尝试从messages中提取问题内容作为problem
            problem_content = ""
            if messages and len(messages) > 0:
                first_msg = messages[0]
                if isinstance(first_msg, dict) and "content" in first_msg:
                    problem_content = first_msg["content"]
            
            # 创建默认的 interaction_kwargs
            interaction_kwargs = {
                "name": "teacherstudent",
                "problem": problem_content or row_dict.get("prompt", ""),
                "solution": extra_info.get("solution", ""),  # 从extra_info获取solution
                "ground_truth": str(extra_info.get("ground_truth", "")),
                "instance_id": f"instance_{item}",
                "max_steps": extra_info.get("max_steps", 3),
                "min_steps": extra_info.get("min_steps", 1),
                "use_scaffold": True,
                "scaffold_alpha": 0.1,
                "scaffold_c": 1.0,
                "reward_combination_weight": 0.5,
            }
            print(f"[RLHFDataset] Created default interaction_kwargs: {interaction_kwargs}")
        else:
            # 【关键添加】即使有interaction_kwargs，也要确保scaffold参数存在
            if "use_scaffold" not in interaction_kwargs:
                interaction_kwargs["use_scaffold"] = True
            if "scaffold_alpha" not in interaction_kwargs:
                interaction_kwargs["scaffold_alpha"] = 0.1
            if "scaffold_c" not in interaction_kwargs:
                interaction_kwargs["scaffold_c"] = 1.0
            if "reward_combination_weight" not in interaction_kwargs:
                interaction_kwargs["reward_combination_weight"] = 0.5
            print(f"[RLHFDataset] ✅ Found interaction_kwargs: {interaction_kwargs}")
        
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index {}, data source: {}", index, row_dict.get("data_source", "unknown"))
        
        # 将所有数据添加到 row_dict 顶层
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["interaction_kwargs"] = interaction_kwargs  # ✅ 确保在顶层
        
        # 再次确认
        print(f"[RLHFDataset] Final interaction_kwargs: {row_dict.get('interaction_kwargs', {})}")
        print(f"[RLHFDataset] Final row_dict keys: {list(row_dict.keys())}")
        print(f"[RLHFDataset] ==========================================\n")
        
        return row_dict


    def __getstate__(self):
        # The original __getstate__ was causing issues with multiprocessing
        # by deleting the dataframe. This version ensures the essential
        # configuration is kept for re-initialization in worker processes.
        state = self.__dict__.copy()
        if "dataframe" in state:
            del state["dataframe"] # Don't serialize the large dataset
        return state

    def __setstate__(self, state):
        # Restore the state of the object
        self.__dict__.update(state)
        # If the dataframe is missing (which it will be in worker processes),
        # re-initialize it by loading the data from files.
        if not hasattr(self, "dataframe"):
            print(f"Worker process (PID: {os.getpid()}) is re-initializing the dataset...")
            self._read_files_and_tokenize()
