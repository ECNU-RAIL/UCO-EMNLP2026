#!/usr/bin/env python3
# teacher_student_data_preprocess_fixed.py
import argparse
import os
import json
import datasets
from verl.utils.hdfs_io import copy, makedirs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True, help="Input data file")
    parser.add_argument("--output_dir", default="~/data/teacher_student")
    parser.add_argument("--hdfs_dir", default=None)
    
    args = parser.parse_args()
    
    # 加载数据
    if args.input_file.endswith('.json'):
        with open(args.input_file, 'r') as f:
            raw_data = json.load(f)
    else:
        dataset = datasets.load_dataset("json", data_files=args.input_file)
        raw_data = dataset["train"]
    
    processed_data = []
    
    for idx, item in enumerate(raw_data):
        problem = item.get("question", "")
        solution = item.get("solution", "")
        ground_truth = str(item.get("answer", ""))
        
        # 创建instance_id
        instance_id = f"instance_{idx}"
        
        processed_item = {
            "data_source": "teacher_student_math",
            "prompt": [
                {
                    "role": "system",
                    "content": "你是一个正在学习数学的学生。请跟随老师的引导，一步步解决问题。",
                },
                {
                    "role": "user",
                    "content": problem,
                },
            ],
            "ability": "guided_math_reasoning",
            "reward_model": {
                "style": "teacher_student",
                "ground_truth": ground_truth
            },
            # ✅ 关键修改：确保所有必要字段都在extra_info中
            "extra_info": {
                "split": "train",
                "index": idx,
                "problem": problem,
                "solution": solution,
                "ground_truth": ground_truth,  # 添加这个字段
                # ⚠️ interaction_kwargs必须在extra_info中
                "interaction_kwargs": {
                    "name": "teacherstudent",  # 无下划线
                    "problem": problem,
                    "solution": solution,  # 添加solution
                    "ground_truth": ground_truth,
                    "teacher_model_path": None,
                    "instance_id": instance_id,
                    "max_steps": 3,  # 添加这些参数
                    "min_steps": 1,
                }
            }
        }
        processed_data.append(processed_item)
    
    # 保存处理后的数据
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # 分割训练集和测试集
    train_size = int(len(processed_data) * 0.9)
    train_data = processed_data[:train_size]
    test_data = processed_data[train_size:]
    
    # 保存为parquet格式
    train_dataset = datasets.Dataset.from_list(train_data)
    test_dataset = datasets.Dataset.from_list(test_data)
    
    train_dataset.to_parquet(os.path.join(output_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(output_dir, "test.parquet"))
    
    print(f"Saved {len(train_data)} training examples and {len(test_data)} test examples")
    
    # 验证数据结构
    print("\nFirst sample structure:")
    print(json.dumps(processed_data[0], indent=2, ensure_ascii=False)[:1500])
    
    # 确认interaction_kwargs在正确位置
    print(f"\ninteraction_kwargs location check:")
    print(f"  - In extra_info: {'interaction_kwargs' in processed_data[0]['extra_info']}")
    if 'interaction_kwargs' in processed_data[0]['extra_info']:
        kwargs = processed_data[0]['extra_info']['interaction_kwargs']
        print(f"  - Keys in interaction_kwargs: {list(kwargs.keys())}")
        print(f"  - Content: {kwargs}")
    
    # 如果指定了HDFS目录，复制文件
    if args.hdfs_dir:
        hdfs_output_dir = args.hdfs_dir
        makedirs(hdfs_output_dir)
        copy(os.path.join(output_dir, "train.parquet"), 
             os.path.join(hdfs_output_dir, "train.parquet"))
        copy(os.path.join(output_dir, "test.parquet"), 
             os.path.join(hdfs_output_dir, "test.parquet"))
        print(f"\nCopied files to HDFS: {hdfs_output_dir}")
