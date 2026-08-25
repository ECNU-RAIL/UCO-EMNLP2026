# UCO：面向自适应教学的多轮交互强化学习

[English README](README.md)

本仓库是 EMNLP 2026 录用论文 **UCO: A Multi-Turn Interactive Reinforcement Learning Method for Adaptive Teaching with Large Language Models** 的官方实现。

UCO 通过与固定学生模型在线交互来训练教师语言模型。它不只根据学生是否答对给奖励，而是同时估计学生的认知进步，以及教师提供的支架是否匹配学生当前的最近发展区（ZPD）。本公开版本基于 [verl](https://github.com/volcengine/verl) 构建。

## 方法

每条 rollout 在可训练教师策略与固定学生环境之间交替进行：

1. `Qwen2.5-7B-Instruct` 生成教师动作。
2. 固定的 `Qwen2.5-14B-Instruct` 生成下一条学生观察。
3. `gemini-2.5-pro` 作为 Oracle，生成正确候选回答和五个支架层级的反事实提示。
4. UCO 在每一轮计算稠密的 Progress Reward 与 Scaffold Reward。
5. GRPO 只更新教师策略，学生模型保持固定。

### Progress Reward

对于 Oracle 生成的候选回答 `c_k`，UCO 对固定学生模型生成候选 token 的对数概率求和，并选择概率最高的正确路径：

```text
f_potential = tanh(alpha * max_k sum_j log pi_student(c_k,j | state, action, c_k,<j))
f_semantic  = max_k cosine(embedding(student_response), embedding(c_k)) - delta
r_progress  = lambda * f_potential + (1 - lambda) * f_semantic
```

论文默认值为 `lambda=0.5`、`alpha=2.0`、`delta=0.7`，语义模型为 `BAAI/bge-m3`。

### Scaffold Reward

UCO 将教学支持划分为五个层级：元认知提示、策略提示、概念提示、分步提示和示例演示提示。Oracle 为每个层级生成一条反事实提示，固定学生模型分别计算一个正确候选在各层级下的概率：

```text
l_ZPD = max(0, argmax_l P(l) - 1)
r_scaffold = sigmoid(P(l(action))) + 0.5          if l(action) == l_ZPD
             -c * abs(l(action) - l_ZPD)          otherwise
r_turn = r_progress + r_scaffold
```

论文默认 `c=0.2`。各轮奖励用 `gamma=0.95` 折扣聚合；实现中不增加额外的最终答对奖励，也不在两种奖励之间再引入额外权重。

## 配置

| 组成部分 | 论文设置 |
|---|---|
| 教师策略 | Qwen2.5-7B-Instruct |
| 固定学生 | Qwen2.5-14B-Instruct |
| Oracle | gemini-2.5-pro |
| 嵌入模型 | BAAI/bge-m3 |
| 训练数据 | 随机抽取 2,000 条 BigMath 样本 |
| Batch size | 16 |
| GRPO group size | 4 |
| 最大对话轮数 | 10 |
| 学习率 | 5e-6 |
| KL 系数 | 0.01 |
| Advantage 归一化 epsilon | 1e-8 |
| 论文报告硬件 | 8 张 NVIDIA H200 GPU |

公开版的精确默认值位于 [grpo_trainer.yaml](examples/uco/config/grpo_trainer.yaml) 和 [interaction.yaml](examples/uco/config/interaction.yaml)。

## 安装

基础环境是 Linux、Python 3.11、CUDA 12.8 和 PyTorch 2.7。请根据你的 CUDA 环境，参考上游 verl 文档安装匹配的 SGLang 或 vLLM 版本。

```bash
git clone https://github.com/ECNU-RAIL/UCO-EMNLP2026.git
cd UCO-EMNLP2026
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements_sglang.txt
```

复制环境变量模板并填写你自己的密钥和模型位置。不要提交 `.env`。

```bash
cp .env.example .env
export ORACLE_API_KEY="replace-with-your-own-key"
export ORACLE_MODEL="gemini-2.5-pro"
export TEACHER_MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export STUDENT_MODEL_PATH="Qwen/Qwen2.5-14B-Instruct"
export STUDENT_SERVICE_URL="http://127.0.0.1:30000"
export BGE_MODEL_PATH="BAAI/bge-m3"
```

`ORACLE_BASE_URL` 默认使用 Google 的 OpenAI-compatible Gemini endpoint，也可以替换成其他兼容部署。除非你已经审查其数据处理政策，否则不要使用第三方 API 代理。

## 数据准备

请在符合相应许可的前提下获取 BigMath，并转换本地 JSON/JSONL 文件。每条数据需要包含题目字段（`question`、`problem` 或 `prompt`）以及答案字段（`answer`、`ground_truth` 或 `final_answer`）。脚本默认使用随机种子 42，生成 2,000 条训练数据和 500 条留出数据。

```bash
python examples/uco/prepare_bigmath.py \
  --input /path/to/your/bigmath.jsonl \
  --output-dir data/processed \
  --train-size 2000 \
  --validation-size 500 \
  --seed 42
```

## 启动固定学生模型

学生模型必须以 OpenAI-compatible endpoint 方式部署，并支持 token log-probability 与 prompt echo。以下是一个 vLLM 启动示例：

```bash
CUDA_VISIBLE_DEVICES=7 python -m vllm.entrypoints.openai.api_server \
  --model "$STUDENT_MODEL_PATH" \
  --served-model-name "$STUDENT_MODEL_PATH" \
  --host 127.0.0.1 \
  --port 30000 \
  --tensor-parallel-size 1
```

规范实现会对候选 token 的 log-probability 求和；服务故障时不会使用均匀分数或模拟分数代替。

## 训练 UCO

在单台 8×H200 节点上，示例将 GPU 7 留给固定学生，将 GPU 0-6 提供给教师训练任务。你可以根据集群调整资源放置，但不要改变模型角色和论文方法超参数。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 bash examples/uco/run_uco.sh
```

训练时，Oracle 通过环境变量配置的 HTTPS endpoint 调用。可选的本地 FastAPI 封装可以用 `bash verl/services/start_gemini_service.sh` 启动，用于 endpoint 集成或集中式 Oracle 访问；密钥仍只从环境变量读取。

## 评测

论文在 BigMath 和 MathTutorBench 上评估 UCO。BigMath 使用 500 条留出题目并遵循 PedagogicalRL 协议，指标包括 Delta Solve Rate、Leak Solution 和 Ped-RM micro/macro。MathTutorBench 覆盖数学能力、学生理解和教学法。仓库不重新分发评测集或第三方 judge 代码，请使用其官方发布版本并遵守许可。

## 仓库结构

- [verl/uco](verl/uco)：论文奖励公式、网络客户端、交互环境和 rollout 辅助函数。
- [verl/interactions/teacher_student_interaction.py](verl/interactions/teacher_student_interaction.py)：verl 交互注册适配器。
- [examples/uco](examples/uco)：论文配置、BigMath 转换脚本和训练入口。
- [tests/uco](tests/uco)：公式、角色流、服务、配置、文档和隐私测试。
- [scripts/check_public_release.py](scripts/check_public_release.py)：fail-closed 公开版本检查器。

## 上游归属与许可证

UCO 基于 Volcano Engine Reinforcement Learning 框架 verl 实现。保留的框架代码和本公开版本均按照 [Apache-2.0 license](LICENSE) 分发。使用本训练框架时，也请引用原始 verl/HybridFlow 工作。
