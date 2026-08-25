# UCO: Multi-Turn Interactive Reinforcement Learning for Adaptive Teaching

[中文说明](README_zh.md)

Official implementation of **UCO: A Multi-Turn Interactive Reinforcement Learning Method for Adaptive Teaching with Large Language Models**, accepted at EMNLP 2026.

UCO trains a teacher language model through online interaction with a fixed student model. Instead of rewarding only correct student outputs, it estimates cognitive progress and whether the teacher's scaffolding matches the student's current Zone of Proximal Development (ZPD). This public release is built on [verl](https://github.com/volcengine/verl).

## Method

Each rollout alternates between a trainable teacher policy and a fixed student environment:

1. `Qwen2.5-7B-Instruct` generates the teacher action.
2. Fixed `Qwen2.5-14B-Instruct` produces the next student observation.
3. `gemini-2.5-pro` acts as the oracle for correct candidate responses and five scaffold-level counterfactual hints.
4. UCO computes dense Progress Reward and Scaffold Reward at every turn.
5. GRPO updates only the teacher policy.

### Progress Reward

For oracle candidate response `c_k`, UCO sums the fixed student's candidate-token log-probabilities and selects the most likely correct path:

```text
f_potential = tanh(alpha * max_k sum_j log pi_student(c_k,j | state, action, c_k,<j))
f_semantic  = max_k cosine(embedding(student_response), embedding(c_k)) - delta
r_progress  = lambda * f_potential + (1 - lambda) * f_semantic
```

The paper defaults are `lambda=0.5`, `alpha=2.0`, `delta=0.7`, with `BAAI/bge-m3` embeddings.

### Scaffold Reward

UCO orders teaching support into five levels: metacognitive, strategic, conceptual, step-by-step, and example-demonstration hints. The oracle generates one counterfactual hint at each level. The fixed student scores a sampled correct candidate under every hint:

```text
l_ZPD = max(0, argmax_l P(l) - 1)
r_scaffold = sigmoid(P(l(action))) + 0.5          if l(action) == l_ZPD
             -c * abs(l(action) - l_ZPD)          otherwise
r_turn = r_progress + r_scaffold
```

The paper default is `c=0.2`. Turn rewards are aggregated with discount `gamma=0.95`; there is no extra correctness bonus and no additional weighting between the two rewards.

## Configuration

| Component | Paper setting |
|---|---|
| Teacher policy | Qwen2.5-7B-Instruct |
| Fixed student | Qwen2.5-14B-Instruct |
| Oracle | gemini-2.5-pro |
| Embedding | BAAI/bge-m3 |
| Training data | 2,000 randomly sampled BigMath instances |
| Batch size | 16 |
| GRPO group size | 4 |
| Maximum dialogue turns | 10 |
| Learning rate | 5e-6 |
| KL coefficient | 0.01 |
| Advantage normalization epsilon | 1e-8 |
| Hardware reported in the paper | 8 NVIDIA H200 GPUs |

The exact public defaults are in [grpo_trainer.yaml](examples/uco/config/grpo_trainer.yaml) and [interaction.yaml](examples/uco/config/interaction.yaml).

## Installation

The base environment is Linux, Python 3.11, CUDA 12.8, and PyTorch 2.7. Install SGLang or vLLM versions appropriate for your CUDA stack by following the upstream verl instructions.

```bash
git clone https://github.com/ECNU-RAIL/UCO-EMNLP2026.git
cd UCO-EMNLP2026
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements_sglang.txt
```

Copy the environment template and set your own credentials and model locations. Never commit `.env`.

```bash
cp .env.example .env
export ORACLE_API_KEY="replace-with-your-own-key"
export ORACLE_MODEL="gemini-2.5-pro"
export TEACHER_MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export STUDENT_MODEL_PATH="Qwen/Qwen2.5-14B-Instruct"
export STUDENT_SERVICE_URL="http://127.0.0.1:30000"
export BGE_MODEL_PATH="BAAI/bge-m3"
```

`ORACLE_BASE_URL` defaults to Google's OpenAI-compatible Gemini endpoint and can be changed for another compatible deployment. Do not use a third-party proxy unless you have reviewed its data-handling policy.

## Data preparation

Obtain BigMath under its applicable license and convert a local JSON/JSONL file. Records must expose a problem field (`question`, `problem`, or `prompt`) and an answer field (`answer`, `ground_truth`, or `final_answer`). The script uses seed 42 and writes 2,000 training plus 500 held-out records by default.

```bash
python examples/uco/prepare_bigmath.py \
  --input /path/to/your/bigmath.jsonl \
  --output-dir data/processed \
  --train-size 2000 \
  --validation-size 500 \
  --seed 42
```

## Start the fixed student

The student must be served as an OpenAI-compatible endpoint with token log-probabilities and prompt echo enabled. One possible vLLM launch is:

```bash
CUDA_VISIBLE_DEVICES=7 python -m vllm.entrypoints.openai.api_server \
  --model "$STUDENT_MODEL_PATH" \
  --served-model-name "$STUDENT_MODEL_PATH" \
  --host 127.0.0.1 \
  --port 30000 \
  --tensor-parallel-size 1
```

The canonical client sums candidate-token log-probabilities; it never substitutes uniform or mock scores when the service fails.

## Train UCO

For an eight-H200 node, the example reserves GPU 7 for the fixed student and exposes GPUs 0-6 to the teacher training job. Adjust resource placement to your cluster without changing the model roles or method hyperparameters.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 bash examples/uco/run_uco.sh
```

The oracle is contacted during training through environment-configured HTTPS. The optional local FastAPI wrapper can be launched with `bash verl/services/start_gemini_service.sh` for endpoint integration or centralized oracle access; credentials still come only from the environment.

## Evaluation

The paper evaluates UCO on BigMath and MathTutorBench. BigMath uses 500 held-out questions with the PedagogicalRL protocol, including Delta Solve Rate, Leak Solution, and Ped-RM micro/macro. MathTutorBench covers math expertise, student understanding, and pedagogy. Evaluation datasets and third-party judge code are not redistributed here; use their official releases and licenses.

## Repository layout

- [verl/uco](verl/uco): paper equations, network clients, interaction environment, and rollout helpers.
- [verl/interactions/teacher_student_interaction.py](verl/interactions/teacher_student_interaction.py): verl registry adapter.
- [examples/uco](examples/uco): paper configuration, BigMath converter, and training launcher.
- [tests/uco](tests/uco): equation, role-flow, service, configuration, documentation, and privacy tests.
- [scripts/check_public_release.py](scripts/check_public_release.py): fail-closed public-release audit.

## Upstream attribution and license

UCO is implemented on top of the Volcano Engine Reinforcement Learning framework, verl. The retained framework code and this release are distributed under the [Apache-2.0 license](LICENSE). Please also cite the original verl/HybridFlow work when using the training framework.
