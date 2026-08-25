import ast
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER_CONFIG = REPO_ROOT / "examples" / "uco" / "config" / "grpo_trainer.yaml"
INTERACTION_CONFIG = REPO_ROOT / "examples" / "uco" / "config" / "interaction.yaml"


def load_yaml(path: Path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def test_canonical_trainer_config_matches_paper() -> None:
    config = load_yaml(TRAINER_CONFIG)
    assert config["data"]["train_batch_size"] == 16
    assert config["actor_rollout_ref"]["model"]["path"] == "${oc.env:TEACHER_MODEL_PATH,Qwen/Qwen2.5-7B-Instruct}"
    assert config["actor_rollout_ref"]["actor"]["optim"]["lr"] == 5e-6
    assert config["actor_rollout_ref"]["rollout"]["n"] == 4
    multi_turn = config["actor_rollout_ref"]["rollout"]["multi_turn"]
    assert multi_turn["max_assistant_turns"] == 10
    assert multi_turn["max_user_turns"] == 10
    assert multi_turn["discount_gamma"] == 0.95
    assert config["algorithm"]["adv_estimator"] == "grpo"
    assert config["algorithm"]["gamma"] == 0.95
    assert config["algorithm"]["kl_ctrl"]["kl_coef"] == 0.01
    assert config["trainer"]["n_gpus_per_node"] == 7


def test_canonical_interaction_config_matches_paper() -> None:
    config = load_yaml(INTERACTION_CONFIG)["interaction"][0]
    assert config["name"] == "teacherstudent"
    assert config["class_name"] == "verl.interactions.teacher_student_interaction.TeacherStudentInteraction"
    values = config["config"]
    assert values["student_model"] == "${oc.env:STUDENT_MODEL_PATH,Qwen/Qwen2.5-14B-Instruct}"
    assert values["oracle_model"] == "${oc.env:ORACLE_MODEL,gemini-2.5-pro}"
    assert values["embedding_model"] == "${oc.env:BGE_MODEL_PATH,BAAI/bge-m3}"
    assert values["max_turns"] == 10
    assert values["num_candidates"] == 5
    assert values["balance"] == 0.5
    assert values["alpha"] == 2.0
    assert values["delta"] == 0.7
    assert values["scaffold_penalty"] == 0.2
    assert values["gamma"] == 0.95


def test_grpo_normalization_epsilon_matches_paper() -> None:
    source = (REPO_ROOT / "verl" / "trainer" / "ppo" / "core_algos.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    function = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "compute_grpo_outcome_advantage"
    )
    defaults = dict(zip([arg.arg for arg in function.args.args[-len(function.args.defaults) :]], function.args.defaults))
    assert ast.literal_eval(defaults["epsilon"]) == 1e-8


def test_bigmath_preprocessor_uses_teacher_actor_prompt() -> None:
    from examples.uco.prepare_bigmath import build_record

    record = build_record(
        {"question": "Solve x + 1 = 2", "answer": "1", "solution": "Subtract one."},
        index=3,
        split="train",
    )
    prompt = record["prompt"]
    assert prompt[0]["role"] == "system"
    assert "You are tasked with being a teacher" in prompt[0]["content"]
    assert prompt[1] == {"role": "user", "content": "Solve x + 1 = 2"}
    kwargs = record["extra_info"]["interaction_kwargs"]
    assert kwargs["name"] == "teacherstudent"
    assert kwargs["problem"] == "Solve x + 1 = 2"
    assert kwargs["max_turns"] == 10


def test_main_ppo_consumes_precomputed_uco_rollout_rewards() -> None:
    source = (REPO_ROOT / "verl" / "trainer" / "main_ppo.py").read_text(encoding="utf-8")
    assert "TeacherStudentRewardManager(tokenizer=tokenizer)" in source
    assert "interaction_config['student_model_path'] = model_path" not in source
    assert "using default reward manager" not in source


def test_uco_runtime_dependencies_are_declared() -> None:
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower().splitlines()
    assert "aiohttp" in requirements
    assert "sentence-transformers" in requirements
