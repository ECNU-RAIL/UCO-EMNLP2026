import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def bash_blocks(text: str) -> list[str]:
    return [block.strip() for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL)]


def test_english_and_chinese_readmes_cover_the_same_reproduction_commands() -> None:
    english = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    chinese = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")
    assert bash_blocks(english) == bash_blocks(chinese)
    for token in (
        "Progress Reward",
        "Scaffold Reward",
        "Qwen2.5-7B-Instruct",
        "Qwen2.5-14B-Instruct",
        "gemini-2.5-pro",
        "BigMath",
        "MathTutorBench",
        "Apache-2.0",
        "verl",
        "ORACLE_API_KEY",
    ):
        assert token in english
        assert token in chinese


def test_readme_repository_links_exist() -> None:
    for readme_name in ("README.md", "README_zh.md"):
        text = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
        local_links = re.findall(r"\[[^]]+\]\((?!https?://|#)([^)]+)\)", text)
        missing = [link for link in local_links if not (REPO_ROOT / link).exists()]
        assert missing == []
