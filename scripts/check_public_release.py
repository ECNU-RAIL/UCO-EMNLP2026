"""Fail closed when a release tree contains private or generated artifacts."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, order=True)
class Finding:
    category: str
    path: str
    line: int | None = None

    def __str__(self) -> str:
        location = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"{self.category}: {location}"


_IGNORED_DIRS = {".git", ".pytest_cache", ".ruff_cache", "__pycache__"}
_BANNED_DIRS = {
    "candidate_cache",
    "checkpoints",
    "ray_results",
    "training_logs",
    "verl.egg-info",
    "wandb",
}
_BANNED_SUFFIXES = {".backup", ".jsonl", ".parquet", ".pyc", ".pyo", ".so"}
_BANNED_FILENAMES = {".env", "custom_math_data.json", "training_metrics.json"}
_TEXT_SUFFIXES = {
    "",
    ".c",
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
_PRIVATE_PATH = re.compile(r"/inspire/|C:\\Users\\Lenovo(?:\\|$)", re.IGNORECASE)
_SECRET_PREFIX = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{20,}|gsk_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|access[_-]?token|password|passwd|secret)\b\s*[:=]\s*[\"']([^\"']+)[\"']"
)
_SAFE_LITERAL_VALUES = {"", "empty", "none", "null", "replace-with-your-own-key"}


def _relative_parts(path: Path, root: Path) -> tuple[str, ...]:
    return path.relative_to(root).parts


def scan_repository(root: Path) -> list[Finding]:
    root = root.resolve()
    findings: list[Finding] = []

    for path in sorted(root.rglob("*")):
        parts = _relative_parts(path, root)
        if any(part in _IGNORED_DIRS for part in parts):
            continue
        top_level_data = bool(parts and parts[0] in {"custom_teacher_student", "gsm8k"})
        banned_dir = next((part for part in parts[:-1] if part in _BANNED_DIRS), None)
        if banned_dir or top_level_data:
            findings.append(Finding("generated-or-data-directory", str(Path(*parts))))
            continue
        if not path.is_file():
            continue
        if path.name in _BANNED_FILENAMES or path.suffix.lower() in _BANNED_SUFFIXES:
            findings.append(Finding("generated-or-data-file", str(Path(*parts))))
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES or path.stat().st_size > 5_000_000:
            continue
        if parts == ("scripts", "check_public_release.py"):
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for line_number, line in enumerate(text.splitlines(), start=1):
            if _PRIVATE_PATH.search(line):
                findings.append(Finding("private-absolute-path", str(Path(*parts)), line_number))
            if _SECRET_PREFIX.search(line):
                findings.append(Finding("literal-secret-prefix", str(Path(*parts)), line_number))
            for match in _SECRET_ASSIGNMENT.finditer(line):
                value = match.group(1).strip().lower()
                if value not in _SAFE_LITERAL_VALUES and not value.startswith(("${", "<")):
                    findings.append(Finding("literal-secret-assignment", str(Path(*parts)), line_number))

    return sorted(set(findings))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", type=Path)
    args = parser.parse_args()
    findings = scan_repository(args.root)
    if findings:
        for finding in findings:
            print(finding)
        print(f"Public-release scan failed with {len(findings)} finding(s).")
        return 1
    print("Public-release scan passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
