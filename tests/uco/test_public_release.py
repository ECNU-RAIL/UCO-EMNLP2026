from pathlib import Path

from scripts.check_public_release import scan_repository


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_repository_has_no_private_release_artifacts() -> None:
    findings = scan_repository(REPO_ROOT)
    assert findings == [], "\n" + "\n".join(str(finding) for finding in findings)
