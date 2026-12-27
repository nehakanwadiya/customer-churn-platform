"""Tests for the package lists."""

import re

from src.utils.config import PROJECT_ROOT


def pinned_versions(path: str) -> dict[str, str]:
    text = (PROJECT_ROOT / path).read_text(encoding="utf-8")
    return dict(re.findall(r"^([\w-]+)==(\S+)", text, flags=re.MULTILINE))


def test_service_uses_the_same_versions_as_training():
    """Another version could load the model differently or change predictions."""
    training = pinned_versions("requirements.txt")
    service = pinned_versions("api/requirements.txt")
    assert service
    assert service == {name: training.get(name) for name in service}
