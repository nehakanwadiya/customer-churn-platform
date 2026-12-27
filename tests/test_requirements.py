"""Tests for the package lists."""

import re

import pytest

from src.utils.config import PROJECT_ROOT


def pinned_versions(path: str) -> dict[str, str]:
    text = (PROJECT_ROOT / path).read_text(encoding="utf-8")
    return dict(re.findall(r"^([\w-]+)==(\S+)", text, flags=re.MULTILINE))


@pytest.mark.parametrize("path", ["api/requirements.txt", "dashboard/requirements.txt"])
def test_images_use_the_same_versions_as_training(path):
    """Another version could load the model differently or change predictions."""
    training = pinned_versions("requirements.txt")
    image = pinned_versions(path)
    assert image
    assert image == {name: training.get(name) for name in image}
