"""Tests for the Dockerfile, without building an image."""

import re

import pytest

from src.utils.config import PROJECT_ROOT


@pytest.fixture
def stages() -> dict[str, str]:
    """Return the instructions of each image, including those it builds on."""
    text = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    text = re.sub(r"^#.*\n", "", text, flags=re.MULTILINE)
    found: dict[str, str] = {}
    parts = re.split(r"^FROM (\S+) AS (\S+)\n", text, flags=re.MULTILINE)[1:]
    for parent, name, steps in zip(*[iter(parts)] * 3, strict=True):
        found[name] = found.get(parent, "") + steps
    return found


def copied_models(steps: str) -> list[str]:
    return re.findall(r"^COPY (models\S*)", steps, flags=re.MULTILINE)


def test_online_images_contain_the_telco_model_only(stages):
    """The KKBox model was trained on competition data and must not be passed on."""
    online = [name for name in stages if name.endswith("-online")]
    assert online == ["dashboard-online", "api-online"]
    for name in online:
        assert copied_models(stages[name]) == ["models/telco"], name
    assert "ENV CICPP_ONLINE=1" in stages["api-online"]
    assert "online/streamlit_app.py" in stages["dashboard-online"]


def test_image_without_a_target_is_an_online_one(stages):
    assert list(stages)[-1] == "api-online"
    assert copied_models(stages["api-local"]) == ["models"]
