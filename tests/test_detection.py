import pytest

from app.detection import is_fire_or_smoke


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("fire", True),
        ("smoke", True),
        ("flame", True),
        ("fire_smoke", True),
        ("fire extinguisher", False),
        ("campfire", False),
        ("person", False),
        ("vehicle", False),
    ],
)
def test_detection_filter_uses_fire_smoke_class_names(label: str, expected: bool) -> None:
    assert is_fire_or_smoke(label) is expected
