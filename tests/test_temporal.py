import pytest

from app.domain import Detection
from app.temporal import TemporalConfirmer


def detection(label: str = "fire", confidence: float = 0.8) -> Detection:
    return Detection(label=label, confidence=confidence, xyxy=(1, 2, 10, 12))


def test_confirmation_requires_multiple_positive_frames() -> None:
    confirmer = TemporalConfirmer(window_size=4, minimum_positive_frames=3)

    assert confirmer.add((detection(),)) is None
    assert confirmer.add(()) is None
    confirmed = confirmer.add((detection(confidence=0.9),))

    assert confirmed is None
    confirmed = confirmer.add((detection(confidence=0.95),))
    assert confirmed is not None
    assert confirmed[0].confidence == 0.95


def test_old_positive_frames_expire_from_the_window() -> None:
    confirmer = TemporalConfirmer(window_size=2, minimum_positive_frames=2)

    assert confirmer.add((detection(),)) is None
    assert confirmer.add(()) is None
    assert confirmer.add(()) is None
    assert not confirmer.has_recent_positives
    assert confirmer.add((detection(),)) is None


def test_fire_and_smoke_positives_do_not_combine_for_confirmation() -> None:
    confirmer = TemporalConfirmer(window_size=3, minimum_positive_frames=2)

    assert confirmer.add((detection("fire"),)) is None
    assert confirmer.add((detection("smoke"),)) is None
    confirmed = confirmer.add((detection("fire"),))

    assert confirmed is not None
    assert [item.label for item in confirmed] == ["fire"]


def test_invalid_confirmation_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        TemporalConfirmer(window_size=2, minimum_positive_frames=3)
