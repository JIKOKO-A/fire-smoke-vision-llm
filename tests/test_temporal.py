import numpy as np
import pytest

from app.domain import Detection
from app.temporal import MotionVerifier, TemporalConfirmer, box_iou


def detection(
    label: str = "fire",
    confidence: float = 0.8,
    xyxy: tuple[int, int, int, int] = (1, 2, 10, 12),
) -> Detection:
    return Detection(label=label, confidence=confidence, xyxy=xyxy)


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


def test_spatio_temporal_rejects_jumping_disconnected_false_positives() -> None:
    confirmer = TemporalConfirmer(window_size=5, minimum_positive_frames=3, min_spatial_iou=0.10)

    # Mirrors fast-moving red object crossing the frame with ~0 overlap
    assert confirmer.add((detection("fire", 0.59, (478, 49, 548, 153)),)) is None
    assert confirmer.add((detection("fire", 0.56, (287, 76, 381, 163)),)) is None
    assert confirmer.add((detection("fire", 0.58, (201, 93, 292, 181)),)) is None
    assert confirmer.add((detection("fire", 0.42, (127, 96, 201, 179)),)) is None
    assert confirmer.positive_frames_for("fire") == 1


def test_spatio_temporal_confirms_overlapping_growing_plume_with_latest_box() -> None:
    confirmer = TemporalConfirmer(window_size=5, minimum_positive_frames=3, min_spatial_iou=0.10)

    assert confirmer.add((detection("smoke", 0.85, (100, 100, 180, 180)),)) is None
    assert confirmer.add((detection("smoke", 0.72, (110, 90, 200, 185)),)) is None
    confirmed = confirmer.add((detection("smoke", 0.68, (115, 80, 215, 190)),))

    assert confirmed is not None
    # Returns the latest frame's aligned bounding box so evidence annotation matches the frame
    assert confirmed[0].xyxy == (115, 80, 215, 190)
    assert confirmer.positive_frames_for("smoke") == 3
    assert box_iou((100, 100, 180, 180), (110, 90, 200, 185)) > 0.5


def test_motion_verifier_rejects_static_object_and_keeps_flickering_flame() -> None:
    verifier = MotionVerifier(min_mean_diff=2.5)
    base_frame = np.full((120, 160, 3), 40, dtype=np.uint8)
    static_box = Detection(label="fire", confidence=0.75, xyxy=(10, 10, 50, 50))
    moving_box = Detection(label="fire", confidence=0.75, xyxy=(90, 40, 140, 100))

    # Frame 0 always passes through (no prior frame yet)
    assert verifier.filter(base_frame, (static_box, moving_box)) == (static_box, moving_box)

    # Frame 1: static_box region is identical; moving_box flickers brightly
    next_frame = base_frame.copy()
    next_frame[45:95, 95:135] = (30, 180, 250)
    kept = verifier.filter(next_frame, (static_box, moving_box))
    assert kept == (moving_box,)


def test_invalid_confirmation_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        TemporalConfirmer(window_size=2, minimum_positive_frames=3)
    with pytest.raises(ValueError):
        TemporalConfirmer(window_size=3, minimum_positive_frames=2, min_spatial_iou=1.5)
