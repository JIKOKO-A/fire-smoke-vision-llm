from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.detection import (
    YoloDetector,
    _generate_tiles,
    enhance_low_light_frame,
    is_fire_or_smoke,
    nms_detections,
)
from app.domain import Detection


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


def test_low_light_enhancement_triggers_only_on_dark_or_hazy_frames() -> None:
    dark_frame = np.full((120, 160, 3), 18, dtype=np.uint8)
    dark_frame[20:60, 20:80] = 45
    enhanced, was_enhanced = enhance_low_light_frame(dark_frame)
    assert was_enhanced is True
    assert enhanced.shape == dark_frame.shape
    assert float(enhanced.mean()) > float(dark_frame.mean())

    rng = np.random.default_rng(7)
    normal_frame = rng.integers(50, 220, size=(120, 160, 3), dtype=np.uint8)
    untouched, normal_enhanced = enhance_low_light_frame(normal_frame)
    assert normal_enhanced is False
    assert untouched is normal_frame


def test_nms_merges_same_class_overlaps_and_keeps_distinct_classes() -> None:
    dets = [
        Detection("fire", 0.90, (10, 10, 100, 100)),
        Detection("fire", 0.70, (15, 15, 105, 105)),
        Detection("smoke", 0.80, (12, 12, 102, 102)),
    ]
    merged = nms_detections(dets, iou_threshold=0.45)
    assert len(merged) == 2
    assert {d.label for d in merged} == {"fire", "smoke"}
    assert [d.confidence for d in merged if d.label == "fire"] == [0.90]


def test_per_class_thresholds_area_filter_and_tiling_in_yolo_detector(tmp_path) -> None:
    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"onnx")
    settings = Settings(
        model_path=model_file,
        fire_confidence_threshold=0.50,
        smoke_confidence_threshold=0.25,
        min_box_area_ratio=0.001,
        enhance_low_light=False,
    )
    detector = YoloDetector(settings)

    class _FakeBox:
        def __init__(self, cls_id: int, conf: float, xyxy: list[int]) -> None:
            self.cls = SimpleNamespace(item=lambda: cls_id)
            self.conf = SimpleNamespace(item=lambda: conf)
            self.xyxy = [SimpleNamespace(tolist=lambda: xyxy)]

    call_shapes: list[tuple[int, int]] = []

    class _FakeModel:
        def predict(self, source, conf, iou, device, verbose):
            h, w = source.shape[:2]
            call_shapes.append((w, h))
            boxes = [
                # Below fire threshold (0.50) -> filtered out
                _FakeBox(0, 0.40, [20, 20, 120, 120]),
                # Tiny speckle (2x2 px < 0.001 of 400x400) -> filtered out
                _FakeBox(0, 0.95, [10, 10, 12, 12]),
                # Above smoke threshold (0.25) -> kept!
                _FakeBox(1, 0.30, [50, 50, 150, 150]),
            ]
            return [SimpleNamespace(boxes=boxes, names={0: "fire", 1: "smoke"})]

    detector._model = _FakeModel()
    frame = np.full((400, 400, 3), 120, dtype=np.uint8)

    single_pass = detector.predict(frame, tiling=False)
    assert len(call_shapes) == 1
    assert [(d.label, d.confidence) for d in single_pass] == [("smoke", 0.30)]

    call_shapes.clear()
    tiled = detector.predict(frame, tiling=True)
    assert len(call_shapes) == 5  # 1 full frame + 4 overlapping tiles
    assert len(_generate_tiles(400, 400)) == 4
    assert any(d.label == "smoke" for d in tiled)
