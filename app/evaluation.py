import csv
from collections.abc import Iterable
from pathlib import Path

import cv2

from app.config import Settings
from app.detection import YoloDetector, invoke_detector
from app.domain import Detection
from app.temporal import MotionVerifier, TemporalConfirmer

LABELS = ("fire", "smoke")


def binary_metrics(expected: Iterable[bool], predicted: Iterable[bool]) -> dict[str, int | float]:
    pairs = list(zip(expected, predicted, strict=True))
    true_positive = sum(actual and guess for actual, guess in pairs)
    false_positive = sum(not actual and guess for actual, guess in pairs)
    false_negative = sum(actual and not guess for actual, guess in pairs)
    true_negative = sum(not actual and not guess for actual, guess in pairs)

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    precision = ratio(true_positive, true_positive + false_positive)
    recall = ratio(true_positive, true_positive + false_negative)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "specificity": ratio(true_negative, true_negative + false_positive),
    }


def read_video_labels(labels_csv: Path) -> list[tuple[Path, dict[str, bool]]]:
    with labels_csv.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"video_path", *LABELS}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain video_path, fire, and smoke columns")

        examples: list[tuple[Path, dict[str, bool]]] = []
        for line_number, row in enumerate(reader, start=2):
            value = (row.get("video_path") or "").strip()
            if not value:
                raise ValueError(f"CSV line {line_number} has an empty video_path")
            labels: dict[str, bool] = {}
            for label in LABELS:
                raw = (row.get(label) or "").strip()
                if raw not in {"0", "1"}:
                    raise ValueError(f"CSV line {line_number}: {label} must be 0 or 1")
                labels[label] = raw == "1"
            video_path = Path(value)
            if not video_path.is_absolute():
                video_path = labels_csv.parent / video_path
            if not video_path.is_file():
                raise ValueError(f"CSV line {line_number}: video does not exist: {video_path}")
            examples.append((video_path, labels))
    if not examples:
        raise ValueError("CSV contains no labeled videos")
    return examples


def evaluate_videos(
    examples: list[tuple[Path, dict[str, bool]]],
    settings: Settings,
    detector: YoloDetector | None = None,
) -> dict[str, object]:
    detector = detector or YoloDetector(settings)
    predictions: dict[str, list[bool]] = {label: [] for label in LABELS}
    expected: dict[str, list[bool]] = {label: [] for label in LABELS}
    delays: dict[str, list[float]] = {label: [] for label in LABELS}
    false_positives: dict[str, list[str]] = {label: [] for label in LABELS}
    false_negatives: dict[str, list[str]] = {label: [] for label in LABELS}

    for video_path, labels in examples:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_step = max(1, round(fps * settings.sample_interval_seconds)) if fps > 0 else 1
        confirmer = TemporalConfirmer(
            settings.confirmation_window,
            settings.min_positive_frames,
            min_spatial_iou=settings.min_spatial_iou,
        )
        motion_verifier = MotionVerifier() if settings.motion_filter_enabled else None
        detected_labels: set[str] = set()
        first_confirmed_at: dict[str, float] = {}
        frame_index = -1
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frame_index += 1
                if frame_index % frame_step:
                    continue
                detections = invoke_detector(detector, frame)
                if motion_verifier is not None:
                    detections = motion_verifier.filter(frame, detections)
                confirmed = confirmer.add(detections)
                timestamp = frame_index / fps if fps > 0 else 0.0
                if confirmed:
                    for detection in confirmed:
                        for canonical in _canonical_labels(detection):
                            detected_labels.add(canonical)
                            first_confirmed_at.setdefault(canonical, round(timestamp, 2))
                elif not confirmer.has_recent_positives:
                    confirmer.reset()
        finally:
            capture.release()
        if frame_index < 0:
            raise ValueError(f"Video contains no readable frames: {video_path}")

        for label in LABELS:
            is_expected = labels[label]
            is_predicted = label in detected_labels
            expected[label].append(is_expected)
            predictions[label].append(is_predicted)
            if is_expected and is_predicted and label in first_confirmed_at:
                delays[label].append(first_confirmed_at[label])
            elif not is_expected and is_predicted:
                false_positives[label].append(video_path.name)
            elif is_expected and not is_predicted:
                false_negatives[label].append(video_path.name)

    label_summary: dict[str, dict[str, object]] = {}
    for label in LABELS:
        metrics: dict[str, object] = dict(binary_metrics(expected[label], predictions[label]))
        metrics["mean_first_detection_seconds"] = (
            round(sum(delays[label]) / len(delays[label]), 2) if delays[label] else None
        )
        metrics["false_positives"] = false_positives[label]
        metrics["false_negatives"] = false_negatives[label]
        label_summary[label] = metrics

    return {
        "clip_count": len(examples),
        "clip_level_only": True,
        "detection_config": {
            "fire_confidence_threshold": settings.effective_fire_threshold,
            "smoke_confidence_threshold": settings.effective_smoke_threshold,
            "min_spatial_iou": settings.min_spatial_iou,
            "min_box_area_ratio": settings.min_box_area_ratio,
            "enhance_low_light": settings.enhance_low_light,
            "tiling_enabled": settings.tiling_enabled,
            "motion_filter_enabled": settings.motion_filter_enabled,
        },
        "labels": label_summary,
    }


def _canonical_labels(detection: Detection) -> set[str]:
    label = detection.label.strip().lower().replace("_", " ").replace("-", " ")
    if label in {"fire", "flame"}:
        return {"fire"}
    if label == "smoke":
        return {"smoke"}
    if label in {
        "fire smoke",
        "smoke fire",
        "fire and smoke",
        "smoke and fire",
        "flame and smoke",
        "smoke and flame",
    }:
        return {"fire", "smoke"}
    return set()
