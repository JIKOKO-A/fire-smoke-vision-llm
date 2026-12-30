from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from app.config import Settings
from app.domain import Detection
from app.temporal import box_iou

LOW_LIGHT_MEAN_L_THRESHOLD = 65.0
LOW_CONTRAST_STD_L_THRESHOLD = 30.0
MIN_TILING_DIMENSION = 320


def is_fire_or_smoke(label: str) -> bool:
    normalized = label.strip().lower().replace("_", " ").replace("-", " ")
    return normalized in {
        "fire",
        "flame",
        "smoke",
        "fire smoke",
        "smoke fire",
        "fire and smoke",
        "smoke and fire",
        "flame and smoke",
        "smoke and flame",
    }


def _threshold_for_label(
    label: str,
    fire_threshold: float,
    smoke_threshold: float,
) -> float:
    normalized = label.strip().lower()
    has_fire = "fire" in normalized or "flame" in normalized
    has_smoke = "smoke" in normalized
    if has_fire and has_smoke:
        return min(fire_threshold, smoke_threshold)
    if has_fire:
        return fire_threshold
    if has_smoke:
        return smoke_threshold
    return min(fire_threshold, smoke_threshold)


def enhance_low_light_frame(frame: np.ndarray) -> tuple[np.ndarray, bool]:
    """Apply gentle LAB luminance CLAHE only when the frame is dark or hazy.

    Preserves A/B chromaticity channels so flame hues and smoke tints stay accurate,
    and returns the original frame untouched on normal daylight scenes.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        return frame, False
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    mean_l = float(l_channel.mean())
    std_l = float(l_channel.std())
    if mean_l >= LOW_LIGHT_MEAN_L_THRESHOLD and std_l >= LOW_CONTRAST_STD_L_THRESHOLD:
        return frame, False
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True


def nms_detections(
    detections: Iterable[Detection],
    iou_threshold: float = 0.45,
) -> tuple[Detection, ...]:
    """Class-aware Non-Maximum Suppression to merge overlapping/tiled detections."""
    ordered = sorted(detections, key=lambda item: item.confidence, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        suppressed = False
        for existing in kept:
            if existing.label == candidate.label and (
                box_iou(existing.xyxy, candidate.xyxy) >= iou_threshold
            ):
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return tuple(kept)


def _generate_tiles(
    width: int,
    height: int,
    overlap: float = 0.15,
) -> list[tuple[int, int, int, int]]:
    half_w = width / 2.0
    half_h = height / 2.0
    pad_x = width * (overlap / 2.0)
    pad_y = height * (overlap / 2.0)
    x_splits = [
        (0, min(width, round(half_w + pad_x))),
        (max(0, round(half_w - pad_x)), width),
    ]
    y_splits = [
        (0, min(height, round(half_h + pad_y))),
        (max(0, round(half_h - pad_y)), height),
    ]
    tiles: list[tuple[int, int, int, int]] = []
    for ty1, ty2 in y_splits:
        for tx1, tx2 in x_splits:
            if tx2 - tx1 >= 64 and ty2 - ty1 >= 64:
                tiles.append((tx1, ty1, tx2, ty2))
    return tiles


class YoloDetector:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any | None = None
        self._lock = Lock()

    @property
    def ready(self) -> bool:
        return self._settings.model_path.is_file()

    def predict(
        self,
        frame: np.ndarray,
        confidence_threshold: float | None = None,
        *,
        fire_threshold: float | None = None,
        smoke_threshold: float | None = None,
        enhance_low_light: bool | None = None,
        tiling: bool | None = None,
    ) -> tuple[Detection, ...]:
        if not self.ready:
            raise RuntimeError(
                f"Fine-tuned fire/smoke model not found: {self._settings.model_path}"
            )

        base_fire = (
            self._settings.effective_fire_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        base_smoke = (
            self._settings.effective_smoke_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        eff_fire = max(
            0.05, min(0.99, float(fire_threshold if fire_threshold is not None else base_fire))
        )
        eff_smoke = max(
            0.05, min(0.99, float(smoke_threshold if smoke_threshold is not None else base_smoke))
        )
        min_conf = min(eff_fire, eff_smoke)

        use_enhance = (
            self._settings.enhance_low_light
            if enhance_low_light is None
            else bool(enhance_low_light)
        )
        use_tiling = self._settings.tiling_enabled if tiling is None else bool(tiling)

        working_frame = enhance_low_light_frame(frame)[0] if use_enhance else frame
        height, width = working_frame.shape[:2]
        frame_area = float(max(1, width * height))
        min_area_px = self._settings.min_box_area_ratio * frame_area
        iou_thresh = self._settings.nms_iou_threshold

        with self._lock:
            model = self._get_model()
            import torch

            device: int | str = 0 if torch.cuda.is_available() else "cpu"
            raw_detections = self._run_single_pass(
                model,
                working_frame,
                conf=min_conf,
                iou=iou_thresh,
                device=device,
                offset_x=0,
                offset_y=0,
                frame_width=width,
                frame_height=height,
            )
            if use_tiling and width >= MIN_TILING_DIMENSION and height >= MIN_TILING_DIMENSION:
                for tx1, ty1, tx2, ty2 in _generate_tiles(width, height):
                    crop = working_frame[ty1:ty2, tx1:tx2]
                    raw_detections.extend(
                        self._run_single_pass(
                            model,
                            crop,
                            conf=min_conf,
                            iou=iou_thresh,
                            device=device,
                            offset_x=tx1,
                            offset_y=ty1,
                            frame_width=width,
                            frame_height=height,
                        )
                    )

        filtered: list[Detection] = []
        for det in raw_detections:
            x1, y1, x2, y2 = det.xyxy
            box_area = float(max(0, x2 - x1) * max(0, y2 - y1))
            if box_area <= 0 or box_area < min_area_px:
                continue
            required_conf = _threshold_for_label(det.label, eff_fire, eff_smoke)
            if det.confidence < required_conf:
                continue
            filtered.append(det)

        return nms_detections(filtered, iou_threshold=iou_thresh)

    def _run_single_pass(
        self,
        model: Any,
        image: np.ndarray,
        *,
        conf: float,
        iou: float,
        device: int | str,
        offset_x: int,
        offset_y: int,
        frame_width: int,
        frame_height: int,
    ) -> list[Detection]:
        results = model.predict(
            source=image,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = str(names[class_id])
                if not is_fire_or_smoke(label):
                    continue
                raw_x1, raw_y1, raw_x2, raw_y2 = (int(value) for value in box.xyxy[0].tolist())
                x1 = max(0, min(frame_width - 1, raw_x1 + offset_x))
                y1 = max(0, min(frame_height - 1, raw_y1 + offset_y))
                x2 = max(0, min(frame_width, raw_x2 + offset_x))
                y2 = max(0, min(frame_height, raw_y2 + offset_y))
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append(
                    Detection(
                        label=label.lower(),
                        confidence=float(box.conf.item()),
                        xyxy=(x1, y1, x2, y2),
                    )
                )
        return detections

    def _get_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(Path(self._settings.model_path)))
        return self._model


def invoke_detector(
    detector: Any,
    frame: np.ndarray,
    *,
    confidence_threshold: float | None = None,
    fire_threshold: float | None = None,
    smoke_threshold: float | None = None,
    enhance_low_light: bool | None = None,
    tiling: bool | None = None,
) -> tuple[Detection, ...]:
    """Call detector.predict while staying compatible with minimal test doubles."""
    kwargs: dict[str, Any] = {}
    if confidence_threshold is not None:
        kwargs["confidence_threshold"] = confidence_threshold
    if fire_threshold is not None:
        kwargs["fire_threshold"] = fire_threshold
    if smoke_threshold is not None:
        kwargs["smoke_threshold"] = smoke_threshold
    if enhance_low_light is not None:
        kwargs["enhance_low_light"] = enhance_low_light
    if tiling is not None:
        kwargs["tiling"] = tiling
    if not kwargs:
        return detector.predict(frame)
    return detector.predict(frame, **kwargs)


def _color_for_label(label: str) -> tuple[int, int, int]:
    normalized = label.strip().lower()
    if "fire" in normalized or "flame" in normalized:
        return (38, 38, 239)  # Crimson red (BGR)
    if "smoke" in normalized:
        return (11, 158, 245)  # Amber/gold (BGR)
    return (212, 140, 30)


def annotate_frame(
    frame: np.ndarray,
    detections: Iterable[Detection | dict[str, Any]],
    *,
    roi: tuple[float, float, float, float] | None = None,
    hud_text: str | None = None,
) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    if roi is not None:
        rx1 = max(0, min(width - 1, round(roi[0] * width)))
        ry1 = max(0, min(height - 1, round(roi[1] * height)))
        rx2 = max(0, min(width - 1, round(roi[2] * width)))
        ry2 = max(0, min(height - 1, round(roi[3] * height)))
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (248, 189, 56), 2)
        cv2.putText(
            annotated,
            "WATCH ZONE",
            (rx1 + 6, max(18, ry1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (248, 189, 56),
            1,
            cv2.LINE_AA,
        )

    for item in detections:
        if isinstance(item, Detection):
            label = item.label
            confidence = item.confidence
            x1, y1, x2, y2 = item.xyxy
        else:
            label = str(item.get("label", "unknown"))
            confidence = float(item.get("confidence", 0.0))
            bbox = item.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (int(v) for v in bbox)

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))
        color = _color_for_label(label)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        caption = f"{label.upper()} {confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        pill_top = max(0, y1 - text_h - baseline - 6)
        pill_bottom = max(text_h + baseline + 6, y1)
        pill_right = min(width - 1, x1 + text_w + 10)
        cv2.rectangle(annotated, (x1, pill_top), (pill_right, pill_bottom), color, -1)
        cv2.putText(
            annotated,
            caption,
            (x1 + 5, pill_bottom - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if hud_text:
        bar_h = min(30, max(22, height // 12))
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (width, bar_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
        cv2.putText(
            annotated,
            hud_text,
            (8, bar_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    return annotated
