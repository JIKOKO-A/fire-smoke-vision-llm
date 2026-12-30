from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from app.config import Settings
from app.domain import Detection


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
    ) -> tuple[Detection, ...]:
        if not self.ready:
            raise RuntimeError(
                f"Fine-tuned fire/smoke model not found: {self._settings.model_path}"
            )

        threshold = (
            self._settings.confidence_threshold
            if confidence_threshold is None
            else max(0.05, min(0.99, float(confidence_threshold)))
        )

        with self._lock:
            model = self._get_model()
            import torch

            device: int | str = 0 if torch.cuda.is_available() else "cpu"
            results = model.predict(
                source=frame,
                conf=threshold,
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
                coordinates = tuple(int(value) for value in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=label.lower(),
                        confidence=float(box.conf.item()),
                        xyxy=coordinates,  # type: ignore[arg-type]
                    )
                )
        return tuple(detections)

    def _get_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(Path(self._settings.model_path)))
        return self._model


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
