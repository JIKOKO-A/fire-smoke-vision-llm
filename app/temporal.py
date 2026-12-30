from collections import deque

from app.domain import Detection


class TemporalConfirmer:
    def __init__(self, window_size: int, minimum_positive_frames: int) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be greater than zero")
        if not 0 < minimum_positive_frames <= window_size:
            raise ValueError("minimum_positive_frames must be within the confirmation window")
        self._window_size = window_size
        self._minimum_positive_frames = minimum_positive_frames
        self._frames: deque[tuple[Detection, ...]] = deque(maxlen=window_size)
        self._positive_frames_by_label: dict[str, int] = {}

    def add(self, detections: tuple[Detection, ...]) -> tuple[Detection, ...] | None:
        self._frames.append(detections)
        best_by_label: dict[str, Detection] = {}
        self._positive_frames_by_label: dict[str, int] = {}
        for frame in self._frames:
            best_in_frame: dict[str, Detection] = {}
            for detection in frame:
                current = best_in_frame.get(detection.label)
                if current is None or detection.confidence > current.confidence:
                    best_in_frame[detection.label] = detection
            for label, detection in best_in_frame.items():
                self._positive_frames_by_label[label] = (
                    self._positive_frames_by_label.get(label, 0) + 1
                )
                current = best_by_label.get(label)
                if current is None or detection.confidence > current.confidence:
                    best_by_label[label] = detection

        confirmed = tuple(
            detection
            for label, detection in best_by_label.items()
            if self._positive_frames_by_label[label] >= self._minimum_positive_frames
        )
        return confirmed or None

    def positive_frames_for(self, label: str) -> int:
        return self._positive_frames_by_label.get(label, 0)

    @property
    def positive_frames_by_label(self) -> dict[str, int]:
        return dict(self._positive_frames_by_label)

    @property
    def has_recent_positives(self) -> bool:
        return any(self._frames)

    def reset(self) -> None:
        self._frames.clear()
        self._positive_frames_by_label.clear()
