from collections import deque

import cv2
import numpy as np

from app.domain import Detection


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


class TemporalConfirmer:
    """Spatio-temporal multi-frame confirmer.

    Requires detections of the same class to appear in at least
    ``minimum_positive_frames`` distinct frames within the sliding window of
    ``window_size`` frames AND maintain spatial overlap (``IoU >= min_spatial_iou``)
    so disconnected reflections or fast-moving objects jumping across the frame do
    not falsely confirm. When confirmed, returns the most recent spatially matched
    detection so saved evidence boxes align accurately with the current frame.
    """

    def __init__(
        self,
        window_size: int,
        minimum_positive_frames: int,
        min_spatial_iou: float = 0.10,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be greater than zero")
        if not 0 < minimum_positive_frames <= window_size:
            raise ValueError("minimum_positive_frames must be within the confirmation window")
        if not 0.0 <= min_spatial_iou <= 1.0:
            raise ValueError("min_spatial_iou must be between 0.0 and 1.0")
        self._window_size = window_size
        self._minimum_positive_frames = minimum_positive_frames
        self._min_spatial_iou = min_spatial_iou
        self._frames: deque[tuple[Detection, ...]] = deque(maxlen=window_size)
        self._positive_frames_by_label: dict[str, int] = {}

    def add(self, detections: tuple[Detection, ...]) -> tuple[Detection, ...] | None:
        self._frames.append(detections)
        by_label: dict[str, list[tuple[int, Detection]]] = {}
        for frame_slot, frame_dets in enumerate(self._frames):
            for det in frame_dets:
                by_label.setdefault(det.label, []).append((frame_slot, det))

        self._positive_frames_by_label = {}
        confirmed: list[Detection] = []

        for label, items in by_label.items():
            clusters = self._spatial_clusters(items)
            best_cluster: list[tuple[int, Detection]] | None = None
            best_key: tuple[int, int, float] = (-1, -1, -1.0)
            for cluster in clusters:
                distinct_frames = len({slot for slot, _ in cluster})
                latest_slot = max(slot for slot, _ in cluster)
                peak_conf = max(det.confidence for _, det in cluster)
                key = (distinct_frames, latest_slot, peak_conf)
                if key > best_key:
                    best_key = key
                    best_cluster = cluster

            if best_cluster is None:
                continue

            distinct_frames = best_key[0]
            self._positive_frames_by_label[label] = distinct_frames
            if distinct_frames >= self._minimum_positive_frames:
                latest_slot = max(slot for slot, _ in best_cluster)
                latest_candidates = [det for slot, det in best_cluster if slot == latest_slot]
                chosen = max(latest_candidates, key=lambda item: item.confidence)
                confirmed.append(chosen)

        return tuple(confirmed) or None

    def _spatial_clusters(
        self, items: list[tuple[int, Detection]]
    ) -> list[list[tuple[int, Detection]]]:
        if self._min_spatial_iou <= 0.0 or len(items) <= 1:
            return [items]

        n = len(items)
        visited = [False] * n
        clusters: list[list[tuple[int, Detection]]] = []
        for start in range(n):
            if visited[start]:
                continue
            visited[start] = True
            queue = [start]
            cluster: list[tuple[int, Detection]] = []
            while queue:
                idx = queue.pop()
                slot_a, det_a = items[idx]
                cluster.append((slot_a, det_a))
                for nxt in range(n):
                    if visited[nxt]:
                        continue
                    slot_b, det_b = items[nxt]
                    if slot_a == slot_b:
                        continue
                    if box_iou(det_a.xyxy, det_b.xyxy) >= self._min_spatial_iou:
                        visited[nxt] = True
                        queue.append(nxt)
            clusters.append(cluster)
        return clusters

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


class MotionVerifier:
    """Optional frame-difference motion/flicker filter for fixed cameras.

    Real flames flicker and smoke plumes billow/drift across frames, whereas static
    false positives (red exit signs, glowing lamps, posters) produce near-zero pixel
    change inside their bounding boxes when the camera is stationary.
    """

    def __init__(
        self,
        min_mean_diff: float = 2.5,
        max_global_shift_diff: float = 28.0,
    ) -> None:
        self._min_mean_diff = min_mean_diff
        self._max_global_shift_diff = max_global_shift_diff
        self._prev_gray: np.ndarray | None = None

    def filter(
        self,
        frame: np.ndarray,
        detections: tuple[Detection, ...],
    ) -> tuple[Detection, ...]:
        height, width = frame.shape[:2]
        scale = min(1.0, 320.0 / max(1, width))
        small_w = max(16, round(width * scale))
        small_h = max(16, round(height * scale))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        prev = self._prev_gray
        self._prev_gray = gray
        if prev is None or prev.shape != gray.shape or not detections:
            return detections

        diff = cv2.absdiff(gray, prev)
        if float(np.median(diff)) > self._max_global_shift_diff:
            return detections

        sx = small_w / float(max(1, width))
        sy = small_h / float(max(1, height))
        kept: list[Detection] = []
        for det in detections:
            x1 = max(0, min(small_w - 1, int(det.xyxy[0] * sx)))
            y1 = max(0, min(small_h - 1, int(det.xyxy[1] * sy)))
            x2 = max(x1 + 1, min(small_w, int(np.ceil(det.xyxy[2] * sx))))
            y2 = max(y1 + 1, min(small_h, int(np.ceil(det.xyxy[3] * sy))))
            patch = diff[y1:y2, x1:x2]
            if patch.size == 0 or float(patch.mean()) >= self._min_mean_diff:
                kept.append(det)
        return tuple(kept)

    def reset(self) -> None:
        self._prev_gray = None
