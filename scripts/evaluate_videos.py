import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.evaluation import evaluate_videos, read_video_labels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate clip-level fire/smoke detection on labeled videos."
    )
    parser.add_argument(
        "labels_csv",
        type=Path,
        help="CSV with video_path,fire,smoke columns; labels must be 0 or 1",
    )
    parser.add_argument("--model", type=Path, default=None, help="Override model path (.onnx/.pt)")
    parser.add_argument("--fire-conf", type=float, default=None, help="Fire confidence threshold")
    parser.add_argument("--smoke-conf", type=float, default=None, help="Smoke confidence threshold")
    parser.add_argument(
        "--min-iou",
        type=float,
        default=None,
        help="Minimum frame-to-frame spatial IoU for temporal track confirmation",
    )
    parser.add_argument(
        "--tiling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable 2x2 overlapping tiled inference for small/distant fires",
    )
    parser.add_argument(
        "--enhance-low-light",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable adaptive LAB CLAHE low-light/hazy contrast enhancement",
    )
    parser.add_argument(
        "--motion-filter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable static-object motion/flicker filtering",
    )
    args = parser.parse_args()

    updates: dict[str, object] = {}
    if args.model is not None:
        updates["model_path"] = args.model
    if args.fire_conf is not None:
        updates["fire_confidence_threshold"] = args.fire_conf
    if args.smoke_conf is not None:
        updates["smoke_confidence_threshold"] = args.smoke_conf
    if args.min_iou is not None:
        updates["min_spatial_iou"] = args.min_iou
    if args.tiling is not None:
        updates["tiling_enabled"] = args.tiling
    if args.enhance_low_light is not None:
        updates["enhance_low_light"] = args.enhance_low_light
    if args.motion_filter is not None:
        updates["motion_filter_enabled"] = args.motion_filter

    settings = get_settings().model_copy(update=updates)
    result = evaluate_videos(read_video_labels(args.labels_csv), settings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
