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
    args = parser.parse_args()
    result = evaluate_videos(read_video_labels(args.labels_csv), get_settings())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
