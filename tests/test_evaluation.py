import pytest

from app.evaluation import binary_metrics, read_video_labels


def test_binary_metrics_reports_clip_level_confusion_and_scores() -> None:
    metrics = binary_metrics(
        expected=[True, True, False, False],
        predicted=[True, False, True, False],
    )

    assert metrics == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "specificity": 0.5,
    }


def test_binary_metrics_returns_zero_for_undefined_rates() -> None:
    metrics = binary_metrics(expected=[False], predicted=[False])

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["specificity"] == 1.0


def test_read_video_labels_requires_binary_class_labels(tmp_path) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"placeholder")
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("video_path,fire,smoke\nclip.mp4,yes,0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="fire must be 0 or 1"):
        read_video_labels(csv_path)


def test_read_video_labels_resolves_paths_relative_to_csv(tmp_path) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"placeholder")
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("video_path,fire,smoke\nclip.mp4,1,0\n", encoding="utf-8")

    examples = read_video_labels(csv_path)

    assert examples == [(video_path, {"fire": True, "smoke": False})]
