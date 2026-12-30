import zipfile

import cv2
import numpy as np
import pytest

from scripts.verify_fasdd import extract_zip_safely, verify_extracted_dataset


def test_dataset_audit_reports_pairs_classes_splits_and_orphans(tmp_path) -> None:
    root = tmp_path / "dataset"
    train_images = root / "images" / "train"
    val_images = root / "images" / "val"
    train_labels = root / "labels" / "train"
    train_images.mkdir(parents=True)
    val_images.mkdir(parents=True)
    train_labels.mkdir(parents=True)
    assert cv2.imwrite(str(train_images / "fire.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))
    assert cv2.imwrite(str(val_images / "negative.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))
    (train_labels / "fire.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    (train_labels / "orphan.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: fire\n  1: smoke\n",
        encoding="utf-8",
    )

    report = verify_extracted_dataset(root)

    assert report["images"] == 2
    assert report["paired_images_with_labels"] == 1
    assert report["orphan_label_files"] == 1
    assert report["class_ids"] == [0, 1]
    assert report["class_names"] == {"0": "fire", "1": "smoke"}
    assert report["images_by_split"] == {"train": 1, "val": 1, "test": 0, "unassigned": 0}
    assert report["missing_yaml_split_paths"] == []


def test_safe_extraction_rejects_parent_directory_traversal(tmp_path) -> None:
    archive = tmp_path / "unsafe.zip"
    destination = tmp_path / "out"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr("../escaped.txt", "not allowed")

    with pytest.raises(ValueError, match="Unsafe archive member path"):
        extract_zip_safely(archive, destination)

    assert not (tmp_path / "escaped.txt").exists()


def test_dataset_audit_flags_invalid_yolo_boxes_and_missing_splits(tmp_path) -> None:
    root = tmp_path / "dataset"
    image_dir = root / "images" / "train"
    label_dir = root / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    assert cv2.imwrite(str(image_dir / "fire.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))
    (label_dir / "fire.txt").write_text("0 0.5 0.5 1.2 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: [fire]\n",
        encoding="utf-8",
    )

    report = verify_extracted_dataset(root)

    assert report["invalid_label_records"] == 1
    assert report["missing_yaml_split_paths"] == ["val: images/val"]
