import argparse
import math
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import cv2
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "test": "test"}
SPLIT_MANIFEST_NAMES = {"train", "val", "valid", "test"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify a downloaded FASDD archive.")
    parser.add_argument("archive", type=Path, help="FASDD ZIP archive.")
    parser.add_argument(
        "--extract-to",
        type=Path,
        required=True,
        help="Destination for verified extraction.",
    )
    return parser.parse_args()


def verify_zip_integrity(archive: Path) -> dict[str, int]:
    with zipfile.ZipFile(archive) as source:
        bad_member = source.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP integrity failure: {bad_member}")
        return {
            "archive_members": len(source.infolist()),
            "uncompressed_bytes": sum(member.file_size for member in source.infolist()),
        }


def extract_zip_safely(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            name = member.filename
            posix_name = PurePosixPath(name)
            windows_name = PureWindowsPath(name)
            if (
                not name
                or "\\" in name
                or posix_name.is_absolute()
                or windows_name.is_absolute()
                or windows_name.drive
                or ".." in posix_name.parts
            ):
                raise ValueError(f"Unsafe archive member path: {name!r}")

            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symbolic links are not allowed in archives: {name!r}")

            target = (destination / Path(*posix_name.parts)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive member escapes extraction directory: {name!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as compressed, target.open("xb") as extracted:
                shutil.copyfileobj(compressed, extracted)


def verify_extracted_dataset(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory not found: {root}")

    image_files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    expected_labels = {
        image: _label_path_for_image(image.relative_to(root), root) for image in image_files
    }
    image_by_label = {label: image for image, label in expected_labels.items()}
    label_files = {
        path
        for path in root.rglob("*.txt")
        if path.is_file()
        and not _is_split_manifest(path, root)
        and (
            "labels" in (part.lower() for part in path.relative_to(root).parts)
            or path in image_by_label
        )
    }

    invalid_labels = 0
    class_ids: set[int] = set()
    class_ids_by_split = {"train": set(), "val": set(), "test": set()}
    for label_path in sorted(label_files):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if not _valid_yolo_detection(fields):
                invalid_labels += 1
                continue
            class_id = int(fields[0])
            class_ids.add(class_id)
            split = _split_for_path(label_path.relative_to(root))
            if split in class_ids_by_split:
                class_ids_by_split[split].add(class_id)

    corrupt_images = sum(cv2.imread(str(path)) is None for path in image_files)
    paired_labels = sum(label.is_file() for label in expected_labels.values())
    orphan_labels = len(label_files - set(expected_labels.values()))
    split_counts = {"train": 0, "val": 0, "test": 0, "unassigned": 0}
    for image_path in image_files:
        split = _split_for_path(image_path.relative_to(root))
        split_counts[split] += 1

    manifest_missing_images = _count_missing_manifest_images(root, set(image_files))
    class_names, yaml_path, configured_splits, missing_yaml_paths = _read_dataset_config(root)
    unknown_class_ids = (
        sorted(class_id for class_id in class_ids if str(class_id) not in class_names)
        if class_names
        else []
    )
    return {
        "images": len(image_files),
        "label_files": len(label_files),
        "paired_images_with_labels": paired_labels,
        "images_without_label_files": len(image_files) - paired_labels,
        "orphan_label_files": orphan_labels,
        "invalid_label_records": invalid_labels,
        "corrupt_images": corrupt_images,
        "class_ids": sorted(class_ids),
        "class_names": class_names,
        "unknown_class_ids": unknown_class_ids,
        "class_ids_by_split": {split: sorted(ids) for split, ids in class_ids_by_split.items()},
        "images_by_split": split_counts,
        "manifest_missing_images": manifest_missing_images,
        "data_yaml": str(yaml_path.relative_to(root)) if yaml_path else None,
        "configured_splits": configured_splits,
        "missing_yaml_split_paths": missing_yaml_paths,
    }


def _label_path_for_image(image_relative_path: Path, root: Path) -> Path:
    parts = list(image_relative_path.parts)
    image_index = next((i for i, part in enumerate(parts) if part.lower() == "images"), None)
    if image_index is not None:
        parts[image_index] = "labels"
        return root.joinpath(*parts).with_suffix(".txt")
    return root.joinpath(*parts).with_suffix(".txt")


def _valid_yolo_detection(fields: list[str]) -> bool:
    if len(fields) != 5:
        return False
    try:
        class_id = int(fields[0])
        center_x, center_y, width, height = (float(value) for value in fields[1:])
    except ValueError:
        return False
    if class_id < 0 or not all(
        math.isfinite(value) for value in (center_x, center_y, width, height)
    ):
        return False
    return (
        0.0 <= center_x <= 1.0
        and 0.0 <= center_y <= 1.0
        and 0.0 < width <= 1.0
        and 0.0 < height <= 1.0
        and center_x - width / 2 >= 0.0
        and center_x + width / 2 <= 1.0
        and center_y - height / 2 >= 0.0
        and center_y + height / 2 <= 1.0
    )


def _split_for_path(relative_path: Path) -> str:
    for part in relative_path.parts:
        split = SPLIT_NAMES.get(part.lower())
        if split:
            return split
    return "unassigned"


def _count_missing_manifest_images(root: Path, images: set[Path]) -> int:
    image_paths = {path.resolve() for path in images}
    missing = 0
    for manifest in root.rglob("*.txt"):
        if not _is_split_manifest(manifest, root):
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if not entry:
                continue
            listed_path = Path(entry)
            candidates = (
                [listed_path]
                if listed_path.is_absolute()
                else [root / listed_path, manifest.parent / listed_path]
            )
            if not any(candidate.resolve() in image_paths for candidate in candidates):
                missing += 1
    return missing


def _is_split_manifest(path: Path, root: Path) -> bool:
    relative_parts = {part.lower() for part in path.relative_to(root).parts}
    return path.stem.lower() in SPLIT_MANIFEST_NAMES and "labels" not in relative_parts


def _read_dataset_config(
    root: Path,
) -> tuple[dict[str, str], Path | None, dict[str, list[str]], list[str]]:
    yaml_files = sorted(root.rglob("data.yaml"))
    if not yaml_files:
        class_file = root / "classes.txt"
        if class_file.is_file():
            names = class_file.read_text(encoding="utf-8").splitlines()
            return (
                {str(index): name.strip() for index, name in enumerate(names) if name.strip()},
                None,
                {},
                [],
            )
        return {}, None, {}, []

    yaml_path = root / "data.yaml" if (root / "data.yaml").is_file() else yaml_files[0]
    content = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(content, dict):
        raise TypeError(f"Dataset YAML must contain a mapping: {yaml_path}")
    names = content.get("names", {})
    if isinstance(names, list):
        class_names = {str(index): str(name) for index, name in enumerate(names)}
    elif isinstance(names, dict):
        class_names = {str(class_id): str(name) for class_id, name in names.items()}
    else:
        class_names = {}

    configured_splits: dict[str, list[str]] = {}
    missing: list[str] = []
    dataset_root = Path(content.get("path") or yaml_path.parent)
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()
    for split in ("train", "val", "test"):
        value = content.get(split)
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        configured_splits[split] = [str(path) for path in values]
        for split_path in values:
            resolved = Path(split_path)
            if not resolved.is_absolute():
                resolved = dataset_root / resolved
            if not resolved.exists():
                missing.append(f"{split}: {split_path}")
    return class_names, yaml_path, configured_splits, missing


def main() -> None:
    args = parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(f"Archive not found: {args.archive}")
    archive_counts = verify_zip_integrity(args.archive)
    extract_zip_safely(args.archive, args.extract_to)
    dataset_counts = verify_extracted_dataset(args.extract_to)
    print({"archive": archive_counts, "dataset": dataset_counts})
    if dataset_counts["corrupt_images"]:
        raise RuntimeError(f"Corrupt images found: {dataset_counts['corrupt_images']}")
    if dataset_counts["invalid_label_records"]:
        raise RuntimeError(f"Invalid YOLO records found: {dataset_counts['invalid_label_records']}")
    if dataset_counts["orphan_label_files"]:
        raise RuntimeError(f"Orphan label files found: {dataset_counts['orphan_label_files']}")
    if dataset_counts["manifest_missing_images"]:
        raise RuntimeError(
            f"Split manifests reference missing images: {dataset_counts['manifest_missing_images']}"
        )
    if dataset_counts["missing_yaml_split_paths"]:
        raise RuntimeError(
            f"data.yaml references missing split paths: {dataset_counts['missing_yaml_split_paths']}"
        )
    if dataset_counts["unknown_class_ids"]:
        raise RuntimeError(
            f"YOLO annotations use IDs absent from data.yaml: {dataset_counts['unknown_class_ids']}"
        )


if __name__ == "__main__":
    main()
