import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.config import get_settings


def find_expired_media(
    roots: tuple[Path, ...],
    older_than_days: int,
    now: datetime | None = None,
) -> list[Path]:
    if older_than_days <= 0:
        raise ValueError("older_than_days must be greater than zero")
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=older_than_days)
    expired: set[Path] = set()
    for root in roots:
        if root.is_symlink():
            raise ValueError(f"Media directory must not be a symlink: {root}")
        if not root.exists():
            continue
        resolved_root = root.resolve()
        if not resolved_root.is_dir():
            raise ValueError(f"Media path is not a directory: {root}")
        for path in resolved_root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            if datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) < cutoff:
                expired.add(path)
    return sorted(expired)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview or delete expired uploaded videos and incident evidence."
    )
    parser.add_argument("--older-than-days", type=int, required=True)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete listed files; without this flag the command is a dry run.",
    )
    args = parser.parse_args()
    settings = get_settings()
    roots = (settings.upload_dir, settings.evidence_dir)
    candidates = find_expired_media(roots, args.older_than_days)
    if not candidates:
        print("No expired media files found.")
        return

    action = "Deleting" if args.apply else "Would delete"
    for path in candidates:
        print(f"{action}: {path}")
    if args.apply:
        for path in candidates:
            path.unlink()
        print(f"Deleted {len(candidates)} media file(s).")
    else:
        print(f"Dry run: {len(candidates)} file(s); pass --apply to delete them.")


if __name__ == "__main__":
    main()
