import os
from datetime import datetime, timedelta, timezone

import pytest

from scripts.purge_media import find_expired_media


def test_find_expired_media_only_returns_old_files_inside_media_roots(tmp_path) -> None:
    media_root = tmp_path / "uploads"
    media_root.mkdir()
    old_file = media_root / "old.mp4"
    old_file.write_bytes(b"old")
    recent_file = media_root / "recent.mp4"
    recent_file.write_bytes(b"recent")
    now = datetime.now(timezone.utc)
    old_time = (now - timedelta(days=40)).timestamp()
    os.utime(old_file, (old_time, old_time))

    expired = find_expired_media((media_root,), older_than_days=30, now=now)

    assert expired == [old_file.resolve()]
    assert old_file.exists()


def test_find_expired_media_rejects_nonpositive_retention(tmp_path) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        find_expired_media((tmp_path,), older_than_days=0)


def test_find_expired_media_rejects_symlinked_media_root(tmp_path) -> None:
    target = tmp_path / "actual"
    target.mkdir()
    link = tmp_path / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is not permitted in this environment")

    with pytest.raises(ValueError, match="must not be a symlink"):
        find_expired_media((link,), older_than_days=30)
