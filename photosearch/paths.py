"""Paths managed inside the photo search work directory."""

import csv
import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import NamedTemporaryFile

THUMB_NAME = re.compile(r"[0-9a-f]{64}\.jpg")


class LinkedPathError(ValueError):
    pass


def is_link(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def require_unlinked(path):
    if is_link(path):
        raise LinkedPathError(f"リンクは作業フォルダに使えません: {path}")
    return path


def thumbnail_path(work_dir, value):
    if not isinstance(value, str):
        return None
    relative = Path(value)
    if relative.parent != Path("thumbs") or not THUMB_NAME.fullmatch(relative.name):
        return None
    path = work_dir / relative
    if not is_link(path.parent) and not is_link(path):
        return path
    return None


def protect_token(path):
    if os.name == "nt":
        who = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], check=True, capture_output=True, text=True)
        sid = next(csv.reader(who.stdout.strip().splitlines()))[1]
        subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"*{sid}:F"],
                       check=True, capture_output=True)
    else:
        path.chmod(0o600)


def replace_text(path, contents, *, private=False):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            if private:
                protect_token(staged)
            temporary.write(contents)
            temporary.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def in_checkout(path):
    # A wheel installed in a checkout's .venv can still locate that checkout.
    return any((root / "pyproject.toml").is_file() and (root / "photosearch/cli.py").is_file()
               for root in (path, *path.parents))
