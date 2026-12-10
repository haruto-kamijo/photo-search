"""Photo source contract and the local folder implementation."""

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path
import stat
from typing import BinaryIO, Protocol

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "HEIF": ".heic"}
SUFFIXES = {*IMAGE_FORMATS.values(), ".jpeg", ".heif"}


class PhotoMissing(FileNotFoundError):
    """The source confirmed that the photo is gone."""


class PhotoUnavailable(OSError):
    """The photo could not be read. Keep any existing index row and retry."""


@dataclass(frozen=True)
class Photo:
    """A globally unique, stable ID and a version that changes with the content.

    For local photos, keep the absolute path as the ID for existing labels.
    A remote source can use a namespaced ID and a JSON-serializable version
    dictionary, for example {"revision": "<provider revision>"}.
    """

    id: str
    version: dict
    locator: object
    metadata: dict | None = None


@dataclass
class PhotoImage:
    image: Image.Image
    taken_at: str | None = None
    route: str | None = None


class PhotoSource(Protocol):
    """A scoped inventory and its image reader.

    Sources with a persistent inventory can expose commit_inventory(removed)
    to advance it after index publication, and close() to release scan resources.
    """

    def photos(self) -> Iterable[Photo]:
        """List the entire scoped inventory. Raise on a failed or incomplete scan."""
        ...

    def owns(self, photo_id: str) -> bool:
        """Identify rows whose absence this source can account for."""
        ...

    def embedding_image(self, photo: Photo, edge: int) -> PhotoImage:
        """Return a detached image. Raise PhotoMissing only for confirmed absence."""
        ...


class FolderSource:
    def __init__(self, root: Path, suffixes=SUFFIXES, limit=None, missing_ok=False):
        self.root = root.expanduser().resolve()
        self.suffixes = suffixes
        self.limit = limit
        self.missing_ok = missing_ok

    def owns(self, photo_id):
        path = Path(photo_id)
        return (self.limit is None and path.is_absolute() and path.is_relative_to(self.root)
                and path.suffix.lower() in self.suffixes)

    def photos(self):
        try:
            root_stat = self.root.stat()
        except FileNotFoundError:
            if self.missing_ok:
                return
            raise
        if not stat.S_ISDIR(root_stat.st_mode):
            raise ValueError(f"写真のフォルダが見つかりません: {self.root}")

        photos = []
        directories = [self.root]
        while directories:
            for path in directories.pop().iterdir():
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    directories.append(path)
                elif stat.S_ISREG(info.st_mode) and path.suffix.lower() in self.suffixes:
                    photos.append(Photo(str(path), file_version(info), path))
        yield from sorted(photos, key=lambda photo: photo.locator)[:self.limit]

    def open(self, photo) -> BinaryIO:
        return photo.locator.open("rb")

    def embedding_image(self, photo, edge):
        try:
            stream = self.open(photo)
        except FileNotFoundError as error:
            raise PhotoMissing(str(error)) from error
        with stream, open_image(stream) as original:
            exif = original.getexif()
            taken_at = exif.get_ifd(34665).get(36867) or exif.get(36867)
            image = resized_image(original, edge)
            if file_version(os.fstat(stream.fileno())) != photo.version:
                image.close()
                raise PhotoUnavailable("一覧の取得後に写真が変更されました")
        return PhotoImage(image, str(taken_at) if taken_at else None)


def file_version(info):
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


def resized_image(original, edge):
    image = ImageOps.exif_transpose(original).convert("RGB")
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return image


def open_image(stream):
    return Image.open(stream, formats=list(IMAGE_FORMATS))
