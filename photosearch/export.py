"""Prepare and write the same photo selection for the CLI and HTTP."""

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import errno
from io import BytesIO, StringIO
from itertools import chain
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import unicodedata
from urllib.parse import quote
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

from photosearch.lock import file_lock
from photosearch.paths import require_unlinked, thumbnail_path
from photosearch.search import photo_id
from photosearch.sources import IMAGE_FORMATS, PhotoUnavailable, resized_image
from photosearch.sources.drive import DriveSource, drive_paths, google_url

CHUNK_SIZE = 64 * 1024
HEADER_LIMIT = 1024 * 1024
COLUMNS = ("id", "file", "source", "location", "taken_at", "size", "query", "model", "score", "note")
CONTEXT_FIELDS = {"query", "model", "score"}
RESERVED_NAMES = re.compile(r"(?i:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])")


class ExportBusy(ValueError):
    pass


class ExportLimit(ValueError):
    pass


class ExportSourceError(ValueError):
    pass


class ExportWriteError(Exception):
    pass


def safe_name(value, default):
    name = "".join("_" if char in '<>:"/\\|?*' or unicodedata.category(char).startswith("C")
                   else char for char in unicodedata.normalize("NFC", value))
    while ".." in name:
        name = name.replace("..", "_")
    name = name.strip(" .") or default
    if RESERVED_NAMES.fullmatch(name.partition(".")[0].rstrip()):
        name = "_" + name
    # Reserve room for the extension and collision suffix on common filesystems.
    return name.encode("utf-8")[:180].decode("utf-8", errors="ignore").rstrip(" .") or default


def numbered(name, number, extension=""):
    return name + (f"-{number}" if number > 1 else "") + extension


def absolute_path(value):
    path = Path(value).expanduser()
    if ".." in path.parts:
        raise ValueError("パスに .. は使えません")
    return path.absolute()


class Directory:
    """Use directory-relative operations, pinning each component on POSIX."""

    def __init__(self, path, fd):
        self.path = path
        self.fd = fd

    def target(self, name):
        return name if self.fd is not None else require_unlinked(self.path / name)

    def mkdir(self, name):
        os.mkdir(self.target(name), mode=0o700, dir_fd=self.fd)

    def open(self, name, flags, mode=0o600):
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        return os.open(self.target(name), flags, mode, dir_fd=self.fd)

    def unlink(self, name):
        os.unlink(self.target(name), dir_fd=self.fd)

    def publish(self, staged, name):
        try:
            os.link(self.target(staged), self.target(name), src_dir_fd=self.fd, dst_dir_fd=self.fd)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.ENOTSUP) and getattr(error, "winerror", None) != 1:
                raise
            # Volumes without hard links can reserve the final name exclusively
            # after the staged file is complete, then rename over that reservation.
            fd = self.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            os.close(fd)
            try:
                os.replace(self.target(staged), self.target(name), src_dir_fd=self.fd, dst_dir_fd=self.fd)
            except BaseException:
                self.unlink(name)
                raise

    def rmdir(self, name):
        os.rmdir(self.target(name), dir_fd=self.fd)

    @contextmanager
    def child(self, name):
        path = self.path / name
        if self.fd is None:
            require_unlinked(path)
            if not path.is_dir():
                raise NotADirectoryError(path)
            yield Directory(path, None)
        else:
            fd = self.open(name, os.O_RDONLY | os.O_DIRECTORY)
            try:
                yield Directory(path, fd)
            finally:
                os.close(fd)

    @contextmanager
    def staging(self):
        name = ".export-" + uuid4().hex
        with os.fdopen(self.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL), "w+b") as stream:
            try:
                yield stream, name
            finally:
                # Close before unlinking on platforms with mandatory sharing rules.
                stream.close()
                try:
                    self.unlink(name)
                except FileNotFoundError:
                    pass


@contextmanager
def open_directory(path, *, create=False):
    path = absolute_path(path)
    root = Path(path.anchor)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY) if os.name != "nt" else None
    directory = Directory(root, fd)
    try:
        for name in path.parts[1:]:
            if create:
                try:
                    directory.mkdir(name)
                except FileExistsError:
                    pass
            with directory.child(name) as child:
                # Keep only the next directory descriptor across iterations.
                next_fd = os.dup(child.fd) if child.fd is not None else None
            if directory.fd is not None:
                os.close(directory.fd)
            directory = Directory(child.path, next_fd)
        yield directory
    finally:
        if directory.fd is not None:
            os.close(directory.fd)


@contextmanager
def open_photo(path):
    with open_directory(path.parent) as directory:
        fd = directory.open(path.name, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("通常のファイルではありません")
            yield stream


def blocks(stream):
    while block := stream.read(CHUNK_SIZE):
        yield block


@contextmanager
def export_lock(work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(work_dir / ".export.lock", blocking=False) as acquired:
        if not acquired:
            raise ExportBusy("書き出し中です")
        yield


@dataclass(frozen=True)
class ExportRequest:
    ids: list
    name: str
    size: str
    naming: str
    manifest: bool
    context: dict

    @classmethod
    def parse(cls, data, max_items):
        ids = data.get("ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("ids に写真 ID の配列を指定してください")
        if len(ids) > max_items:
            raise ExportLimit(f"書き出しの枚数上限は {max_items} 枚です")
        if any(not isinstance(key, str) or not key or len(key) > 4096 for key in ids):
            raise ValueError("ids に有効な写真 ID を指定してください")
        name = data.get("name", "photos")
        if (not isinstance(name, str) or not name.strip() or Path(name).is_absolute()
                or PureWindowsPath(name).anchor or ".." in re.split(r"[/\\]", name)):
            raise ValueError("name に書き出しフォルダの名前を指定してください")
        size, naming = data.get("size", "original"), data.get("naming", "original")
        manifest, context = data.get("manifest", True), data.get("context")
        if size not in ("original", "thumb") or naming not in ("original", "date") or type(manifest) is not bool:
            raise ValueError("size・naming・manifest の指定が正しくありません")
        if context is None:
            context = {}
        if not isinstance(context, dict):
            raise ValueError("context はオブジェクトで指定してください")
        keys = (set(ids) & context.keys()) - CONTEXT_FIELDS
        for fields in [context, *(context[key] for key in keys)]:
            if not isinstance(fields, dict):
                raise ValueError("写真ごとの context はオブジェクトで指定してください")
            for field in CONTEXT_FIELDS & fields.keys():
                value = fields[field]
                valid = (type(value) in (int, float) and (type(value) is int or math.isfinite(value))
                         if field == "score" else isinstance(value, str))
                if value is not None and not valid:
                    raise ValueError(f"context の {field} が正しくありません")
        return cls(ids, safe_name(name, "photos"), size, naming, manifest, context)


@dataclass
class Item:
    manifest: dict
    filename: str
    estimated: int | None
    local: Path | None
    version: dict | None = None


def estimated_bytes(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,20}", value):
        return int(value)
    return None


def image_extension(stream):
    with Image.open(stream) as image:
        if image.format in IMAGE_FORMATS:
            return IMAGE_FORMATS[image.format]
        if image.format == "MPO":
            # Many cameras store JPEGs with an embedded preview, which Pillow reports as MPO.
            return ".jpg"
        for extension, image_format in Image.registered_extensions().items():
            if image_format == image.format:
                return extension
    raise PhotoUnavailable("画像の形式を確認できません")


def remote_header(iterator):
    header = bytearray()
    for block in iterator:
        header.extend(block)
        try:
            extension = image_extension(BytesIO(header))
        except (OSError, ValueError, SyntaxError):
            if len(header) < HEADER_LIMIT:
                continue
            break
        return extension, header
    raise PhotoUnavailable("Drive の画像の形式を確認できません")


class Export:
    def __init__(self, app, engines, request, *, max_bytes=None):
        self.app = app
        self.request = request
        self.items = []
        self.skipped = []
        self.maximum = app.config.export_max_bytes
        if max_bytes is not None:
            self.maximum = min(self.maximum, max_bytes)
        self.written = 0
        self.used_names = {"manifest.csv", "manifest.json"} if request.manifest else set()
        wanted = set(request.ids)
        rows = {}
        for engine in engines.values():
            for row in engine.index.rows:
                key = photo_id(row["path"])
                if key in wanted:
                    rows.setdefault(key, row)
            if len(rows) == len(wanted):
                break
        roots = tuple(absolute_path(root) for root in (*app.config.folders, app.uploads))
        total = 0
        for key in request.ids:
            try:
                item = self.prepare(key, rows.get(key), roots)
            except ExportSourceError as error:
                self.skipped.append({"id": key, "reason": str(error)})
            else:
                self.items.append(item)
                total += item.estimated or 0
        if total > self.maximum:
            raise ExportLimit(f"書き出しの容量上限は {self.maximum} バイトです（見積もり {total} バイト）")

    def prepare(self, key, row, roots):
        if row is None:
            raise ExportSourceError("索引に写真がありません")
        source = key.partition(":")[0]
        original = row["path"]
        size = self.request.size
        note = ""
        local = None
        version = None
        estimate = None
        if source == "folder":
            path = Path(original)
            root = next((root for root in roots if path.is_relative_to(root)), None)
            if root is None or ".." in path.parts:
                raise ExportSourceError("設定した写真フォルダの範囲外です")
            location = path.relative_to(root).as_posix()
            filename = path.name
            local = path
        else:
            identity = original.split(":", 1)[1]
            escaped = quote(identity, safe="")
            filename = row.get("filename") or identity
            if source == "drive":
                link = row.get("web_view_link", "")
                location = link if google_url(link, view=True) else f"https://drive.google.com/open?id={escaped}"
                if size == "original":
                    if not self.app.config.drive_enabled:
                        raise ExportSourceError("Google ドライブが設定で無効です")
                    version = row.get("source_version")
                    estimate = estimated_bytes(row.get("source_bytes"))
            else:
                location = f"https://photos.google.com/lr/photo/{escaped}"
                if size == "original":
                    note = "Google フォトは縮小版で書き出しました"
                size = "thumb"

        # The original download already gets the current name with its version check.
        if source == "drive" and size == "thumb" and filename == identity:
            filename = self.drive_name(identity) or identity
        if size == "thumb":
            local = thumbnail_path(self.app.work_dir, row.get("thumbnail"))
            if local is None:
                raise ExportSourceError("保存済みの縮小版がありません")
        if local is not None:
            try:
                with open_photo(local) as stream:
                    estimate = os.fstat(stream.fileno()).st_size
            except (OSError, ValueError):
                raise ExportSourceError("画像が見つからないか、パスにリンクがあります") from None

        context = self.request.context
        per_item = context.get(key, {})
        manifest = dict(id=key, source=source, location=location, taken_at=row.get("taken_at"), size=size, note=note,
                        **{field: per_item.get(field, context.get(field)) for field in CONTEXT_FIELDS})
        return Item(manifest, filename, estimate, local, version)

    def drive(self):
        app = self.app
        _, token = drive_paths(app.config, app.work_dir, app.config_path.parent)
        drive = next((source for source in app.sources if isinstance(source, DriveSource)), None)
        return drive or DriveSource(app.work_dir, app.config.drive_folders, token)

    def drive_name(self, file_id):
        # Rows indexed before filenames were recorded only know the Drive ID.
        if not self.app.config.drive_enabled:
            return None
        drive = self.drive()
        try:
            # Use a separate session, like DriveSource.original, so the background scanner is untouched.
            reader = DriveSource(drive.state_path.parent, (), drive.token, wait=drive.wait)
            reader.session, _ = drive.session_factory(drive.token)
            try:
                name = reader.file(file_id, fields="id,name,mimeType").get("name")
            finally:
                reader.close()
        except Exception:
            return None
        return name if isinstance(name, str) and name else None

    @contextmanager
    def content(self, item):
        if item.local is None:
            iterator = self.drive().original(item.manifest["id"].removeprefix("drive:"), item.version, CHUNK_SIZE)
            try:
                name = next(iterator)
                extension, header = remote_header(iterator)
                # The header was needed before naming the entry. Replay it without a second fetch.
                yield name or item.filename, extension, chain(blocks(BytesIO(header)), iterator)
            finally:
                iterator.close()
            return
        with open_photo(item.local) as stream:
            extension = image_extension(stream)
            stream.seek(0)
            if item.manifest["source"] == "photos":
                with Image.open(stream) as thumbnail:
                    if max(thumbnail.size) > 512:
                        with resized_image(thumbnail, 512) as smaller, BytesIO() as buffer:
                            smaller.save(buffer, format="JPEG", quality=90)
                            buffer.seek(0)
                            yield item.filename, ".jpg", blocks(buffer)
                        return
                stream.seek(0)
            yield item.filename, extension, blocks(stream)

    def filename(self, item, name, extension, sequence):
        if self.request.naming == "date":
            date = str(item.manifest["taken_at"] or "")
            digits = re.sub("[^0-9]", "", date)
            stamp = digits[:8] + ("-" + digits[8:14] if len(digits) >= 14 else "") if len(digits) >= 8 else "undated"
            stem = f"{stamp}-{sequence:04d}"
        else:
            stem = safe_name(Path(name.replace("\\", "/")).stem, "photo")
        number = 1
        while (candidate := numbered(stem, number, extension)).casefold() in self.used_names:
            number += 1
        return candidate

    def copy(self, chunks, destination, *, folder=False):
        count = 0
        for block in chunks:
            count += len(block)
            if self.written + count > self.maximum:
                raise ExportLimit(f"書き出しの容量上限は {self.maximum} バイトです")
            try:
                destination.write(block)
            except OSError as error:
                if folder:
                    raise ExportWriteError from error
                raise
        return count

    def manifests(self, rows):
        if self.request.manifest:
            buffer = StringIO(newline="")
            writer = csv.DictWriter(buffer, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            yield "manifest.csv", buffer.getvalue().encode("utf-8", errors="replace")
            yield "manifest.json", json.dumps(rows, ensure_ascii=True, indent=2).encode("utf-8")

    def folder(self, dest=None):
        target = absolute_path(dest) if dest is not None else absolute_path(self.app.config.export_dir)
        parent_path = target.parent if dest is not None else target
        with open_directory(parent_path, create=dest is None) as parent:
            if dest is not None:
                name = target.name
                parent.mkdir(name)
            else:
                number = 1
                while True:
                    name = numbered(self.request.name, number)
                    try:
                        parent.mkdir(name)
                        break
                    except FileExistsError:
                        require_unlinked(parent.path / name)
                        number += 1
            rows = []
            created = []
            try:
                with parent.child(name) as output:
                    try:
                        for sequence, item in enumerate(self.items, 1):
                            with output.staging() as (stream, staged):
                                try:
                                    with self.content(item) as (original, extension, chunks):
                                        file = self.filename(item, original, extension, sequence)
                                        count = self.copy(chunks, stream, folder=True)
                                except ExportLimit:
                                    raise
                                except ExportWriteError as error:
                                    raise OSError("書き出し先に書き込めません") from error
                                except (PhotoUnavailable, RuntimeError) as error:
                                    reason = str(error)
                                except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
                                    reason = "画像が見つからないか、形式やパスを確認できません"
                                else:
                                    stream.close()
                                    output.publish(staged, file)
                                    created.append(file)
                                    self.used_names.add(file.casefold())
                                    rows.append({**item.manifest, "file": file})
                                    self.written += count
                                    continue
                                self.skipped.append({"id": item.manifest["id"], "reason": reason})
                        for file, contents in self.manifests(rows):
                            with output.staging() as (stream, staged):
                                stream.write(contents)
                                stream.close()
                                output.publish(staged, file)
                                created.append(file)
                    except BaseException:
                        for file in created:
                            output.unlink(file)
                        raise
            except BaseException:
                parent.rmdir(name)
                raise
        return {"folder": str(parent_path / name), "count": len(rows), "skipped": self.skipped}

    def check_zip(self):
        if self.skipped:
            first = self.skipped[0]
            raise ExportSourceError(f'{first["id"]}: {first["reason"]}')

    def zip(self, write):
        self.check_zip()
        sink = ZipOutput(write)
        rows = []
        with ZipFile(sink, "w", compression=ZIP_STORED) as archive:
            try:
                for sequence, item in enumerate(self.items, 1):
                    with self.content(item) as (original, extension, chunks):
                        file = self.filename(item, original, extension, sequence)
                        with archive.open(file, "w", force_zip64=True) as output:
                            self.written += self.copy(chunks, output)
                    self.used_names.add(file.casefold())
                    rows.append({**item.manifest, "file": file})
                for file, contents in self.manifests(rows):
                    archive.writestr(file, contents)
            except BaseException:
                # ZipFile closes its bookkeeping, but no central directory reaches the client.
                sink.failed = True
                raise
        return {"count": len(rows), "skipped": []}


class ZipOutput:
    """A write-only zipfile target, with bounded writes even for manifests."""

    def __init__(self, write):
        self.send = write
        self.failed = False

    def write(self, data):
        if not self.failed:
            view = memoryview(data)
            for start in range(0, len(view), CHUNK_SIZE):
                try:
                    self.send(view[start:start + CHUNK_SIZE])
                except BaseException:
                    self.failed = True
                    raise
        return len(data)

    def flush(self):
        pass


def save_zip(dest, write_zip):
    target = absolute_path(dest)
    with open_directory(target.parent) as parent:
        try:
            os.stat(parent.target(target.name), dir_fd=parent.fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(f"書き出し先が既にあります: {target}")
        with parent.staging() as (stream, staged):
            result = write_zip(stream)
            stream.close()
            parent.publish(staged, target.name)
    return {**result, "zip": str(target)}
