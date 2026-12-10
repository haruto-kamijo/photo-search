"""Exercise export without sockets, Google credentials, or real models."""

import csv
from dataclasses import replace
import errno
from hashlib import md5
from http.client import HTTPResponse, IncompleteRead
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

from PIL import Image
import pytest
from requests import ConnectionError

from photosearch import query
from photosearch.cli import PhotoApp, main
from photosearch.config import save_config
from photosearch.export import CHUNK_SIZE, Export, ExportLimit, ExportRequest, export_lock
from photosearch.search import photo_id
from photosearch.sources.drive import API, DriveSource
from test_drive import Reply, jpeg, photo
# Register the shared fixture in this module.
from test_package_models import call, collection


def engines(rows):
    return {"local": SimpleNamespace(index=SimpleNamespace(rows=rows))}


def public_id(path):
    return photo_id(str(path))


def plan(app, rows, **data):
    return Export(app, engines(rows), ExportRequest.parse(data, app.config.export_max_items))


@pytest.fixture
def setup(collection, tmp_path):
    work, red, blue, config = collection
    config = replace(config, export_dir=str(tmp_path / "output"))
    path = tmp_path / "config.toml"
    save_config(path, config)
    app = PhotoApp(config, work, config_path=path)
    app.update()
    return app, red, blue


def test_folder_original_naming_manifest_and_no_overwrite(setup):
    app, red, blue = setup
    conflicting = blue.with_name("red.jpg")
    # A non-JPEG payload tests extension detection regardless of the indexed suffix.
    Image.new("RGB", (16, 12), "green").save(conflicting, format="PNG")
    red_again = red.with_name("nested") / "red.jpg"
    red_again.parent.mkdir()
    red_again.write_bytes(red.read_bytes())
    funny = red.with_name("bad..name\t.jpg")
    funny.write_bytes(red.read_bytes())
    ids = [public_id(path) for path in (red, red_again, conflicting, funny)] + ["folder:missing"]
    rows = [{"path": str(path), "taken_at": "2026:12:11 05:06:07"}
            for path in (red, red_again, conflicting, funny)]
    context = {"query": "朝", "model": "local", ids[1]: {"score": 0.5}}
    settings = dict(ids=ids, context=context, name="旅/行\t")
    result = plan(app, rows, **settings).folder()
    folder = Path(result["folder"])
    assert folder.name == "旅_行_"
    repeated = plan(app, rows, **settings).folder()
    assert Path(repeated["folder"]).name == "旅_行_-2"
    assert result["count"] == 4
    assert result["skipped"] == [{"id": "folder:missing", "reason": "索引に写真がありません"}]
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert [row["file"] for row in manifest] == ["red.jpg", "red-2.jpg", "red.png", "bad_name_.jpg"]
    assert (folder / "red.jpg").read_bytes() == red.read_bytes()
    assert (folder / "red.png").read_bytes() == conflicting.read_bytes()
    assert manifest[1]["location"] == "nested/red.jpg"
    assert manifest[1]["score"] == 0.5 and manifest[1]["query"] == "朝" and manifest[1]["model"] == "local"
    manifest_csv = list(csv.DictReader(StringIO((folder / "manifest.csv").read_text())))
    assert manifest_csv[1]["score"] == "0.5"
    for filename in ("manifest.json", "manifest.csv"):
        assert str(red.parent) not in (folder / filename).read_text()
    date = plan(app, rows, ids=ids[:2], naming="date").folder()
    assert (Path(date["folder"]) / "20261211-050607-0002.jpg").exists()


def test_rejects_traversal_and_links(setup, tmp_path):
    app, red, _ = setup
    outside = tmp_path / "outside"
    outside.mkdir()
    image = outside / "image.jpg"
    image.write_bytes(red.read_bytes())
    symlink = red.parent / "linked"
    symlink.symlink_to(outside, target_is_directory=True)
    linked_file = red.parent / "linked.jpg"
    linked_file.symlink_to(image)
    originals = [image, symlink / image.name, linked_file]
    result = plan(app, [{"path": str(path)} for path in originals],
                  ids=[public_id(path) for path in originals]).folder()
    assert result["count"] == 0 and len(result["skipped"]) == 3
    with pytest.raises(ValueError):
        plan(app, [], ids=["folder:missing"], name="../outside")
    with pytest.raises(ValueError):
        plan(app, [], ids=["folder:missing"], name="C:\\outside")
    with pytest.raises(ValueError):
        plan(app, [], ids=["folder:missing"]).folder(outside / ".." / "escaped")
    candidate = Path(app.config.export_dir) / "link"
    candidate.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        plan(app, [], ids=["folder:missing"], name="link").folder()
    with pytest.raises(OSError):
        plan(app, [], ids=["folder:missing"]).folder(candidate / "escaped")
    assert list(outside.iterdir()) == [image]


def test_picker_fallback_and_folder_thumbnail(setup):
    app, red, _ = setup
    thumbs = app.work_dir / "thumbs"
    picker_thumb = thumbs / ("a" * 64 + ".jpg")
    picker_thumb.write_bytes(jpeg((900, 600)))
    picker = {"path": "photos:abc-123", "filename": "selection.HEIC",
              "thumbnail": f"thumbs/{picker_thumb.name}"}
    with app.search_snapshot() as snapshot:
        row = next(row for row in snapshot["local"].index.rows if row["path"] == str(red))
    result = plan(app, [picker], ids=[picker["path"]]).folder()
    folder = Path(result["folder"])
    with Image.open(folder / "selection.jpg") as exported:
        assert exported.size == (512, 341)
    manifest, = json.loads((folder / "manifest.json").read_text())
    assert manifest["location"] == "https://photos.google.com/lr/photo/abc-123"
    assert manifest["size"] == "thumb" and "縮小版" in manifest["note"]
    result = plan(app, [picker, row], ids=[picker["path"], public_id(red)], size="thumb", manifest=False).folder()
    folder = Path(result["folder"])
    assert (folder / "red.jpg").read_bytes() == (app.work_dir / row["thumbnail"]).read_bytes()
    assert {file.name for file in folder.iterdir()} == {"selection.jpg", "red.jpg"}


class StreamReply(Reply):
    def __init__(self, content, failure=False):
        super().__init__()
        self.payload = content
        self.failure = failure
        self.closed = False

    def iter_content(self, chunk_size):
        assert chunk_size == CHUNK_SIZE
        yield self.payload[:4096]
        if self.failure:
            raise ConnectionError("interrupted")
        for offset in range(4096, len(self.payload), chunk_size):
            yield self.payload[offset:offset + chunk_size]

    def __exit__(self, *exc):
        self.closed = True


class ExportDrive:
    def __init__(self, payload):
        digest = md5(payload, usedforsecurity=False).hexdigest()
        self.metadata = photo("sample", md5Checksum=digest, name="cloud.JPG", size=str(len(payload)))
        self.payload = payload
        self.failure = False
        self.reads = []
        self.reply = None
        self.closed = False

    def get(self, url, params, **options):
        assert url == f"{API}/files/sample"
        assert options["allow_redirects"] is False
        self.reads.append(params)
        if params.get("alt") == "media":
            assert options["stream"] is True
            self.reply = StreamReply(self.payload, self.failure)
            return self.reply
        return Reply(self.metadata)

    def close(self):
        self.closed = True


@pytest.fixture
def drive(setup):
    original, _, _ = setup
    app = PhotoApp(replace(original.config, drive_enabled=True), original.work_dir, config_path=original.config_path)
    # APP marker inflates the valid JPEG beyond two I/O chunks, without allocating a large image.
    small = jpeg((64, 64))
    marker = b"\xff\xef" + struct.pack(">H", 60002) + b"x" * 60000
    payload = small[:2] + marker * 3 + small[2:]
    fake = ExportDrive(payload)
    app.sources.insert(0, DriveSource(app.work_dir, (), None, session_factory=lambda _: (fake, "fake")))
    row = {"path": "drive:sample", "source_version": {"md5Checksum": fake.metadata["md5Checksum"]},
           "source_bytes": str(len(payload))}
    return app, row, fake, payload


def test_drive_original_checks_version_before_publishing(drive):
    app, row, fake, payload = drive
    result = plan(app, [row], ids=[row["path"]]).folder()
    folder = Path(result["folder"])
    assert (folder / "cloud.jpg").read_bytes() == payload
    assert not list(folder.glob(".export-*"))
    manifest, = json.loads((folder / "manifest.json").read_text())
    assert manifest["location"] == "https://drive.google.com/open?id=sample"
    assert [request.get("alt") for request in fake.reads] == [None, "media", None]
    assert fake.closed and fake.reply.closed
    fake.reads.clear()
    fake.metadata["md5Checksum"] = "changed"
    result = plan(app, [row], ids=[row["path"]]).folder()
    assert result["count"] == 0 and "変更" in result["skipped"][0]["reason"]
    assert [request.get("alt") for request in fake.reads] == [None]
    fake.metadata["md5Checksum"] = row["source_version"]["md5Checksum"]
    fake.payload = payload[:-1] + b"?"
    result = plan(app, [row], ids=[row["path"]]).folder()
    assert "チェックサム" in result["skipped"][0]["reason"]
    assert {file.name for file in Path(result["folder"]).iterdir()} == {"manifest.csv", "manifest.json"}


def test_drive_midstream_failure_cleans_folder_and_zip(drive, setup):
    app, row, fake, _ = drive
    fake.failure = True
    result = plan(app, [row], ids=[row["path"]]).folder()
    assert result["count"] == 0 and "取得" in result["skipped"][0]["reason"]
    assert {file.name for file in Path(result["folder"]).iterdir()} == {"manifest.csv", "manifest.json"}
    assert fake.reply.closed
    _, red, _ = setup
    # A completed first entry makes the next photo's source failure a mid-response failure.
    app.engines = engines([{"path": str(red)}, row])
    status, headers, data = call(server(app), "/api/export.zip", {"ids": [public_id(red), row["path"]]},
                                 Authorization="Bearer test-key")
    assert status == 200 and headers["Transfer-Encoding"] == "chunked"
    body, done = unchunk(data)
    assert not done and body.startswith(b"PK")
    with pytest.raises(BadZipFile):
        ZipFile(BytesIO(body))
    wire = BytesIO(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + data)
    response = HTTPResponse(SimpleNamespace(makefile=lambda _: wire))
    response.begin()
    with pytest.raises(IncompleteRead):
        response.read()
    assert fake.reply.closed


def test_limits_before_writing_and_when_size_is_unknown(drive):
    app, row, fake, _ = drive
    app.config = replace(app.config, export_max_items=1, export_max_bytes=1024)
    with pytest.raises(ExportLimit, match="枚数"):
        plan(app, [row], ids=[row["path"], "drive:other"])
    with pytest.raises(ExportLimit, match="見積もり"):
        plan(app, [row], ids=[row["path"]]).folder()
    assert fake.reads == [] and not Path(app.config.export_dir).exists()
    old_row = {key: value for key, value in row.items() if key != "source_bytes"}
    with pytest.raises(ExportLimit):
        plan(app, [old_row], ids=[row["path"]]).folder()
    assert not list(Path(app.config.export_dir).iterdir())
    assert fake.reply.closed


def test_drive_rechecks_version_without_checksum(drive, monkeypatch):
    app, row, fake, _ = drive
    fake.metadata.pop("md5Checksum")
    row["source_version"] = {"version": fake.metadata["version"], "modifiedTime": None}
    get = fake.get

    def edit_during_download(url, params, **options):
        response = get(url, params, **options)
        if params.get("alt") == "media":
            fake.metadata["version"] = "2"
        return response

    monkeypatch.setattr(fake, "get", edit_during_download)
    result = plan(app, [row], ids=[row["path"]]).folder()
    assert result["count"] == 0 and "変更" in result["skipped"][0]["reason"]
    assert not list(Path(result["folder"]).glob("*.jpg"))


def test_publishes_on_volume_without_hard_links(setup, monkeypatch):
    app, red, _ = setup

    def no_links(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "hard links unavailable")

    monkeypatch.setattr(os, "link", no_links)
    result = plan(app, [{"path": str(red)}], ids=[public_id(red)]).folder()
    output = Path(result["folder"])
    assert (output / "red.jpg").read_bytes() == red.read_bytes()
    assert {file.name for file in output.iterdir()} == {"red.jpg", "manifest.csv", "manifest.json"}


def unchunk(wire):
    chunks = []
    while wire:
        length, _, wire = wire.partition(b"\r\n")
        size = int(length, 16)
        assert size <= CHUNK_SIZE and wire[size:size + 2] == b"\r\n"
        if not size:
            assert wire == b"\r\n"
            return b"".join(chunks), True
        chunks.append(wire[:size])
        wire = wire[size + 2:]
    return b"".join(chunks), False


def server(app):
    return SimpleNamespace(app=app, work_dir=app.work_dir, server_port=8240, top=20, api_token="test-key")


def test_api_zip_guards_and_busy(setup, tmp_path):
    app, red, _ = setup
    web = server(app)
    data = {"ids": [public_id(red)], "name": "朝の写真"}
    route = "/api/export.zip"
    assert call(web, route, data)[0] == 403
    assert call(web, route, data, Origin="http://other")[0] == 403
    assert call(web, route, data, Authorization="Bearer wrong")[0] == 401
    assert call(web, route, data, host="forbidden", Authorization="Bearer test-key")[0] == 403
    assert call(web, "/api/export", {**data, "dest": str(tmp_path / "bad")},
                Origin="http://127.0.0.1:8240")[0] == 400
    assert call(web, "/api/export/cli-folder", {**data, "dest": str(tmp_path / "bad")},
                Origin="http://127.0.0.1:8240")[0] == 403
    with export_lock(app.work_dir):
        status, _, busy = call(web, route, data, Origin="http://127.0.0.1:8240")
        assert status == 409 and "書き出し中" in json.loads(busy)["error"]
    status, headers, wire = call(web, route, data, Origin="http://127.0.0.1:8240")
    assert status == 200 and headers["Content-Disposition"].startswith("attachment;")
    assert "filename*=UTF-8''%E6%9C%9D" in headers["Content-Disposition"]
    archive, done = unchunk(wire)
    assert done
    with ZipFile(BytesIO(archive)) as zipped:
        assert zipped.testzip() is None
        assert zipped.read("red.jpg") == red.read_bytes()
        assert set(zipped.namelist()) == {"red.jpg", "manifest.csv", "manifest.json"}
    status, _, _ = call(web, route, {"ids": ["folder:missing"]}, Authorization="Bearer test-key")
    assert status == 400


def test_zip_stops_reading_on_disconnect(drive):
    app, row, fake, _ = drive
    writes = []

    def broken_pipe(chunk):
        writes.append(len(chunk))
        if len(writes) == 3:
            raise BrokenPipeError

    with pytest.raises(BrokenPipeError):
        plan(app, [row], ids=[row["path"]]).zip(broken_pipe)
    assert len(writes) == 3 and max(writes) <= CHUNK_SIZE
    assert fake.reply.closed and fake.closed
    assert len(fake.reads) == 2


def test_offline_cli_destinations_and_query(setup, tmp_path, monkeypatch, capsys):
    app, red, blue = setup
    ids = tmp_path / "ids.txt"
    ids.write_text(public_id(red) + "\n")
    config = ["--config", str(app.config_path)]
    main(["export", *config, "--ids", str(ids), "--to", "album", "--json"])
    assert Path(json.loads(capsys.readouterr().out)["folder"]).name == "album"
    monkeypatch.setattr("sys.stdin", StringIO(public_id(red) + "\n"))
    dest = tmp_path / "new-folder"
    main(["export", *config, "--ids", "-", "--dest", str(dest), "--no-manifest"])
    assert [file.name for file in dest.iterdir()] == ["red.jpg"]
    with pytest.raises(SystemExit) as existing:
        main(["export", *config, "--ids", str(ids), "--dest", str(dest)])
    assert existing.value.code == 1 and (dest / "red.jpg").read_bytes() == red.read_bytes()
    output = tmp_path / "new.zip"
    capsys.readouterr()
    main(["export", *config, "--query", "海", "--model", "local", "--top", "1", "--zip", str(output), "--json"])
    assert json.loads(capsys.readouterr().out)["count"] == 1
    with ZipFile(output) as archive:
        row, = json.loads(archive.read("manifest.json"))
        assert row["id"] == public_id(blue) and row["query"] == "海" and row["model"] == "local"
        assert row["score"] is not None
    with pytest.raises(SystemExit):
        main(["export", *config, "--ids", str(ids), "--zip", str(output)])


def test_cli_delegates_and_does_not_retry_interrupted_post(setup, tmp_path, monkeypatch, capsys):
    app, red, _ = setup
    ids = tmp_path / "ids.txt"
    ids.write_text(public_id(red) + "\n")
    (app.work_dir / "serve.json").write_text(json.dumps({"port": 8240, "pid": os.getpid()}))
    (app.work_dir / "api-token").write_text("test-key")
    paths = []
    web = server(app)
    fail = False

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8240)

        def request(self, method, path, headers, body=None):
            paths.append(path)
            self.reply = call(web, path, json.loads(body) if body else None, **headers)

        def getresponse(self):
            status, fields, body = self.reply
            if fields.get("Transfer-Encoding") == "chunked":
                body, done = unchunk(body)
                assert done
            stream = BytesIO(body)

            def read(size=-1):
                if fail and self.reply[1].get("Transfer-Encoding") == "chunked":
                    raise IncompleteRead(b"partial")
                return stream.read(size)
            return SimpleNamespace(status=status, getheader=fields.get, read=read)

        def close(self):
            pass

    monkeypatch.setattr(query, "HTTPConnection", Connection)

    def no_restore(*args, **kwargs):
        pytest.fail("CLI must not fall back after a POST")

    monkeypatch.setattr(PhotoApp, "restore", no_restore)
    args = ["export", "--config", str(app.config_path), "--ids", str(ids), "--json"]
    main([*args, "--to", "online"])
    assert json.loads(capsys.readouterr().out)["count"] == 1
    dest = tmp_path / "delegated"
    main([*args, "--dest", str(dest)])
    assert (dest / "red.jpg").is_file()
    output = tmp_path / "delegated.zip"
    main([*args, "--zip", str(output)])
    with ZipFile(output) as archive:
        assert archive.read("red.jpg") == red.read_bytes()
    assert paths[1::2] == ["/api/export", "/api/export/cli-folder", "/api/export.zip"]
    fail = True
    interrupted = tmp_path / "interrupted.zip"
    with pytest.raises(SystemExit) as exit_code:
        main([*args, "--zip", str(interrupted)])
    assert exit_code.value.code == 1 and not interrupted.exists()
    assert not list(tmp_path.glob(".export-*"))
