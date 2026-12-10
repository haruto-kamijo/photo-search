from hashlib import md5
from io import BytesIO
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

from PIL import Image
import pytest
from requests import Timeout

from photosearch.sources import drive as photo_drive
from photosearch import cli as photosearch
from eval.measure_resize import measure_resize
from photosearch.config import Config, save_config
from photosearch.sources.drive import API, FOLDER, SCOPE, DriveSource, PhotoUnavailable
from photosearch.index import update_indexes
from photosearch.search import load_index, public_photo
from photosearch.server import PhotoServer, save_labels
from photosearch.sources import FolderSource
from test_app import http
from test_photo_search import FakeEncoder


THUMB = "https://lh3.googleusercontent.com/"
MODEL = "clipstral"
QUERY = "夕方の海"


def jpeg(size, color="blue"):
    stream = BytesIO()
    Image.new("RGB", size, color).save(stream, "JPEG")
    return stream.getvalue()


def folder(file_id, parents=(), **fields):
    return {"id": file_id, "mimeType": FOLDER, "parents": list(parents), **fields}


def photo(file_id, parents=("rootID",), **fields):
    return {
        "id": file_id, "name": f"{file_id}.jpg", "mimeType": "image/jpeg", "parents": list(parents), "version": "1",
        "createdTime": "2026-12-10T10:00:00.000Z",
        "thumbnailLink": f"{THUMB}{file_id}=s220",
        "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
    } | fields


class Reply:
    def __init__(self, body=b"", status=200, headers=None):
        self.content = json.dumps(body).encode() if isinstance(body, dict) else body
        self.status_code = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class FakeDrive:
    def __init__(self, work, scopes=(), **settings):
        self.work = work
        self.files = {"root": folder("rootID")}
        self.children = {}
        self.changes = {}
        self.thumbnails = {}
        self.originals = {}
        self.calls = []
        self.waits = []
        self.start = "start"
        self.seen = []
        self.source = DriveSource(work, scopes, work / "fake-token.json",
                                  session_factory=lambda token: (self, "fake-account"),
                                  wait=self.waits.append, **settings)

    def close(self):
        pass

    def get(self, url, params=None, **kwargs):
        assert kwargs == {"timeout": (5, 30), "allow_redirects": False}
        params = params or {}
        self.calls.append((url, params))
        if url == f"{API}/changes/startPageToken":
            value = {"startPageToken": self.start}
        elif url == f"{API}/changes":
            value = self.changes[params["pageToken"]]
        elif url == f"{API}/files":
            assert "trashed = false" in params["q"] and "mimeType contains 'image/'" in params["q"]
            parent = params["q"].split("'")[1]
            value = self.children[parent, params.get("pageToken")]
        elif url.startswith(f"{API}/files/"):
            file_id = url.rsplit("/", 1)[1]
            if params.get("alt") == "media":
                value = self.originals[file_id]
            else:
                value = self.files[file_id]
        elif url.startswith(THUMB):
            file_id = urlsplit(url).path.split("/")[1].split("=")[0]
            value = self.thumbnails[file_id]
        else:
            pytest.fail(f"unexpected URL {url}")
        if isinstance(value, list):
            value = value.pop(0)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, Reply) else Reply(value)

    def update(self, *others, keys=(MODEL,), **settings):
        return update_indexes([self.source, *others], self.work, keys,
                              encoder_factory=lambda *args, **kwargs: FakeEncoder(self.seen), **settings)

    def state(self):
        return json.loads((self.work / "drive-inventory.json").read_text())


def test_drive_full_and_delta(tmp_path, capsys):
    remote = FakeDrive(tmp_path, ("picked", "other"))
    picked = remote.files["picked"] = folder("picked")
    sub = folder("sub", ("picked",))
    other = remote.files["other"] = folder("other")
    a = remote.files["a"] = photo("a", ("picked",), imageMediaMetadata={"time": "capture date"})
    b = remote.files["b"] = photo("b", ("sub",))
    c = remote.files["c"] = photo("c", ("other",))
    remote.children = {
        (picked["id"], None): {"files": [a, sub], "nextPageToken": "p2"},
        ("picked", "p2"): {"files": [photo("trash", ("picked",), trashed=True)]},
        ("sub", None): {"files": [b]},
        (other["id"], None): {"files": [c]},
    }
    remote.thumbnails = {name: jpeg((1024, 640)) for name in ("a", "b", "c")}
    assert remote.update() == {}
    assert remote.calls[0][0].endswith("/startPageToken")
    index = load_index(tmp_path, MODEL)
    assert [row["path"] for row in index.rows] == ["drive:a", "drive:b", "drive:c"]
    assert index.rows[0]["taken_at"] == "capture date"
    assert index.rows[1]["taken_at"] == b["createdTime"]
    assert index.rows[0]["web_view_link"] == a["webViewLink"]
    assert index.meta["drive_image_sources"] == {"thumbnail": 3, "original": 0}
    assert remote.seen == [(1024, 640)] * 3
    for row in index.rows:
        with Image.open(tmp_path / row["thumbnail"]) as display:
            assert display.size == (512, 320)
    assert remote.state()["cursor"] == "start"
    assert "縮小版 3枚、元の写真 0枚" in capsys.readouterr().err

    changed = remote.files["a"] = a | {"version": "2", "modifiedTime": "now"}
    added = remote.files["d"] = photo("d", ("sub",))
    remote.thumbnails.update(a=jpeg((640, 1024)), d=jpeg((700, 600)))
    remote.changes = {
        "start": {"changes": [
            {"fileId": "a", "file": changed}, {"fileId": "b", "removed": True},
        ], "nextPageToken": "change-page-2"},
        "change-page-2": {"changes": [
            {"fileId": "c", "file": c | {"trashed": True}}, {"fileId": "d", "file": added},
            {"fileId": "outside", "file": photo("outside", ("unselected",))},
        ], "newStartPageToken": "cursor2"},
    }
    remote.calls.clear()
    remote.seen.clear()
    assert remote.update() == {}
    assert [row["path"] for row in load_index(tmp_path, MODEL).rows] == ["drive:a", "drive:d"]
    assert remote.seen == [(640, 1024), (700, 600)]
    assert remote.state()["cursor"] == "cursor2"
    assert not any(url in {f"{API}/files", f"{API}/changes/startPageToken"} for url, _ in remote.calls)
    assert sum(url == f"{API}/changes" for url, _ in remote.calls) == 2

    # Moving an existing subtree out removes its rows. Moving it back discovers
    # unchanged descendants by listing only the newly reachable subtree.
    remote.changes["cursor2"] = {
        "changes": [{"fileId": "sub", "file": folder("sub", ("unselected",))}], "newStartPageToken": "cursor3",
    }
    assert remote.update() == {}
    assert [row["path"] for row in load_index(tmp_path, MODEL).rows] == ["drive:a"]
    remote.changes["cursor3"] = {
        "changes": [{"fileId": "sub", "file": sub}], "newStartPageToken": "cursor4",
    }
    remote.children["sub", None] = {"files": [added]}
    remote.calls.clear()
    assert remote.update() == {}
    assert [row["path"] for row in load_index(tmp_path, MODEL).rows] == ["drive:a", "drive:d"]
    listings = [params["q"] for url, params in remote.calls if url == f"{API}/files"]
    assert len(listings) == 1 and listings[0].startswith("'sub' in parents")

    remote.changes["cursor4"] = Reply(status=410)
    remote.start = "fresh"
    remote.children["picked", None] = {"files": [changed, sub]}
    remote.children["other", None] = {"files": []}
    remote.calls.clear()
    assert remote.update() == {}
    assert remote.calls[0][0] == f"{API}/changes"
    assert remote.calls[1][0] == f"{API}/changes/startPageToken"
    assert remote.state()["cursor"] == "fresh"


@pytest.mark.parametrize("legacy_inventory", [False, True])
def test_drive_backfills_filename_without_reencoding(tmp_path, legacy_inventory):
    remote = FakeDrive(tmp_path)
    item = remote.files["p"] = photo("p", name="夕方の海.jpg")
    remote.children["rootID", None] = {"files": [item]}
    remote.thumbnails["p"] = jpeg((1024, 640))
    remote.update()

    row = load_index(tmp_path, MODEL).rows[0]
    index_path = tmp_path / MODEL / "index.jsonl"
    legacy_row = dict(row)
    del legacy_row["filename"]
    index_path.write_text(json.dumps(legacy_row) + "\n")
    assert public_photo(legacy_row | {"rank": 1, "score": 1.0}, [])["location"] == "drive:p"
    if legacy_inventory:
        state = remote.state()
        del state["files"]["p"]["name"]
        (tmp_path / "drive-inventory.json").write_text(json.dumps(state))
        meta_path = tmp_path / MODEL / "meta.json"
        meta = json.loads(meta_path.read_text())
        del meta["generation"], meta["generation_settings"]
        meta_path.write_text(json.dumps(meta))
    files = [tmp_path / MODEL / "embeddings.npy", tmp_path / row["thumbnail"]]
    before = [(path.stat().st_ino, path.read_bytes()) for path in files]
    remote.calls.clear()
    remote.thumbnails.clear()
    remote.changes["start"] = {"changes": [], "newStartPageToken": "next"}

    assert remote.update() == {}
    assert remote.seen == [(1024, 640)]
    assert [(path.stat().st_ino, path.read_bytes()) for path in files] == before
    updated, = load_index(tmp_path, MODEL).rows
    assert updated == row
    assert public_photo(updated | {"rank": 1, "score": 1.0}, [])["location"] == "夕方の海.jpg"
    endpoint = f"{API}/files" if legacy_inventory else f"{API}/changes"
    assert any(url == endpoint and "name," in params["fields"] for url, params in remote.calls)
    assert remote.state()["files"]["p"]["name"] == "夕方の海.jpg"


def test_drive_rename_only_publishes_after_complete_delta(tmp_path):
    remote = FakeDrive(tmp_path)
    item = remote.files["p"] = photo("p", md5Checksum="0" * 32)
    remote.children["rootID", None] = {"files": [item]}
    remote.thumbnails["p"] = jpeg((1024, 640))
    remote.update()
    row = load_index(tmp_path, MODEL).rows[0]
    remote.thumbnails.clear()
    paths = [tmp_path / "drive-inventory.json", tmp_path / row["thumbnail"],
             *(tmp_path / MODEL / name for name in ("index.jsonl", "embeddings.npy", "meta.json"))]
    before = [path.read_bytes() for path in paths]
    renamed = item | {"name": "new.jpg", "version": "2"}
    remote.changes["start"] = {"changes": [{"fileId": "p", "file": renamed}], "nextPageToken": "later"}
    remote.changes["later"] = Timeout()
    with pytest.raises(RuntimeError, match="一覧を取得"):
        remote.update()
    assert [path.read_bytes() for path in paths] == before
    assert remote.seen == [(1024, 640)]

    remote.changes["later"] = {"changes": [], "newStartPageToken": "next"}
    assert remote.update() == {}
    assert load_index(tmp_path, MODEL).rows == [row | {"filename": "new.jpg"}]
    assert remote.state()["cursor"] == "next"
    assert remote.seen == [(1024, 640)]


@pytest.mark.parametrize("kind", ["thumbnail", "small", "unavailable", "corrupt", "redirect"])
def test_drive_image_memory_routes(tmp_path, monkeypatch, kind):
    remote = FakeDrive(tmp_path)
    raw = jpeg((1600, 800))
    item = remote.files["p"] = photo("p", md5Checksum=md5(raw, usedforsecurity=False).hexdigest())
    remote.originals["p"] = raw
    remote.thumbnails["p"] = {
        "thumbnail": jpeg((512, 384)), "small": jpeg((511, 384)),
        "unavailable": Reply(status=404), "corrupt": b"unreadable",
        "redirect": Reply(status=302, headers={"Location": "https://example.invalid/no"}),
    }[kind]
    remote.source.session = remote
    selected = photo_drive.Photo("drive:p", photo_drive.version(item), item)
    (tmp_path / "temp").mkdir()
    before = sorted(tmp_path.rglob("*"))

    def no_temp(*args, **kwargs):
        pytest.fail("opening a Drive photo created a temporary file or directory")

    monkeypatch.setattr(tempfile, "_mkstemp_inner", no_temp)
    monkeypatch.setattr(tempfile, "mkdtemp", no_temp)
    result = remote.source.embedding_image(selected, 1024)
    with result.image:
        assert result.route == ("thumbnail" if kind == "thumbnail" else "original")
        assert result.image.size == ((512, 384) if kind == "thumbnail" else (1024, 512))
    assert sorted(tmp_path.rglob("*")) == before
    assert remote.calls[0][0] == f"{THUMB}p=s1024"
    assert (any(params.get("alt") == "media" for _, params in remote.calls)) == (kind != "thumbnail")


def test_drive_update_retains_rows_and_retries(tmp_path):
    work = tmp_path / "work"
    remote = FakeDrive(work)
    folder_path = tmp_path / "local"
    folder_path.mkdir()
    local = folder_path / "local.jpg"
    local.write_bytes(jpeg((32, 16)))
    p = remote.files["p"] = photo("p")
    q = remote.files["q"] = photo("q")
    remote.children["rootID", None] = {"files": [p, q]}
    remote.thumbnails["p"] = [Reply(status=429, headers={"Retry-After": "500"}), Reply(status=503), b"bad"]
    remote.thumbnails["q"] = jpeg((960, 640))
    remote.originals["p"] = jpeg((1600, 800))
    assert remote.update(FolderSource(folder_path)) == {}
    assert remote.waits == [8, 2]
    old = load_index(work, MODEL)
    assert old.meta["drive_image_sources"] == {"thumbnail": 1, "original": 1}
    local.unlink()

    changed = remote.files["p"] = p | {"version": "2"}
    remote.files["q"] = q | {"version": "2"}
    remote.changes["start"] = {"changes": [
        {"fileId": "p", "file": changed}, {"fileId": "q", "file": remote.files["q"]},
    ], "newStartPageToken": "next"}
    remote.thumbnails.update(p=Timeout(), q=Reply(status=404))
    remote.originals.update(p=Reply(status=503), q=Reply(status=404))
    assert list(remote.update(FolderSource(folder_path))) == ["drive:p"]
    partial = load_index(work, MODEL)
    assert partial.rows == [next(row for row in old.rows if row["path"] == "drive:p")]
    assert remote.waits[-3:] == [1, 2, 4]

    remote.changes["next"] = {"changes": [], "newStartPageToken": "next2"}
    remote.originals["p"] = jpeg((800, 520))
    assert remote.update(FolderSource(folder_path)) == {}
    assert load_index(work, MODEL).rows[0]["source_version"]["version"] == "2"

    remote.changes["next2"] = Reply(status=503)
    with pytest.raises(RuntimeError, match="一覧を取得"):
        remote.update(FolderSource(folder_path))
    assert remote.state()["cursor"] == "next2"
    assert [r["path"] for r in load_index(work, MODEL).rows] == ["drive:p"]


def test_incomplete_folder_inventory_keeps_only_failed_scope(tmp_path):
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
        (root / "photo.jpg").write_bytes(jpeg((32, 16)))
    work = tmp_path / "work"
    factory = lambda *args, **kwargs: FakeEncoder([])
    sources = [FolderSource(root) for root in roots]
    update_indexes(sources, work, [MODEL], encoder_factory=factory)
    for root in roots:
        (root / "photo.jpg").unlink()
    roots[0].rmdir()
    with pytest.raises(RuntimeError, match="一覧を取得"):
        update_indexes(sources, work, [MODEL], encoder_factory=factory)
    assert [r["path"] for r in load_index(work, MODEL).rows] == [str(roots[0] / "photo.jpg")]


def test_drive_rejects_changed_original(tmp_path):
    remote = FakeDrive(tmp_path)
    item = remote.files["p"] = photo("p", md5Checksum="0" * 32)
    remote.originals["p"] = jpeg((1600, 800))
    remote.thumbnails["p"] = Reply(status=404)
    remote.source.session = remote
    with pytest.raises(PhotoUnavailable, match="チェックサム"):
        remote.source.embedding_image(photo_drive.Photo("drive:p", photo_drive.version(item), item), 1024)


def test_drive_login_and_logout(tmp_path, monkeypatch):
    work = tmp_path / "work"
    config_file = tmp_path / "config.toml"
    config = Config(str(work), drive_token="auth/token.json", drive_enabled=True)
    save_config(config_file, config, create=True)
    flow = SimpleNamespace(credentials=SimpleNamespace(to_json=lambda: '{"token":"fake"}'))
    calls = []

    def make_flow(filename, *, scopes):
        calls.append((Path(filename), scopes))
        return flow

    flow.run_local_server = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setattr(photo_drive.InstalledAppFlow, "from_client_secrets_file", make_flow)
    photosearch.main(["drive", "login", "--config", str(config_file)])
    token = work / "auth" / "token.json"
    assert calls[0] == (tmp_path / "client_secret.json", [SCOPE])
    assert calls[1]["host"] == "127.0.0.1" and calls[1]["port"] == 0 and calls[1]["open_browser"]
    assert json.loads(token.read_text()) == {"token": "fake"}
    if os.name != "nt":
        assert stat.S_IMODE(token.stat().st_mode) == 0o600
    photosearch.main(["drive", "--config", str(config_file), "logout"])
    assert not token.exists()
    with pytest.raises(ValueError, match="PoC の外"):
        photo_drive.credential_path(photo_drive.POC / "client_secret.json")
    with pytest.raises(ValueError, match="作業フォルダ内"):
        photo_drive.drive_paths(Config(str(work), drive_token="../outside.json"), work, tmp_path)


def test_app_drive_entry_and_top_limit(tmp_path, monkeypatch):
    work = tmp_path / "work"
    remote = FakeDrive(work, thumb_edge=96)
    photos = {name: photo(name) for name in ("a", "b", "c")}
    remote.files.update(photos)
    remote.children["rootID", None] = {"files": list(photos.values())}
    remote.thumbnails = dict.fromkeys(photos, jpeg((320, 240)))
    monkeypatch.setattr(photosearch, "DriveSource", lambda *args, **kwargs: remote.source)
    config = Config(str(work), drive_enabled=True, embed_edge=256, search_max_top=2)
    app = photosearch.PhotoApp(config, work, lambda *args, **kwargs: FakeEncoder(remote.seen))
    assert app.update() == {}
    assert remote.seen == [(256, 192)] * 3
    with Image.open(work / app.engines[MODEL].index.rows[0]["thumbnail"]) as image:
        assert image.size == (96, 72)

    monkeypatch.setattr("photosearch.server.ThreadingHTTPServer.__init__", lambda *args: None)
    server = PhotoServer(work, app.engines, app=app)
    server.server_port = 8240
    base = "/api/search?q=" + quote(QUERY)
    for suffix, count in [("", 2), ("&top=1", 1), ("&top=2", 2), ("&top=100", 2)]:
        status, _, value = http(server, base + suffix)
        assert status == 200 and len(json.loads(value)["results"][MODEL]) == count
    for value in ("", "0", "-1", "abc"):
        assert http(server, base + "&top=" + value)[0] == 400
    assert "ドライブで開く" in http(server, "/")[2].decode()


def test_measure_resize_uses_existing_thumbnails_and_preserves_input(tmp_path):
    source = tmp_path / "photos"
    source.mkdir()
    (source / "a.jpg").write_bytes(jpeg((1440, 720), "red"))
    (source / "b.jpg").write_bytes(jpeg((800, 1600)))
    work = tmp_path / "work"
    target = tmp_path / "measure"
    seen = []
    factory = lambda *args, **kwargs: FakeEncoder(seen)
    update_indexes([FolderSource(source)], work, [MODEL], encoder_factory=factory)
    save_labels(work, {QUERY: {str(source / "b.jpg")}})
    before = {path.relative_to(work): path.read_bytes() for path in work.rglob("*") if path.is_file()}
    seen.clear()
    result = measure_resize(work, target, MODEL, [512, 256], encoder_factory=factory, batch_size=1)
    assert seen == [(1024, 512), (512, 1024), (512, 256), (256, 512), (256, 128), (128, 256)]
    assert list(result["sizes"]) == ["1024", "512", "256"]
    for edge, metrics in result["sizes"].items():
        assert [metrics[name] for name in ("top1", "top5", "mrr", "p10", "p20")] == [1, 1, 1, 0.1, 0.05]
        assert load_index(target / edge, MODEL).meta["embed_edge"] == int(edge)
    assert str(source) not in json.dumps(result)
    assert {path.relative_to(work): path.read_bytes() for path in work.rglob("*") if path.is_file()} == before
    with pytest.raises(ValueError, match="別の作業フォルダ"):
        measure_resize(work, work / "inside", MODEL, [256], encoder_factory=factory)


def test_drive_partial_changes_do_not_prune(tmp_path):
    remote = FakeDrive(tmp_path / "work")
    p = remote.files["p"] = photo("p")
    remote.children["rootID", None] = {"files": [p]}
    remote.thumbnails["p"] = jpeg((1024, 640))
    remote.update()
    remote.changes = {
        "start": {"changes": [{"fileId": "p", "removed": True}], "nextPageToken": "later"},
        "later": Timeout(),
    }
    with pytest.raises(RuntimeError, match="一覧を取得"):
        remote.update()
    assert [row["path"] for row in load_index(remote.work, MODEL).rows] == ["drive:p"]
    assert remote.state()["cursor"] == "start"
