from photosearch.search import photo_id
from dataclasses import replace
from datetime import date
from io import BytesIO
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.parse import urlencode

from PIL import Image
from pillow_heif import from_pillow
import pytest

from photosearch import server as photo_server
from photosearch.config import Config, default_paths, load_config, save_config
from photosearch.index import build_indexes, update_indexes
from photosearch.lock import file_lock
from photosearch.server import PhotoHandler, PhotoServer, load_labels, save_labels
from photosearch.sources import FolderSource, open_image
from photosearch.cli import PhotoApp, main
from test_photo_search import FakeEncoder, MemoryRequest

QUERY = "夕方の海"
SEARCH = "/api/search?" + urlencode({"q": QUERY})
LOCAL = "127.0.0.1:8240"
LAN = "192.168.0.30:8240"
KEY = "photo-test-phrase"


def http(server, path, body=None, *, host=LOCAL, origin=None, cookie=None, length=None):
    method = "GET" if body is None and length is None else "POST"
    headers = [f"{method} {path} HTTP/1.1", f"Host: {host}"]
    if origin:
        headers.append(f"Origin: {origin}")
    if cookie:
        headers.append(f"Cookie: {cookie}")
    if isinstance(body, dict):
        headers.append("Content-Type: application/json")
        body = json.dumps(body).encode()
    if method == "POST":
        headers.append(f"Content-Length: {length if length is not None else len(body)}")
    request = MemoryRequest(("\r\n".join(headers) + "\r\n\r\n").encode() + (body or b""))
    peer = "192.168.0.31" if host == LAN else "127.0.0.1"
    PhotoHandler(request, (peer, 9999), server)
    head, payload = request.output.getvalue().split(b"\r\n\r\n", 1)
    response = {}
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b": ")
        response[name.decode()] = value.decode()
    return int(head.split()[1]), response, payload


def image_bytes(size=(12, 16)):
    image = BytesIO()
    Image.new("RGB", size, "blue").save(image, format="PNG")
    return image.getvalue()


def test_config(tmp_path):
    path = tmp_path / "config.toml"
    work = tmp_path / "作業フォルダ"
    first = tmp_path / "写真 A"
    second = tmp_path / "写真 B"
    main(["--config", str(path), "init", "--work-dir", str(work), "--folder", str(first), "--folder", str(second)])
    config = load_config(path)
    assert config == Config(str(work.resolve()), (str(first.resolve()), str(second.resolve())), passphrase=config.passphrase)
    assert len(config.passphrase) == 32
    with pytest.raises(SystemExit) as repeat:
        main(["init", "--config", str(path)])
    assert repeat.value.code == 1
    assert load_config(path) == config
    save_config(path, replace(config, model="gemma", device="cpu", evaluation=True))
    assert load_config(path).evaluation
    path.write_text("upload_max_pixels = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="upload_max_pixels"):
        load_config(path)
    path.write_text("port = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="port"):
        load_config(path)
    config_path, data_path = default_paths()
    assert config_path.name == "config.toml" and data_path.name == "photosearch"
    assert config_path.is_absolute() and data_path.is_absolute()


def test_folder_source_heic_and_other_formats(tmp_path):
    root = tmp_path / "photos"
    root.mkdir()
    image = Image.new("RGB", (16, 12), "red")
    exif = Image.Exif()
    exif[34665] = {36867: "2024:03:04 05:06:07"}
    image.info["exif"] = exif.tobytes()
    from_pillow(image).save(root / "phone.HEIC")
    from_pillow(image).save(root / "other.heif")
    image.save(root / "a.png")
    image.save(root / "b.webp")
    image.save(root / "c.jpg")
    (root / "skip.txt").write_text("no")
    source = FolderSource(root)
    expected = ["a.png", "b.webp", "c.jpg", "other.heif", "phone.HEIC"]
    photos = list(source.photos())
    assert [photo.locator.name for photo in photos] == expected
    with source.open(photos[-1]) as stream, open_image(stream) as original:
        assert original.format == "HEIF"
        assert original.getexif().get_ifd(34665)[36867] == "2024:03:04 05:06:07"
    work = tmp_path / "work"
    app = PhotoApp(Config(str(work), (str(root),)), work, lambda *a, **kw: FakeEncoder([]))
    assert app.update() == {}
    assert app.engines["clipstral"].index.rows[-1]["taken_at"] == "2024:03:04 05:06:07"


def test_lan_auth_and_upload(tmp_path):
    work = tmp_path / "work"
    app = PhotoApp(Config(str(work), lan=True, passphrase=KEY, upload_max_mb=1), work, None)
    server = SimpleNamespace(app=app, lan_ip="192.168.0.30", server_port=8240,
                             work_dir=work, top=20)

    def remote(path, body=None, **options):
        return http(server, path, body, host=LAN, **options)

    assert remote("/")[0] == 401
    assert remote("/api/status")[0] == 401
    assert remote("/?key=bad")[0] == 401
    assert remote("/api/upload", image_bytes(), origin=f"http://{LAN}")[0] == 401
    code, headers, _ = remote(f"/?key={KEY}&eval=1")
    assert code == 303 and headers["Location"] == "/?eval=1"
    assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
    cookie = headers["Set-Cookie"].split(";")[0]
    assert b'data-eval="0"' in remote("/", cookie=cookie)[2]
    assert b'data-eval="1"' in remote("/?eval=1", cookie=cookie)[2]
    assert remote("/manifest.webmanifest", cookie=cookie)[0] == 200
    assert remote("/icon.svg", cookie=cookie)[1]["Content-Type"] == "image/svg+xml"

    assert remote("/api/upload", image_bytes(), cookie=cookie)[0] == 403
    assert remote("/api/labels", {}, cookie=cookie, origin="http://example.test")[0] == 403
    options = {"cookie": cookie, "origin": f"http://{LAN}"}
    assert remote("/api/upload", length=1_000_001, **options)[0] == 413
    assert remote("/api/upload", b"not a photo", **options)[0] == 400
    code, _, body = remote("/api/upload", image_bytes(), **options)
    assert code == 201 and app.wake.is_set()
    saved = work / "uploads" / date.today().isoformat() / json.loads(body)["name"]
    assert list(saved.parent.iterdir()) == [saved]
    assert saved.read_bytes() == image_bytes()
    assert http(server, "/")[0] == 200
    assert http(server, "/api/upload", image_bytes())[0] == 403
    assert http(server, "/api/upload", image_bytes(), origin=f"http://{LOCAL}")[0] == 201


def test_lan_session_issuance_expiration_restart_and_reset(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    work = tmp_path / "override"
    config = Config(str(tmp_path / "unused"), lan=True, passphrase=KEY)
    save_config(path, config, create=True)
    app = PhotoApp(config, work, None, config_path=path)
    server = SimpleNamespace(app=app, lan_ip="192.168.0.30", server_port=8240, work_dir=work)
    now = 1000
    monkeypatch.setattr(photo_server, "time", lambda: now)

    def login(phrase):
        code, headers, _ = http(server, "/?" + urlencode({"key": phrase}), host=LAN)
        assert code == 303
        assert "Max-Age=2592000" in headers["Set-Cookie"]
        return headers["Set-Cookie"].split(";")[0]

    first = login(KEY)
    second = login(KEY)
    assert first != second and KEY not in first + second
    assert http(server, "/api/status", host=LAN, cookie="photosearch_session=guessed")[0] == 401
    server.app = PhotoApp(config, work, None, config_path=path)
    now += 2_591_999
    assert http(server, "/api/status", host=LAN, cookie=first)[0] == 200
    now += 1
    assert http(server, "/api/status", host=LAN, cookie=first)[0] == 401
    active = [login(KEY), login(KEY)]
    main(["passphrase", "--reset", "--config", str(path)])
    changed = load_config(path)
    assert changed == replace(config, passphrase=changed.passphrase) and changed.passphrase != KEY
    for cookie in active:
        assert http(server, "/api/status", host=LAN, cookie=cookie)[0] == 401
    assert http(server, f"/?key={KEY}", host=LAN)[0] == 401
    assert http(server, "/api/status", host=LAN, cookie=login(changed.passphrase))[0] == 200


def test_upload_pixel_limit_precedes_decode(tmp_path, monkeypatch):
    work = tmp_path / "work"
    app = PhotoApp(Config(str(work), upload_max_pixels=192), work, None)
    server = SimpleNamespace(app=app, server_port=8240, work_dir=work)
    accepted, rejected = image_bytes(), image_bytes((193, 1))
    original = photo_server.open_image
    decoded = []

    def record_decode(path):
        image = original(path)
        load = image.load

        def decode():
            decoded.append(image.size)
            return load()

        image.load = decode
        return image

    monkeypatch.setattr(photo_server, "open_image", record_decode)
    assert http(server, "/api/upload", rejected, origin=f"http://{LOCAL}")[0] == 413
    assert not app.wake.is_set() and not decoded
    assert http(server, "/api/upload", accepted, origin=f"http://{LOCAL}")[0] == 201
    assert decoded == [(12, 16)]
    assert len(list(app.uploads.glob("*/*"))) == 1


def test_concurrent_uploads_decode_one_at_a_time(tmp_path, monkeypatch):
    work = tmp_path / "work"
    app = PhotoApp(Config(str(work)), work, None)
    server = SimpleNamespace(app=app, server_port=8240, work_dir=work)
    data = image_bytes()
    first_open = Event()
    second_waiting = Event()
    release = Event()
    opened = []
    results = []
    original = photo_server.open_image
    lock = app.upload_decode_lock

    class ObservedLock:
        def __enter__(self):
            if lock.locked():
                second_waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    def pause_first(path):
        opened.append(path)
        if len(opened) == 1:
            first_open.set()
            assert release.wait(5)
        return original(path)

    def post():
        results.append(http(server, "/api/upload", data, origin=f"http://{LOCAL}")[0])

    app.upload_decode_lock = ObservedLock()
    monkeypatch.setattr(photo_server, "open_image", pause_first)
    first, second = Thread(target=post), Thread(target=post)
    first.start()
    try:
        assert first_open.wait(5)
        second.start()
        assert second_waiting.wait(5)
        assert len(opened) == 1
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert results == [201, 201] and len(opened) == 2


@pytest.mark.parametrize("name", ["uploads", "upload-date", "thumbs", "clipstral", "gemma"])
def test_rejects_linked_work_directories(tmp_path, name):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    app = PhotoApp(Config(str(work)), work, lambda *a, **kw: FakeEncoder([]))
    if name == "upload-date":
        app.uploads.mkdir()
        link = app.uploads / date.today().isoformat()
    else:
        link = work / name
    link.symlink_to(outside, target_is_directory=True)
    if name in {"uploads", "upload-date"}:
        server = SimpleNamespace(app=app, server_port=8240, work_dir=work)
        assert http(server, "/api/upload", image_bytes(), origin=f"http://{LOCAL}")[0] == 400
    if name != "upload-date":
        with pytest.raises(ValueError, match="リンク"):
            app.update()
    if name in {"clipstral", "gemma"}:
        with pytest.raises(ValueError, match="リンク"):
            app.restore()
    assert not list(outside.iterdir())


@pytest.mark.parametrize("kind", ["absolute", "parent", "symlink"])
def test_external_index_thumbnail_is_not_used(tmp_path, kind):
    photos = tmp_path / "photos"
    photos.mkdir()
    original = photos / "original.png"
    original.write_bytes(image_bytes())
    work = tmp_path / "work"
    seen = []
    app = PhotoApp(Config(str(work), (str(photos),)), work, lambda *a, **kw: FakeEncoder(seen))
    app.update()
    index = work / "clipstral" / "index.jsonl"
    row = json.loads(index.read_text())
    valid = row["thumbnail"]
    outside = tmp_path / "external.png"
    outside.write_bytes(image_bytes((90, 90)))
    if kind == "symlink":
        rogue = work / "thumbs" / ("f" * 64 + ".jpg")
        rogue.symlink_to(outside)
        row["thumbnail"] = str(rogue.relative_to(work))
    else:
        row["thumbnail"] = str(outside) if kind == "absolute" else "../external.png"
    index.write_text(json.dumps(row) + "\n")
    app.restore()
    assert not app.engines["clipstral"].search(QUERY)[0]["thumbnail"]
    seen.clear()
    app.update()
    assert seen == [(12, 16)]
    assert app.engines["clipstral"].search(QUERY)[0]["thumbnail"] == valid
    assert outside.read_bytes() == image_bytes((90, 90))


def test_thumbnail_cleanup_keeps_other_model_references(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    original = photos / "original.jpg"
    Image.new("RGB", (12, 16), "blue").save(original)
    work = tmp_path / "work"
    factory = lambda *a, **kw: FakeEncoder([])
    build_indexes(photos, work, ["clipstral", "gemma"], encoder_factory=factory)
    first, = (work / "thumbs").iterdir()
    Image.new("RGB", (24, 28), "red").save(original)
    build_indexes(photos, work, ["clipstral"], encoder_factory=factory)
    assert first.is_file()
    updated, = set((work / "thumbs").iterdir()) - {first}
    build_indexes(photos, work, ["gemma"], encoder_factory=factory)
    assert not first.exists() and updated.is_file()
    original.unlink()
    update_indexes([FolderSource(photos)], work, ["clipstral", "gemma"], encoder_factory=factory,
                   prune=lambda name: True)
    assert not updated.exists()


def test_thumbnail_cleanup_waits_for_other_server_lease(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    original = photos / "original.jpg"
    Image.new("RGB", (12, 16), "blue").save(original)
    work = tmp_path / "work"
    app = PhotoApp(Config(str(work), (str(photos),)), work, lambda *a, **kw: FakeEncoder([]))
    app.update()
    old, = (work / "thumbs").iterdir()
    with file_lock(work / ".snapshots.lock", shared=True):
        original.unlink()
        app.update()
        assert not app.engines["clipstral"].index.rows
        assert old.is_file()
    app.update()
    assert not old.exists()


def test_serve_cli_updates_in_background(tmp_path, monkeypatch):
    folders = [tmp_path / name for name in ("A", "B")]
    for folder in folders:
        folder.mkdir()
    old = folders[0] / "old.jpg"
    keep = folders[0] / "keep.jpg"
    Image.new("RGB", (20, 20), "red").save(old)
    Image.new("RGB", (25, 25), "blue").save(keep)
    work = tmp_path / "work"
    path = tmp_path / "config.toml"
    save_config(path, Config(str(tmp_path / "unused"), tuple(map(str, folders)), interval_seconds=1), create=True)
    seen = []
    started = Event()
    release = Event()
    initial_ready = Event()
    initial_finished = Event()

    class PausedEncoder(FakeEncoder):
        def encode_images(self, images):
            if initial_ready.is_set() and not release.is_set():
                started.set()
                assert release.wait(5)
            return super().encode_images(images)

    def factory(key, device, revision=None):
        return PausedEncoder(seen)

    build_indexes(folders[0], work, ["clipstral", "gemma"], encoder_factory=factory)
    save_labels(work, {QUERY: {str(keep)}})
    seen.clear()

    update = PhotoApp.update

    def mark_after_update(app):
        result = update(app)
        initial_finished.set()
        return result

    def no_bind(server):
        server.server_port = 8240

    def wait_until(predicate):
        deadline = monotonic() + 5
        while not predicate():
            assert monotonic() < deadline, self_status()
            sleep(0.01)

    def self_status():
        return http(running[0], "/api/status")[2]

    running = []

    def browser(server):
        running.append(server)

        def status():
            return json.loads(self_status())

        def search():
            code, _, body = http(server, SEARCH)
            assert code == 200
            return json.loads(body)

        def paths(key):
            return {row["id"] for row in search()["results"][key]}

        try:
            assert initial_finished.wait(5)
            assert paths("clipstral") == paths("gemma") == {photo_id(str(old)), photo_id(str(keep))}
            assert search()["labels"] == [photo_id(str(keep))]
            previous = set((work / "thumbs").iterdir())
            old.unlink()
            Image.new("RGB", (37, 41), "red").save(keep)
            new = folders[1] / "added.png"
            new.write_bytes(image_bytes())
            initial_ready.set()
            assert started.wait(5)
            assert status()["progress"] == [0, 2]
            assert paths("clipstral") == {photo_id(str(old)), photo_id(str(keep))}
            with server.app.search_snapshot() as old_engines:
                release.set()
                wait_until(lambda: paths("clipstral") == paths("gemma") == {photo_id(str(keep)), photo_id(str(new))})
                assert {Path(row["path"]) for row in old_engines["clipstral"].search(QUERY)} == {old, keep}
                for thumb in previous:
                    assert http(server, f"/thumbs/{thumb.name}")[0] == 200
            wait_until(lambda: all(not thumb.exists() for thumb in previous))
            assert sorted(seen) == [(12, 16), (12, 16), (37, 41), (37, 41)]

            code, _, body = http(server, "/api/upload", image_bytes(), origin=f"http://{LOCAL}")
            assert code == 201
            uploaded = work / "uploads" / date.today().isoformat() / json.loads(body)["name"]
            wait_until(lambda: photo_id(str(uploaded)) in paths("clipstral"))
            assert status()["count"] == 3
            assert http(server, "/api/labels", {"query": QUERY, "path": str(new), "selected": True},
                        origin=f"http://{LOCAL}")[0] == 200
            assert load_labels(work) == {QUERY: {str(keep), str(new)}}
        finally:
            release.set()

    monkeypatch.setattr(PhotoApp, "update", mark_after_update)
    monkeypatch.setattr(PhotoServer, "server_bind", no_bind)
    monkeypatch.setattr(PhotoServer, "server_activate", lambda server: None)
    monkeypatch.setattr(PhotoServer, "serve_forever", browser)
    main(["serve", "--work-dir", str(work), "--config", str(path)], encoder_factory=factory)
    assert running and running[0].app.stop.is_set()


def test_serve_returns_while_update_is_blocked(tmp_path, monkeypatch):
    work = tmp_path / "work"
    path = tmp_path / "config.toml"
    save_config(path, Config(str(work)), create=True)
    started = Event()
    release = Event()
    finished = Event()
    stopped = Event()
    workers = []

    def blocked_update(app):
        from threading import current_thread

        workers.append(current_thread())
        started.set()
        try:
            assert release.wait(5)
        finally:
            finished.set()

    def no_bind(server):
        server.server_port = 8240

    def run_cli():
        main(["serve", "--config", str(path)])
        stopped.set()

    monkeypatch.setattr(PhotoApp, "update", blocked_update)
    monkeypatch.setattr(PhotoServer, "server_bind", no_bind)
    monkeypatch.setattr(PhotoServer, "server_activate", lambda server: None)
    monkeypatch.setattr(PhotoServer, "serve_forever", lambda server: started.wait(5))
    caller = Thread(target=run_cli)
    caller.start()
    try:
        assert started.wait(5)
        assert stopped.wait(3)
        assert workers[0].daemon and not finished.is_set()
    finally:
        release.set()
        caller.join(5)
        if workers:
            workers[0].join(5)
    assert finished.is_set()


def test_existing_work_dir_is_kept_without_folders(tmp_path):
    photos = tmp_path / "old-photos"
    photos.mkdir()
    p = photos / "a.jpg"
    Image.new("RGB", (16, 16), "blue").save(p)
    work = tmp_path / "work"
    seen = []

    def factory(*args, **kwargs):
        return FakeEncoder(seen)

    build_indexes(photos, work, ["gemma"], encoder_factory=factory)
    save_labels(work, {QUERY: {str(p)}})
    p.unlink()
    seen.clear()
    app = PhotoApp(Config(str(work)), work, factory)
    app.update()
    assert list(app.engines) == ["gemma"] and not seen
    assert app.engines["gemma"].search(QUERY)[0]["path"] == str(p)
    assert load_labels(work) == {QUERY: {str(p)}}


def test_serve_lan_creates_and_persists_passphrase(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    path = tmp_path / "config.toml"
    save_config(path, Config(str(work), lan_ip="192.168.0.30"), create=True)

    def no_bind(server):
        assert server.server_address == ("0.0.0.0", 8240)
        server.server_port = 8240

    monkeypatch.setattr(PhotoServer, "server_bind", no_bind)
    monkeypatch.setattr(PhotoServer, "server_activate", lambda server: None)
    monkeypatch.setattr(PhotoServer, "serve_forever", lambda server: None)
    main(["serve", "--config", str(path), "--lan"], encoder_factory=lambda *a, **kw: FakeEncoder([]))
    stored = load_config(path)
    assert len(stored.passphrase) == 32 and not stored.lan
    assert f"http://{LAN}/?key={stored.passphrase}" in capsys.readouterr().out
