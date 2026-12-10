from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import stat
import tempfile
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from google.auth.transport.requests import AuthorizedSession
from google.oauth2.credentials import Credentials
from PIL import Image
import pytest
from requests import Response
from requests.adapters import BaseAdapter

from photosearch.sources import drive as photo_drive
from photosearch.sources import picker as photo_picker
from photosearch import cli as photosearch
from photosearch.config import Config, load_config, save_config
from photosearch.index import update_indexes
from photosearch.sources.picker import API, RESELECT, SCOPE, PhotosPickerSource
from photosearch.search import IndexReadError, load_index
from photosearch.sources import PhotoUnavailable
from test_app import LOCAL, http
from test_photo_search import FakeEncoder

URI = "https://photos.google.com/photopicker/example"
MEDIA = "https://lh3.googleusercontent.com/"
TAKEN = "2025-05-04T17:00:00Z"
MODEL = "clipstral"
ORIGIN = "http://" + LOCAL


def session(*, ready=True, timeout="5s"):
    return {"id": "session/one", "pickerUri": URI, "mediaItemsSet": ready,
            "pollingConfig": {"pollInterval": "1.25s", "timeoutIn": timeout}}


def item(key, *, kind="PHOTO", mime="image/png"):
    return {"id": key, "type": kind, "createTime": TAKEN, "mediaFile": {
        "baseUrl": MEDIA + key, "filename": key + ".png", "mimeType": mime,
        "mediaFileMetadata": {"width": 2048, "height": 1536},
    }}


def image_payload():
    pixels = Random(0).randbytes(1024 * 768 * 3)
    stream = BytesIO()
    with Image.frombytes("RGB", (1024, 768), pixels) as image:
        image.save(stream, format="PNG")
    return stream.getvalue()


class FakePicker(BaseAdapter):
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.closed = 0

    def send(self, request, **kwargs):
        parts = urlsplit(request.url)
        url = parts._replace(query="").geturl()
        assert request.headers["Authorization"] == "Bearer fake-token"
        self.requests.append((request.method, url, parse_qs(parts.query), kwargs))
        method, expected, body, *options = self.replies.pop(0)
        assert (request.method, url) == (method, expected)
        if callable(body):
            body = body()
        response = Response()
        response.status_code = options[0] if options else 200
        response.headers.update(options[1] if len(options) > 1 else {})
        response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        response._content_consumed = True
        response.request = request
        return response

    def close(self):
        self.closed += 1

    def factory(self, token_path):
        auth = AuthorizedSession(Credentials(token="fake-token"))
        auth.mount("https://", self)
        return auth


def picking_replies(result, *calls):
    return [("POST", API + "/sessions", result), *calls,
            ("DELETE", API + "/sessions/session%2Fone", b"", 204)]


@pytest.mark.parametrize("times_out", [False, True])
def test_picker_polling_deadline_and_cleanup(tmp_path, times_out):
    endpoint = API + "/sessions/session%2Fone"
    initial = session(ready=False, timeout="1.6s" if times_out else "5s")
    polls = [("GET", endpoint, {"mediaItemsSet": False, "pollingConfig": {"pollInterval": "0.5s"}})]
    if not times_out:
        polls.append(("GET", endpoint, {"mediaItemsSet": True}))
    fake = FakePicker(*picking_replies(initial, *polls))
    waits = []

    def wait(seconds):
        waits.append(seconds)

    source = PhotosPickerSource(tmp_path, tmp_path / "token", session_factory=fake.factory,
                                clock=lambda: sum(waits), wait=wait)
    if times_out:
        with pytest.raises(PhotoUnavailable, match="時間切れ"), source.picking() as (uri, created):
            assert uri == URI
            source.wait_for_selection(created)
        assert waits == pytest.approx([1.25, 0.35])
    else:
        with source.picking() as (uri, created):
            assert uri == URI
            source.wait_for_selection(created)
        assert waits == [1.25, 0.5]
    assert fake.requests[1][3]["timeout"][1] == pytest.approx(0.35 if times_out else 3.75)
    assert not fake.replies and fake.closed == 1
    assert source.selection is None


def test_picker_429_and_5xx(tmp_path):
    endpoint = API + "/sessions"
    fake = FakePicker(
        ("POST", endpoint, {}, 429, {"Retry-After": "3"}),
        ("POST", endpoint, {}, 503),
        *picking_replies(session()),
    )
    waits = []
    source = PhotosPickerSource(tmp_path, tmp_path / "token", session_factory=fake.factory, wait=waits.append)
    with source.picking():
        pass
    assert waits == [3, 2]
    assert not fake.replies and fake.closed == 1


def test_picker_cli_import_reselect_and_remove(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    config_path = tmp_path / "config.toml"
    config = Config(str(work), photos_enabled=True)
    save_config(config_path, config, create=True)
    assert load_config(config_path) == config
    data = image_payload()
    assert len(data) > 2_000_000
    list_url = API + "/mediaItems"
    download_a = ("GET", MEDIA + "a=w1024-h1024", data)
    download_b = ("GET", MEDIA + "b=w1024-h1024", data)
    two_photos = ("GET", list_url, {"mediaItems": [item("a"), item("b")]})
    fake = FakePicker(
        *picking_replies(
            session(),
            ("GET", list_url, {"mediaItems": [item("a"), item("video", kind="VIDEO")], "nextPageToken": "next"}),
            ("GET", list_url, {"mediaItems": [item("b"), item("ignored", mime="text/plain"), item("a")]}),
            download_a, download_b,
        ),
        *picking_replies(session(), two_photos, download_a, download_b),
        *picking_replies(session(), two_photos),
    )
    monkeypatch.setattr(photo_picker, "picker_session", fake.factory)
    opened = []
    monkeypatch.setattr(photosearch.webbrowser, "open", lambda uri: opened.append(uri) or True)
    created = []
    original_temp = tempfile._mkstemp_inner

    def capture_temp(*args, **kwargs):
        fd, name = original_temp(*args, **kwargs)
        created.append(Path(name))
        return fd, name

    monkeypatch.setattr(tempfile, "_mkstemp_inner", capture_temp)
    seen = []

    def encoder(*args, **kwargs):
        return FakeEncoder(seen)

    def cli(*args):
        photosearch.main(["--config", str(config_path), "photos", *args], encoder_factory=encoder)
        return capsys.readouterr().out

    assert "索引に 2 枚を追加。動画 1 件をスキップ。" in cli("pick")
    assert seen == [(1024, 768)] * 2
    assert fake.requests[1][2] == {"sessionId": ["session/one"], "pageSize": ["100"]}
    assert fake.requests[2][2] == fake.requests[1][2] | {"pageToken": ["next"]}
    first = load_index(work, MODEL)
    assert [row["path"] for row in first.rows] == ["photos:a", "photos:b"]
    assert all(row["taken_at"] == TAKEN for row in first.rows)
    assert first.rows[0]["source_version"] == {"id": "a", "createTime": TAKEN}
    state = work / "photos-picked.json"
    records = json.loads(state.read_text())
    assert records["a"] == {"id": "a", "createTime": TAKEN, "filename": "a.png", "mimeType": "image/png",
                            "width": 2048, "height": 1536, "addedAt": records["a"]["addedAt"]}
    assert all(path.is_relative_to(work) for path in created)
    assert max(path.stat().st_size for path in tmp_path.rglob("*") if path.is_file()) < len(data)
    thumbs = [work / row["thumbnail"] for row in first.rows]
    for thumb in thumbs:
        with Image.open(thumb) as thumbnail:
            assert thumbnail.size == (512, 384)

    app = photosearch.PhotoApp(config, work, encoder, config_path=config_path)
    assert app.update() == {}
    assert fake.closed == 1
    assert load_index(work, MODEL).rows == first.rows
    update_indexes([], work, ["gemma"], encoder_factory=encoder)
    skipped = app.update()
    assert list(skipped) == ["photos:a", "photos:b"]
    assert str(skipped["photos:a"]) == RESELECT and RESELECT in app.error
    assert load_index(work, MODEL).rows == first.rows
    assert load_index(work, "gemma").rows == []
    assert json.loads(state.read_text()) == records

    assert "索引に 2 枚を追加" in cli("pick")
    assert load_index(work, "gemma").rows == first.rows
    assert "索引に 0 枚を追加" in cli("pick")
    assert len(seen) == 4
    assert opened == [URI] * 3 and not fake.replies and fake.closed == 3
    assert json.loads(state.read_text()) == records
    assert "2 枚" in cli("list")

    assert "1 枚を外しました" in cli("remove", "photos:a")
    assert list(json.loads(state.read_text())) == ["b"]
    assert not thumbs[0].exists() and thumbs[1].is_file()
    for key in (MODEL, "gemma"):
        assert [row["path"] for row in load_index(work, key).rows] == ["photos:b"]
    assert "1 枚を外しました" in cli("remove", "--all")
    assert json.loads(state.read_text()) == {}
    assert list((work / "thumbs").iterdir()) == []
    assert all(len(load_index(work, key).rows) == 0 for key in (MODEL, "gemma"))


def test_picker_reselect_updates_filename_without_reencoding(tmp_path, monkeypatch):
    work = tmp_path / "work"
    original = item("a")
    renamed = original | {"mediaFile": original["mediaFile"] | {"filename": "new.png"}}
    fake = FakePicker(
        *picking_replies(session(), ("GET", API + "/mediaItems", {"mediaItems": [original]}),
                         ("GET", MEDIA + "a=w1024-h1024", image_payload())),
        *picking_replies(session(), ("GET", API + "/mediaItems", {"mediaItems": [renamed]})),
    )
    monkeypatch.setattr(photo_picker, "picker_session", fake.factory)
    seen = []
    app = photosearch.PhotoApp(Config(str(work), photos_enabled=True), work, lambda *a, **kw: FakeEncoder(seen))
    assert app.start_picker() == URI
    app.picker_worker.join(timeout=5)
    before, = load_index(work, MODEL).rows
    source = app.picker_source()
    original_record = source.records()["a"]

    assert app.start_picker() == URI
    app.picker_worker.join(timeout=5)
    assert seen == [(1024, 768)]
    assert not fake.replies
    assert source.records()["a"] == original_record | {"filename": "new.png"}
    assert load_index(work, MODEL).rows == [before | {"filename": "new.png"}]
    assert app.update() == {}
    assert seen == [(1024, 768)]


def test_picker_expired_image_keeps_existing_row(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = image_payload()
    choice = ("GET", API + "/mediaItems", {"mediaItems": [item("a")]})
    download = MEDIA + "a=w1024-h1024"
    fake = FakePicker(
        *picking_replies(session(), choice, ("GET", download, data)),
        *picking_replies(session(), choice, ("GET", download, {}, 403)),
    )
    monkeypatch.setattr(photo_picker, "picker_session", fake.factory)
    app = photosearch.PhotoApp(Config(str(work), photos_enabled=True), work, lambda *a, **kw: FakeEncoder([]))
    assert app.start_picker() == URI
    app.picker_worker.join(timeout=5)
    existing = load_index(work, MODEL).rows[0]
    (work / existing["thumbnail"]).unlink()
    assert str(app.update()["photos:a"]) == RESELECT
    assert app.start_picker() == URI
    app.picker_worker.join(timeout=5)
    assert app.picker_status == {"state": "done", "added": 0, "videos": 0, "skipped": 1, "error": RESELECT}
    assert load_index(work, MODEL).rows == [existing]
    assert not fake.replies and fake.closed == 2

    matrix = work / MODEL / "embeddings.npy"
    matrix.write_bytes(b"broken matrix")
    rows = (work / MODEL / "index.jsonl").read_bytes()
    records = (work / "photos-picked.json").read_bytes()
    with pytest.raises(IndexReadError, match=RESELECT):
        app.update()
    assert RESELECT in app.error
    with pytest.raises(IndexReadError):
        app.remove_picker()
    assert matrix.read_bytes() == b"broken matrix"
    assert (work / MODEL / "index.jsonl").read_bytes() == rows
    assert (work / "photos-picked.json").read_bytes() == records


def test_picker_login_logout_and_paths(tmp_path, monkeypatch):
    work = tmp_path / "work"
    config_path = tmp_path / "config.toml"
    config = Config(str(work), drive_client_secret="shared.json", photos_token="auth/token.json")
    save_config(config_path, config, create=True)
    calls = []
    flow = SimpleNamespace(credentials=SimpleNamespace(to_json=lambda: '{"token": "fake"}'),
                           run_local_server=lambda **kwargs: calls.append(kwargs))

    def from_file(path, *, scopes):
        calls.append((Path(path), scopes))
        return flow

    monkeypatch.setattr(photo_drive.InstalledAppFlow, "from_client_secrets_file", from_file)
    photosearch.main(["photos", "login", "--config", str(config_path)])
    token = work / "auth/token.json"
    assert calls[0] == (tmp_path / "shared.json", [SCOPE])
    assert calls[1]["host"] == "127.0.0.1" and calls[1]["open_browser"] and calls[1]["port"] == 0
    assert json.loads(token.read_text()) == {"token": "fake"}
    if os.name != "nt":
        assert stat.S_IMODE(token.stat().st_mode) == 0o600
        token.chmod(0o644)
        with pytest.raises(ValueError, match="権限"):
            photo_picker.picker_session(token)
    photosearch.main(["photos", "logout", "--config", str(config_path)])
    assert not token.exists()

    def paths(**changes):
        return photo_picker.photos_paths(replace(config, **changes), work, tmp_path)

    assert paths(photos_client_secret="picker.json")[0] == tmp_path / "picker.json"
    with pytest.raises(ValueError, match="作業フォルダ内"):
        paths(photos_token="../outside.json")
    with pytest.raises(ValueError, match="別のファイル"):
        paths(photos_token=config.drive_token)
    with pytest.raises(ValueError, match="PoC の外"):
        paths(photos_client_secret=str(photo_drive.POC / "client_secret.json"))


def test_picker_web_button_origin_status_and_remove(tmp_path, monkeypatch):
    work = tmp_path / "work"
    config = Config(str(work), photos_enabled=True)

    def make_app(enabled):
        return photosearch.PhotoApp(replace(config, photos_enabled=enabled), work, lambda *a, **kw: FakeEncoder([]))

    app = make_app(True)
    server = SimpleNamespace(app=make_app(False), work_dir=work, server_port=8240, top=20)
    assert 'id="photos-pick"' not in http(server, "/")[2].decode()
    assert http(server, "/api/photos/pick", {}, origin=ORIGIN)[0] == 404
    server.app = app
    page = http(server, "/")[2].decode()
    assert 'id="photos-pick">Google フォトから選ぶ' in page
    assert "/autoclose" in page and "索引から外す" in page

    poll, download = Event(), Event()
    data = image_payload()
    list_url = API + "/mediaItems"
    with_poll = session(ready=False)
    with_poll["pollingConfig"]["pollInterval"] = "0.01s"

    def selected():
        assert poll.wait(5)
        return {"mediaItemsSet": True}

    def image():
        assert download.wait(5)
        return data

    fake = FakePicker(*picking_replies(
        with_poll, ("GET", API + "/sessions/session%2Fone", selected),
        ("GET", list_url, {"mediaItems": [item("a"), item("movie", kind="VIDEO")]}),
        ("GET", MEDIA + "a=w1024-h1024", image),
    ))
    monkeypatch.setattr(photo_picker, "picker_session", fake.factory)

    def status():
        return json.loads(http(server, "/api/status")[2])["picker"]

    with app.serving():
        assert http(server, "/api/photos/pick", {})[0] == 403
        assert http(server, "/api/photos/pick", {}, origin="http://example.test")[0] == 403
        assert http(server, "/api/photos/pick", {}, host="example.test", origin="http://example.test")[0] == 403
        assert fake.requests == []
        code, _, payload = http(server, "/api/photos/pick", {}, origin=ORIGIN)
        assert code == 201 and json.loads(payload) == {"pickerUri": URI}
        try:
            assert status() == {"state": "waiting"}
            assert http(server, "/api/photos/pick", {}, origin=ORIGIN)[0] == 400
            with pytest.raises(photosearch.PickerBusy):
                make_app(True).start_picker()
            poll.set()
            end = monotonic() + 4
            while status()["state"] != "importing" and monotonic() < end:
                sleep(0.01)
            assert status() == {"state": "importing", "done": 0, "total": 1}
        finally:
            poll.set()
            download.set()
            app.picker_worker.join(timeout=5)
        assert status() == {"state": "done", "added": 1, "videos": 1, "skipped": 0}
        assert not fake.replies and fake.closed == 1
        row = app.engines[MODEL].index.rows[0]
        assert http(server, "/api/photos/remove", {"id": row["path"]})[0] == 403
        assert http(server, "/api/photos/remove", {"id": "drive:a"}, origin=ORIGIN)[0] == 400
        assert http(server, "/api/photos/remove", {"id": row["path"]}, origin=ORIGIN)[0] == 200
        assert not app.engines[MODEL].index.rows
        assert not (work / row["thumbnail"]).exists()
        assert json.loads((work / "photos-picked.json").read_text()) == {}
