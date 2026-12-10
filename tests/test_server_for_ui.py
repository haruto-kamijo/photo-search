import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
from mcp import Client
from PIL import Image
import pytest

from photosearch import cli, server
from photosearch.config import load_config, save_config
from photosearch.index import save_index
from photosearch.mcp_server import create_server
from photosearch.search import folder_id, load_index, photo_id
from photosearch.sources import FolderSource
from photosearch.storage import active_folder, model_folder
from test_export import unchunk
from test_package_models import call, collection


LOCAL = "127.0.0.1:8240"
LAN = "192.168.0.30:8240"
ORIGIN = "http://" + LOCAL
LAN_ORIGIN = "http://" + LAN
SOURCES = "/api/sources"
FOLDERS = SOURCES + "/folders"
TICKETS = "/api/export.zip/ticket"


@pytest.fixture
def web(collection, tmp_path):
    work, red, blue, config = collection
    config = replace(config, search_max_top=3, passphrase="test-lan-session")
    path = tmp_path / "config.toml"
    save_config(path, config, create=True)
    app = cli.PhotoApp(config, work, config_path=path)
    app.update()
    return SimpleNamespace(app=app, server_port=8240, top=20, max_top=config.search_max_top,
                           work_dir=work, lan_ip=LAN.split(":")[0], zip_tickets=server.ZipTickets(),
                           api_token="test-local-key"), red, blue


def get(web, path, **kwargs):
    status, _, body = call(web, path, **kwargs)
    assert status == 200, body
    return json.loads(body)


def url(action, **params):
    return f"/api/{action}?" + urlencode(params)


def lan_session(web):
    status, headers, _ = call(web, "/?key=test-lan-session", host=LAN, client="192.168.0.31")
    assert status == 303
    return {"host": LAN, "client": "192.168.0.31", "Cookie": headers["Set-Cookie"].split(";")[0]}


def test_search_filters_before_rank_and_pagination(web, tmp_path, capsys):
    http, red, blue = web
    app = http.app
    root = blue.parent.parent
    index = load_index(app.work_dir, "local")
    index.rows[0]["taken_at"] = "2026:12:10 10:00:00"
    index.rows[1]["taken_at"] = "2026:12:12 11:00:00"
    extra = [
        {"path": str(root / "third.jpg"), "taken_at": None},
        {"path": "drive:one", "filename": "drive-one.jpg", "taken_at": "2026-12-10T08:00:00Z"},
        {"path": "drive:two", "filename": "drive-two.jpg", "taken_at": "2026-12-12T08:00:00Z"},
        {"path": "photos:one", "filename": "picker.jpg", "taken_at": None},
    ]
    rows = index.rows + extra
    vectors = np.array([[0, 1], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0]], dtype=np.float32)
    save_index(active_folder(model_folder(app.work_dir, "local")), rows, vectors, index.meta)
    app.restore()

    def search(**kwargs):
        return get(http, url("search", q="湖", **kwargs))

    first = search(top=3)
    assert [row["source"] for row in first["results"]["local"]] == ["folder"] * 3
    assert first["has_more"] == {"local": True}
    drive = search(top=1, source="drive")
    assert drive["has_more"] == {"local": True}
    assert [(row["id"], row["location"], row["rank"]) for row in drive["results"]["local"]] == [
        ("drive:one", "drive-one.jpg", 1)
    ]
    photos = search(top=1, source="photos")
    assert photos["results"]["local"][0]["filename"] == "picker.jpg"
    assert photos["has_more"] == {"local": False}

    bounds = {"date_from": "2026-12-10", "date_to": "2026-12-12"}
    folder = {"folder": folder_id(root)}
    dated = search(**folder, **bounds)
    hits = dated["results"]["local"]
    assert {row["location"] for row in hits} == {"photos/album/blue.jpg", "photos/red.jpg"}
    assert {row["folder_id"] for row in hits} == {folder["folder"]}
    assert all("path" not in row for row in hits)
    assert dated["has_more"] == {"local": False}
    origin = photo_id(str(blue))
    similar = get(http, url("similar", id=origin, top=3, source="drive", **bounds))
    assert [row["id"] for row in similar["results"]["local"]] == ["drive:one", "drive:two"]
    assert similar["has_more"] == {"local": False}
    for params in ({"source": "other"}, {"folder": str(tmp_path)}, {"date_from": "2026-2-01"},
                   {"date_from": "2026-02-30"}, {"date_from": "2026-12-12", "date_to": "2026-12-10"}):
        assert call(http, url("search", q="湖", **params))[0] == 400

    config = ["--config", str(app.config_path)]
    capsys.readouterr()
    cli.main(config + ["search", "湖", "--top", "1", "--json", "--source", "drive"])
    assert json.loads(capsys.readouterr().out) == drive
    cli.main(config + ["similar", origin, "--json", "--source", "drive",
                       "--date-from", "2026-12-10", "--date-to", "2026-12-12"])
    assert json.loads(capsys.readouterr().out) == similar

    async def check_mcp():
        local = cli.PhotoApp(app.config, app.work_dir, read_only=True)
        async with Client(create_server(local)) as client:
            result = await client.call_tool("search_photos", {"query": "湖", "top": 1, "source": "drive"})
            assert [row["id"] for row in result.structured_content["photos"]] == ["drive:one"]
            assert result.structured_content["has_more"] == {"local": True}
            result = await client.call_tool("search_photos", {"query": "湖", **folder, **bounds})
            assert {row["id"] for row in result.structured_content["photos"]} == {origin, photo_id(str(red))}
            assert {row["folder_id"] for row in result.structured_content["photos"]} == {folder["folder"]}

    asyncio.run(check_mcp())


def test_folders_update_config_and_all_generations(web, tmp_path, monkeypatch):
    http, red, blue = web
    app = http.app
    root = red.parent
    account = lan_session(http)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    local = get(http, SOURCES)
    assert local["folders"] == [{"id": folder_id(root), "name": "photos", "path_hint": "~/photos", "count": 2}]
    assert local["drive"] == {"enabled": False, "signed_in": False, "folder_ids": [], "count": 0}
    assert local["photos"] == {"enabled": False, "signed_in": False, "count": 0}
    assert get(http, SOURCES, **account)["folders"] == [
        {"id": folder_id(root), "name": "photos", "count": 2}
    ]

    add = tmp_path / "旅 # 写真"
    add.mkdir()
    image = add / "山.jpg"
    Image.new("RGB", (16, 16), "green").save(image)
    unreadable = tmp_path / "unreadable"
    unreadable.mkdir()
    os_access = os.access
    monkeypatch.setattr(cli.os, "access", lambda path, mode: path != unreadable and os_access(path, mode))
    for folder, error in ((tmp_path / "missing", "見つかりません"), (red, "見つかりません"),
                          (unreadable, "読み取れません"), (http.work_dir, "別々"), (root, "すでに")):
        status, _, payload = call(http, FOLDERS, {"path": str(folder)}, Origin=ORIGIN)
        assert status == 400 and error in json.loads(payload)["error"]
    assert call(http, FOLDERS, {"path": str(add)}, Origin=LAN_ORIGIN, **account)[0] == 403
    assert call(http, FOLDERS, {"path": str(add)}, Origin="http://other")[0] == 403
    assert call(http, FOLDERS + "/remove", {"id": folder_id(root)}, Origin=LAN_ORIGIN, **account)[0] == 403
    assert call(http, FOLDERS + "/remove", {"id": str(root)}, Origin=ORIGIN)[0] == 400

    config = app.config_path
    original = config.read_text()
    original = original.replace("folders = [" + json.dumps(str(root)) + "]",
                                f'folders = [ # entrance\n    "{root}", # camera\n] # list')
    config.write_text("# start\n" + original)
    status, _, payload = call(http, FOLDERS, {"path": str(add)}, Origin=ORIGIN)
    assert status == 201 and json.loads(payload)["id"] == folder_id(add)
    assert app.wake.is_set() and load_config(config).folders == (str(root), str(add))
    assert get(http, SOURCES)["folders"][-1]["count"] == 0
    assert get(http, SOURCES)["folders"][-1]["name"] == add.name
    app.update()

    # Create an older generation and verify explicit removal purges both.
    old = active_folder(model_folder(app.work_dir, "local"))
    app.config = replace(app.config, embed_edge=128)
    app.update()
    active = active_folder(model_folder(app.work_dir, "local"))
    assert active != old

    def failed_listing(self):
        raise PermissionError("模擬した一覧の一時失敗")

    with monkeypatch.context() as patch:
        patch.setattr(FolderSource, "photos", failed_listing)
        with pytest.raises(RuntimeError, match="一覧を取得できなかった"):
            app.update()
        assert red.is_file() and str(red) in {row["path"] for row in load_index(app.work_dir, "local").rows}
        removed_thumbs = {row["thumbnail"] for row in load_index(app.work_dir, "local").rows
                          if row["path"] != str(image)}
        assert call(http, FOLDERS + "/remove", {"id": folder_id(root)}, Origin=ORIGIN)[0] == 200

    assert load_config(config).folders == (str(add),)
    contents = config.read_text()
    assert contents.startswith("# start\n")
    assert contents.index("# entrance") < contents.index("# camera") < contents.index("# list") < contents.index("[models.")
    assert [row["path"] for row in load_index(app.work_dir, "local").rows] == [str(image)]
    assert get(http, SOURCES)["folders"][0]["count"] == 1
    assert all(not (app.work_dir / name).exists() for name in removed_thumbs)
    assert red.is_file() and blue.is_file()
    assert {json.loads(line)["path"] for line in (old / "index.jsonl").read_text().splitlines()} == {str(image)}


def test_drive_login_start_and_status(web, monkeypatch):
    http, _, _ = web
    app = http.app
    app.config = replace(app.config, drive_enabled=True, drive_folders=("folder123",))
    finish, saved = Event(), Event()
    authorization = "https://accounts.google.com/o/oauth2/auth?state=fake"

    def login(secret, token, *, publish_url):
        assert token == app.work_dir / "drive-token.json"
        publish_url(authorization)
        assert finish.wait(5)
        saved.set()

    def credentials(token, *_):
        if token.name != "drive-token.json" or not saved.is_set():
            raise RuntimeError
        return SimpleNamespace(refresh_token="fake")

    monkeypatch.setattr(cli, "login", login)
    monkeypatch.setattr(cli, "oauth_credentials", credentials)
    route = SOURCES + "/drive/login"
    account = lan_session(http)
    assert call(http, route, {}, Origin=LAN_ORIGIN, **account)[0] == 403
    assert call(http, route, {}, Authorization="Bearer test-local-key")[0] == 403
    try:
        status, _, payload = call(http, route, {}, Origin=ORIGIN)
        assert status == 200 and json.loads(payload) == {"authorization_url": authorization}
        assert get(http, SOURCES)["drive"] == {
            "enabled": True, "signed_in": False, "folder_ids": ["folder123"], "count": 0,
        }
        assert call(http, route, {}, Origin=ORIGIN)[0] == 400
    finally:
        finish.set()
    assert saved.wait(5) and app.wake.wait(5)
    assert get(http, SOURCES)["drive"]["signed_in"] is True


def test_zip_ticket_origin_expiry_and_one_use(web, monkeypatch):
    http, red, _ = web
    payload = {"ids": [photo_id(str(red))], "name": "朝", "size": "original"}
    current = [100.0]
    monkeypatch.setattr(server, "monotonic", lambda: current[0])
    assert call(http, TICKETS, payload)[0] == 403
    assert call(http, TICKETS, payload | {"dest": "/forbidden"}, Origin=ORIGIN)[0] == 400

    def issue(**kwargs):
        status, _, data = call(http, TICKETS, payload, **kwargs)
        assert status == 200, data
        result = json.loads(data)
        assert datetime.fromisoformat(result["expires_at"]).utcoffset().total_seconds() == 0
        return result["download_url"]

    download = issue(Origin=ORIGIN)
    assert call(http, download)[0] == 403
    assert call(http, download, Origin="http://another")[0] == 403
    assert call(http, download, **{"Sec-Fetch-Site": "cross-site"})[0] == 403
    account = lan_session(http)
    assert call(http, download, Origin=LAN_ORIGIN, **account)[0] == 410

    with ThreadPoolExecutor(2) as pool:
        attempts = list(pool.map(lambda _: call(http, download, **{"Sec-Fetch-Site": "same-origin"}), range(2)))
    assert sorted(response[0] for response in attempts) == [200, 410]
    _, headers, wire = next(response for response in attempts if response[0] == 200)
    assert headers["Content-Disposition"].startswith("attachment;")
    archive, complete = unchunk(wire)
    assert complete
    with ZipFile(BytesIO(archive)) as zipped:
        assert zipped.read("red.jpg") == red.read_bytes()

    expired = issue(Origin=ORIGIN)
    current[0] += 300
    assert call(http, expired, Origin=ORIGIN)[0] == 410
    lan = issue(Origin=LAN_ORIGIN, **account)
    assert call(http, lan, Origin=LAN_ORIGIN, host=LAN, client=account["client"])[0] == 401
    assert call(http, lan, Origin=LAN_ORIGIN, host=LAN, Authorization="Bearer test-local-key")[0] == 401
    assert call(http, lan, Referer=LAN_ORIGIN + "/", **account)[0] == 200
    assert call(http, lan, Referer=LAN_ORIGIN + "/", **account)[0] == 410
