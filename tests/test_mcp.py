"""Exercise the MCP tools with the SDK's in-memory client and a fake index."""

import asyncio
from base64 import b64decode
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from mcp import Client
import numpy as np
from PIL import Image
import pytest

from photosearch import query
from photosearch.cli import PhotoApp, main
from photosearch.config import load_config
from photosearch.index import save_index
from photosearch.lock import file_lock
from photosearch.mcp_server import create_server
from photosearch.search import photo_id
from photosearch.server import server_identity
from photosearch.sources.picker import PhotosPickerSource
from photosearch.storage import active_folder, model_folder
from test_package_models import call, collection  # shared fake model and HTTP transport


@pytest.fixture
def indexed(collection):
    work, red, blue, config = collection
    Image.new("RGB", (720, 540), "blue").save(blue)
    config = replace(config, export_dir=str(work.parent / "output"), search_max_top=4)
    app = PhotoApp(config, work)
    app.update()
    index = app.engines["local"].index
    rows = {row["path"]: row for row in index.rows}
    blue_vector = index.embeddings[index.rows.index(rows[str(blue)])]
    rows[str(red)]["taken_at"] = "2026:12:12 10:00:00"
    rows[str(blue)]["taken_at"] = "2026:12:10 10:00:00"
    new_rows = [
        {"path": "drive:lake", "taken_at": "2026-12-11T12:00:00Z"},
        {"path": "photos:lake", "taken_at": None},
    ]
    folder = active_folder(model_folder(work, "local"))
    save_index(folder, index.rows + new_rows, np.vstack([index.embeddings, blue_vector, blue_vector]), index.meta)
    PhotosPickerSource(work, None).save_records({"pending": {
        "id": "pending", "filename": "pending.jpg", "createTime": "2026-12-11T12:00:00Z",
        "mimeType": "image/jpeg", "width": 16, "height": 16, "addedAt": "2026-12-11T12:00:00Z",
    }})
    app.config = replace(config, photos_enabled=True)
    app.restore()
    return app, photo_id(str(red)), photo_id(str(blue))


def test_tools_and_local_search(indexed, monkeypatch):
    app, red, blue = indexed
    local = PhotoApp(app.config, app.work_dir, read_only=True)
    loads = []
    original = local.encoder

    def track_encoder(*args, **kwargs):
        encoder = original(*args, **kwargs)
        loads.append(encoder)
        return encoder

    monkeypatch.setattr(local, "encoder", track_encoder)

    async def run():
        async with Client(create_server(local), mode="legacy") as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {"search_photos", "similar_photos", "view_photos", "export_photos", "index_status"}
            for name, tool in tools.items():
                assert "例" in tool.description and f"Example: {name}(" in tool.description
            assert set(tools["export_photos"].input_schema["properties"]) == {"photo_ids", "name", "size", "naming"}
            assert tools["search_photos"].input_schema["properties"]["top"]["default"] == 20

            status = (await client.call_tool("index_status")).structured_content
            assert status["count"] == 4 and not status["updating"] and not loads
            model = next(row for row in status["models"] if row["name"] == "local")
            assert model == {"name": "local", "generation": app.engines["local"].index.meta["generation"],
                             "count": 4, "reselect_pending": 1}
            with file_lock(app.work_dir / ".index-writer.lock"):
                result = await client.call_tool("index_status")
                assert result.structured_content["updating"]

            result = await client.call_tool("search_photos", {"query": "湖", "top": 100})
            assert not result.is_error
            rows = result.structured_content["photos"]
            assert len(rows) == 4 and rows[0]["id"] == blue
            assert rows[0]["location"] == "photos/album/blue.jpg"
            assert "thumbnail" not in rows[0] and str(app.work_dir.parent) not in result.model_dump_json()
            by_id = {row["id"]: row for row in rows}
            assert by_id["drive:lake"]["location"] == "https://drive.google.com/open?id=lake"
            assert by_id["photos:lake"]["location"] == "https://photos.google.com/lr/photo/lake"

            for filters, expected in [
                ({"source": "folder", "date_from": "2026-12-12"}, red),
                ({"source": "drive", "date_from": "2026-12-11", "date_to": "2026-12-11"}, "drive:lake"),
                ({"date_to": "2026-12-10"}, blue),
            ]:
                result = await client.call_tool("search_photos", {"query": "湖", "top": 1, **filters})
                assert [row["id"] for row in result.structured_content["photos"]] == [expected]
            result = await client.call_tool("search_photos", {"query": "湖", "date_from": "2026-02-30"})
            assert result.is_error and "YYYY-MM-DD" in result.content[0].text
            result = await client.call_tool("similar_photos", {"photo_id": blue, "model": "local"})
            assert {row["id"] for row in result.structured_content["photos"]} == {red, "drive:lake", "photos:lake"}
            result = await client.call_tool("similar_photos", {"photo_id": "photos:pending"})
            assert result.is_error and "選び直し待ち" in result.content[0].text
            assert len(loads) == 4 and all(encoder is loads[0] for encoder in loads)

    asyncio.run(run())


def test_view_gate_and_thumbnail_size(indexed, monkeypatch):
    app, _, blue = indexed
    local = PhotoApp(app.config, app.work_dir, read_only=True)

    async def run():
        def no_restore(*args, **kwargs):
            pytest.fail("表示が無効なら索引を開かない")

        with monkeypatch.context() as patch:
            patch.setattr(local, "restore", no_restore)
            async with Client(create_server(local)) as client:
                result = await client.call_tool("view_photos", {"photo_ids": [blue]})
                assert [part.type for part in result.content] == ["text"]
                assert "mcp_allow_view = true" in result.content[0].text and "AI" in result.content[0].text

        local.config = replace(app.config, mcp_allow_view=True)
        async with Client(create_server(local)) as client:
            result = await client.call_tool("view_photos", {"photo_ids": [blue] * 8})
            images = [part for part in result.content if part.type == "image"]
            assert len(images) == 8 and images[0].mime_type == "image/jpeg"
            with Image.open(BytesIO(b64decode(images[0].data))) as image:
                assert image.size == (512, 384)
            result = await client.call_tool("view_photos", {"photo_ids": [blue] * 9})
            assert result.is_error and all(part.type == "text" for part in result.content)
            result = await client.call_tool("view_photos", {"photo_ids": ["photos:pending"]})
            assert "縮小版がありません" in result.content[0].text

    asyncio.run(run())


def test_export_rules(indexed, tmp_path):
    app, red, blue = indexed
    local = PhotoApp(replace(app.config, mcp_export_max_items=2), app.work_dir, read_only=True)

    async def run():
        async with Client(create_server(local)) as client:
            for name in ("../outside", str(tmp_path / "outside"), r"C:\outside"):
                result = await client.call_tool("export_photos", {"photo_ids": [red], "name": name})
                assert result.is_error and str(tmp_path) not in result.model_dump_json()
            result = await client.call_tool("export_photos", {"photo_ids": [red, blue, red], "name": "too-many"})
            assert result.is_error and "2 枚" in result.content[0].text
            assert not Path(local.config.export_dir).exists()

            outside = tmp_path / "outside"
            outside.mkdir()
            output = Path(local.config.export_dir)
            output.mkdir()
            (output / "linked").symlink_to(outside, target_is_directory=True)
            result = await client.call_tool("export_photos", {"photo_ids": [red], "name": "linked"})
            assert result.is_error and str(outside) not in result.model_dump_json()
            assert not list(outside.iterdir())
            result = await client.call_tool("export_photos", {
                "photo_ids": [red, "drive:missing"], "name": "album", "size": "thumb", "naming": "date",
            })
            data = result.structured_content
            assert Path(data["folder"]).parent == output and data["count"] == 1
            assert (Path(data["folder"]) / "20261212-100000-0001.jpg").is_file()
            assert data["skipped"] == [{"id": "drive:missing", "reason": "索引に写真がありません"}]

        local.config = replace(local.config, export_max_bytes=1)
        async with Client(create_server(local)) as client:
            result = await client.call_tool("export_photos", {"photo_ids": [red], "name": "bytes"})
            assert result.is_error and "1 バイト" in result.content[0].text
            assert not (output / "bytes").exists()

    asyncio.run(run())


def test_serve_delegation_and_processing_guards(indexed, monkeypatch):
    app, red, blue = indexed
    local = PhotoApp(replace(app.config, mcp_allow_view=True), app.work_dir, read_only=True)
    http = SimpleNamespace(app=app, work_dir=app.work_dir, server_port=8240, top=4)
    requests = []

    class MemoryConnection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8240)

        def request(self, method, url, headers, body=None):
            if "X-Photosearch-Challenge" not in headers:
                assert headers["Authorization"] == "Bearer " + http.api_token
                requests.append(url.split("?")[0])
            fields = {key: value for key, value in headers.items() if key != "Content-Type"}
            self.answer = call(http, url, json.loads(body) if method == "POST" else None, **fields)

        def getresponse(self):
            status, headers, data = self.answer
            return SimpleNamespace(status=status, read=lambda: data, getheader=headers.get)

        def close(self):
            pass

    monkeypatch.setattr(query, "HTTPConnection", MemoryConnection)

    def no_restore(*args, **kwargs):
        pytest.fail("同じ作業フォルダの serve に委譲する必要があります")

    monkeypatch.setattr(local, "restore", no_restore)

    async def run():
        async with Client(create_server(local)) as client:
            result = await client.call_tool("search_photos", {"query": "湖", "top": 1, "source": "drive"})
            assert [row["id"] for row in result.structured_content["photos"]] == ["drive:lake"]
            result = await client.call_tool("similar_photos", {"photo_id": blue})
            assert len(result.structured_content["photos"]) == 3
            app.progress = (0, 4)
            result = await client.call_tool("index_status")
            assert result.structured_content["updating"] and result.structured_content["count"] == 4
            result = await client.call_tool("view_photos", {"photo_ids": [blue]})
            assert [part.type for part in result.content] == ["text"] and "mcp_allow_view" in result.content[0].text
            app.config = replace(app.config, mcp_allow_view=True, mcp_export_max_items=1, export_max_bytes=1)
            result = await client.call_tool("view_photos", {"photo_ids": [blue]})
            assert result.content[-1].type == "image"
            result = await client.call_tool("export_photos", {"photo_ids": [red, blue], "name": "two"})
            assert result.is_error and "1 枚" in result.content[0].text
            result = await client.call_tool("export_photos", {"photo_ids": [red], "name": "bytes"})
            assert result.is_error and "1 バイト" in result.content[0].text
            app.config = replace(app.config, export_max_bytes=10_000)
            result = await client.call_tool("export_photos", {"photo_ids": [red], "name": "serve"})
            assert result.structured_content["count"] == 1
            other = app.work_dir.parent / "other"
            app.config = replace(app.config, export_dir=str(other))
            result = await client.call_tool("export_photos", {"photo_ids": [red], "name": "different"})
            assert result.is_error and "export_dir が一致しません" in result.content[0].text
            assert not other.exists()

    with server_identity(http):
        origin = {"Origin": "http://127.0.0.1:8240"}
        assert call(http, "/api/mcp/view", {"ids": [blue]}, **origin)[0] == 403
        assert call(http, "/api/export/mcp", {"ids": [red]}, **origin)[0] == 403
        asyncio.run(run())
        assert requests == ["/api/search", "/api/similar", "/api/status", "/api/mcp/view", "/api/mcp/view",
                            "/api/export/mcp", "/api/export/mcp", "/api/export/mcp", "/api/export/mcp"]


def test_init_uses_mcp_defaults(tmp_path):
    path = tmp_path / "config.toml"
    main(["init", "--config", str(path), "--work-dir", str(tmp_path / "work")])
    original = path.read_text()
    assert "mcp_allow_view = false" in original and "mcp_export_max_items = 200" in original
    for old, invalid in (("mcp_allow_view = false", 'mcp_allow_view = "yes"'),
                         ("mcp_export_max_items = 200", "mcp_export_max_items = 0")):
        path.write_text(original.replace(old, invalid))
        with pytest.raises(ValueError, match=old.split()[0]):
            load_config(path)


def test_stdio_cli(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(f"work_dir = {json.dumps(str(tmp_path / 'work'))}\n")

    async def run():
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "photosearch", "mcp", "--config", str(path),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )

        async def send(method, params, request_id=None):
            message = {"jsonrpc": "2.0", "method": method, "params": params}
            if request_id is not None:
                message["id"] = request_id
            process.stdin.write(json.dumps(message).encode() + b"\n")
            await process.stdin.drain()
            if request_id is not None:
                response = json.loads(await asyncio.wait_for(process.stdout.readline(), 10))
                assert response["id"] == request_id
                return response["result"]

        try:
            info = await send("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                             "clientInfo": {"name": "test", "version": "1"}}, 1)
            assert info["serverInfo"]["name"] == "photosearch"
            await send("notifications/initialized", {})
            tools = await send("tools/list", {}, 2)
            assert len(tools["tools"]) == 5
            result = await send("tools/call", {"name": "index_status", "arguments": {}}, 3)
            assert result["structuredContent"]["count"] == 0
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 10)
            except TimeoutError:
                process.kill()
                await process.wait()
                raise
        assert process.returncode == 0

    asyncio.run(run())
