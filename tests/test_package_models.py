"""Offline integration checks for the package and its public photo IDs."""

from dataclasses import replace
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from threading import Event, Thread
from types import SimpleNamespace
from urllib.parse import urlencode

from PIL import Image
import pytest

from eval.compare_figure import load_blur
from eval.measure import evaluate
from photosearch import models, query
from photosearch.cli import PhotoApp, main
from photosearch.config import Config, load_config, save_config
from photosearch.index import save_index
from photosearch.search import load_index, photo_id
from photosearch.server import PhotoHandler, server_identity
from photosearch.sources import PhotoImage
from photosearch.storage import active_folder, model_folder
from test_photo_search import MemoryRequest


class LocalEncoder:
    def encode_images(self, images):
        return [[red + 1, blue + 1] for red, _, blue in (image.getpixel((0, 0)) for image in images)]

    def encode_texts(self, texts):
        return [[1, 255] for _ in texts]


def make_encoder():
    return LocalEncoder()


def local_model(revision="one"):
    return {"kind": "python", "factory": f"{__name__}:make_encoder", "revision": revision}


@pytest.fixture
def collection(tmp_path):
    root = tmp_path / "photos"
    album = root / "album"
    album.mkdir(parents=True)
    red, blue = root / "red.jpg", album / "blue.jpg"
    Image.new("RGB", (45, 60), "red").save(red)
    Image.new("RGB", (45, 60), "blue").save(blue)
    work = tmp_path / "work"
    config = Config(str(work), (str(root),), default_model="local",
                    enabled_models=("local",), models={"local": local_model()})
    return work, red, blue, config


def test_registry_and_model_checks(collection, tmp_path, monkeypatch, capsys):
    work, _, _, config = collection
    config = replace(config, models=config.models | {
        "external": {"repo": "example/model", "query_prompt": "query: "},
    })
    path = tmp_path / "config.toml"
    save_config(path, config, create=True)
    assert load_config(path) == config
    assert "clipstral" in models.model_registry(config) and "gemma" in models.model_registry(config)
    assert models.MODELS["clipstral"].trust_remote_code is True
    assert models.MODELS["gemma"].query_prompt_name == "SearchQuery"
    assert models.model_registry(config)["external"].trust_remote_code is False
    main(["--config", str(path), "models", "check", "local"])
    assert "次元 2" in capsys.readouterr().out

    seen = []

    def snapshot(repo, revision, local_files_only):
        seen.append((repo, revision, local_files_only))
        return str(tmp_path / "resolved-commit")

    class Transformer:
        def __init__(self, repo, **kwargs):
            seen.append((repo, kwargs))

        def get_embedding_dimension(self):
            return 3

        def encode(self, inputs, **kwargs):
            return [[1, 2, 3] for _ in inputs]

    (tmp_path / "resolved-commit").mkdir()
    (tmp_path / "resolved-commit" / "modules.json").write_text("[]")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Transformer))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32"))
    external = models.PhotoEncoder("external", "cpu", spec=models.model_registry(config)["external"])
    assert external.meta["dimension"] == 3
    assert external.meta["revision"] == "resolved-commit"
    assert seen[0] == ("example/model", None, True)
    assert seen[1][1]["trust_remote_code"] is False and seen[1][1]["local_files_only"] is True
    assert models.check_embeddings(external) == 3

    def no_cache(*args, **kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("offline cache miss")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_cache)
    with pytest.raises(RuntimeError, match="手元のキャッシュ"):
        models.PhotoEncoder("external", "cpu", spec=models.model_registry(config)["external"])
    assert not work.exists()


def call(server, url, data=None, *, client="127.0.0.1", host="127.0.0.1:8240", **headers):
    payload = json.dumps(data).encode() if data is not None else b""
    method = "POST" if data is not None else "GET"
    fields = {"Host": host, **headers}
    if data is not None:
        fields.update({"Content-Type": "application/json", "Content-Length": str(len(payload))})
    request = MemoryRequest(
        (f"{method} {url} HTTP/1.1\r\n" +
         "".join(f"{name}: {value}\r\n" for name, value in fields.items()) + "\r\n").encode() + payload
    )
    PhotoHandler(request, (client, 9999), server)
    headers, body = request.output.getvalue().split(b"\r\n\r\n", 1)
    values = dict(line.decode("latin-1").split(": ", 1) for line in headers.split(b"\r\n")[1:])
    return int(headers.split()[1]), values, body


def test_legacy_index_and_label_ids(collection, tmp_path):
    work, red, blue, config = collection
    legacy_config = replace(config, default_model="", enabled_models=None, models={})

    def local_factory(key, device, revision=None):
        return models.PhotoEncoder(key, device, revision=revision, spec=models.ModelSpec.parse(key, local_model()))

    app = PhotoApp(legacy_config, work, local_factory)
    app.update()
    location = work / "clipstral"
    index = load_index(work, "clipstral")
    for field in ("generation", "generation_settings", "embed_edge"):
        index.meta.pop(field)
    save_index(location, index.rows, index.embeddings, index.meta)
    (location / ".lock").unlink()
    label_file = work / "labels.jsonl"
    original_labels = json.dumps({"query": "海", "paths": [str(blue)]}) + "\n"
    label_file.write_text(original_labels)
    config_path = tmp_path / "legacy.toml"
    config_path.write_text('model = "gemma"\n')
    assert load_config(config_path).search_model == "gemma"

    app.restore()
    payload = query.query_response("search", {"q": "海"}, app.engines, work, app.roots, "clipstral", 20)
    hits = payload["results"]["clipstral"]
    assert hits[0]["id"] == photo_id(str(blue)) == payload["labels"][0]
    assert hits[0]["location"] == "photos/album/blue.jpg"
    assert str(tmp_path) not in json.dumps(payload)
    assert evaluate(app.engines, {"海": {str(blue)}})["clipstral"]["top1"] == 1
    (work / "blur.json").write_text(json.dumps({str(blue): [[0, 0, 1, 1]]}))
    assert load_blur(work)[str(blue)] == [[0, 0, 1, 1]]
    assert label_file.read_text() == original_labels
    assert not (location / ".lock").exists()
    server = SimpleNamespace(app=app, work_dir=work, server_port=8240, top=20)
    assert call(server, "/" + hits[0]["thumbnail"])[2].startswith(b"\xff\xd8")
    assert call(server, "/api/labels", {"query": "海", "id": photo_id(str(red)), "selected": True},
                Origin="http://127.0.0.1:8240")[0] == 200
    assert json.loads(label_file.read_text())["paths"] == sorted([str(red), str(blue)])


def test_generations_switch_and_prune_disabled_indexes(collection, monkeypatch, capsys):
    work, red, blue, config = collection
    with_picker = replace(config, photos_enabled=True)
    first = PhotoApp(with_picker, work)
    source = first.picker_source()
    record = {"id": "picked", "createTime": "2025-05-04T17:00:00Z", "filename": "pick.jpg",
              "mimeType": "image/jpeg", "width": 20, "height": 20, "addedAt": "2025-05-04"}
    source.selection = {"picked": (record, "local-fixture")}
    monkeypatch.setattr(source, "embedding_image", lambda *args: PhotoImage(Image.new("RGB", (20, 20), "blue")))
    first.update_picker_indexes(source, prune=lambda _: False)
    first.update()
    base = model_folder(work, "local")
    old = load_index(work, "local")
    before = old.meta["generation"]
    original_thumb = work / next(row["thumbnail"] for row in old.rows if row["path"] == str(blue))
    config2 = replace(with_picker, embed_edge=256, models={"local": local_model("two")})
    second = PhotoApp(config2, work)
    second.restore()
    assert second.engines["local"].index.meta["generation"] == before
    entered, release = Event(), Event()
    encode = LocalEncoder.encode_images
    failures = []

    def paused(self, images):
        if images[0].size != (32, 32):
            entered.set()
            assert release.wait(5)
        return encode(self, images)

    def update():
        try:
            second.update()
        except Exception as error:
            failures.append(error)

    with monkeypatch.context() as patch:
        patch.setattr(LocalEncoder, "encode_images", paused)
        thread = Thread(target=update)
        thread.start()
        try:
            assert entered.wait(5)
            assert active_folder(base) == base
            assert second.engines["local"].index.meta["revision"] == "one"
            assert str(blue) in {row["path"] for row in second.engines["local"].search("海")}
        finally:
            release.set()
            thread.join(5)
    assert not thread.is_alive() and not failures
    active = load_index(work, "local")
    assert active.meta["generation"] != before
    assert active.meta["revision"] == "two"
    assert active.meta["generation_settings"]["embed_edge"] == 256
    assert active_folder(base) == base / "generations" / active.meta["generation"]
    assert original_thumb.is_file()
    assert (base / "meta.json").is_file()
    assert second.statuses(second.engines)[-1]["reselect_pending"] == 1
    config_path = work.parent / "config.toml"
    save_config(config_path, config2, create=True)
    capsys.readouterr()
    main(["--config", str(config_path), "models", "list"])
    listed = capsys.readouterr().out
    assert f"local\tpython\t有効\t{active.meta['generation']}\t2 枚\t選び直し待ち 1 枚" in listed
    server = SimpleNamespace(app=second, work_dir=work, server_port=8240, top=20)
    assert json.loads(call(server, "/api/status")[2])["models"][-1]["reselect_pending"] == 1
    status, _, body = call(server, "/api/similar?id=photos:picked&model=local")
    assert status == 400 and "選び直し待ち" in json.loads(body)["error"]

    orphan = work / "thumbs" / ("0" * 64 + ".jpg")
    orphan.write_bytes(b"orphan")
    red.unlink()
    disabled = PhotoApp(replace(config2, enabled_models=()), work)
    disabled.update()
    assert not orphan.exists() and original_thumb.is_file()
    assert all(str(red) not in path.read_text() for path in base.rglob("index.jsonl"))
    # Removing a known folder and a Picker record also updates archived generations.
    removed_scope = PhotoApp(replace(config2, folders=(), enabled_models=()), work)
    assert removed_scope.remove_picker({"picked"}) == 1
    removed_scope.update()
    assert all(not path.read_text() for path in base.rglob("index.jsonl"))
    assert not original_thumb.exists()
    PhotoApp(replace(config2, folders=()), work).update()
    assert not load_index(work, "local").rows


def test_cli_and_http_use_the_same_response(collection, tmp_path, monkeypatch, capsys):
    work, _, blue, config = collection
    config = replace(config, lan=True, lan_ip="192.168.0.30", passphrase="test-passphrase",
                     models=config.models | {"second": local_model()}, enabled_models=("local", "second"))
    path = tmp_path / "config.toml"
    save_config(path, config, create=True)
    app = PhotoApp(config, work)
    app.update()
    server = SimpleNamespace(app=app, work_dir=work, server_port=8240, top=20, lan_ip=config.lan_ip)
    cli = ["--config", str(path)]
    search = ["search", "海", "--compare", "local,second", "--top", "1", "--json"]
    similar = ["similar", photo_id(str(blue)), "--json"]
    snapshots = {file: file.read_bytes() for file in work.rglob("*") if file.is_file()}
    capsys.readouterr()
    main(cli + search)
    offline_search = json.loads(capsys.readouterr().out)
    main(cli + similar)
    offline_similar = json.loads(capsys.readouterr().out)
    assert list(offline_search["results"]) == ["local", "second"]
    assert [row["location"] for row in offline_similar["results"]["local"]] == ["photos/red.jpg"]
    assert snapshots == {file: file.read_bytes() for file in work.rglob("*") if file.is_file()}

    class InMemoryConnection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8240)

        def request(self, method, url, headers):
            assert method == "GET"
            self.answer = call(server, url, **headers)

        def getresponse(self):
            status, fields, body = self.answer
            return SimpleNamespace(status=status, read=lambda: body, getheader=fields.get)

        def close(self):
            pass

    monkeypatch.setattr(query, "HTTPConnection", InMemoryConnection)

    def offline_forbidden(*args, **kwargs):
        pytest.fail("同じ作業フォルダの serve に委譲する必要があります")

    monkeypatch.setattr(PhotoApp, "restore", offline_forbidden)
    with server_identity(server):
        state = json.loads((work / "serve.json").read_text())
        assert state["port"] == 8240 and state["pid"] == os.getpid() and state["started_at"]
        assert stat.S_IMODE((work / "api-token").stat().st_mode) == 0o600
        auth = {"Authorization": "Bearer " + server.api_token}
        assert call(server, "/api/queries", {"query": "海"}, **auth)[0] == 200
        assert call(server, "/api/queries", {"query": "別の文"})[0] == 403
        assert call(server, "/api/status", Authorization="Bearer invalid")[0] == 401
        assert call(server, "/api/status", host="example.test", **auth)[0] == 403
        lan = {"host": "192.168.0.30:8240", "client": "192.168.0.31"}
        assert call(server, "/app.js", **lan, **auth)[0] == 401
        status, headers, _ = call(server, "/?key=test-passphrase", **lan)
        assert status == 303
        cookie = headers["Set-Cookie"].split(";")[0]
        assert call(server, "/app.js", **lan, Cookie=cookie)[0] == 200
        assert call(server, "/", **lan, Cookie=cookie)[2].count(b'src="/app.js"') == 1
        assert b"function mark" in call(server, "/app.js", **lan, Cookie=cookie)[2]
        for asset in ("/", "/app.js", "/manifest.webmanifest", "/icon.svg",
                      "/" + offline_search["results"]["local"][0]["thumbnail"]):
            assert call(server, asset, host="example.test")[0] == 403
            assert call(server, asset)[0] == 200
        main(cli + search)
        assert json.loads(capsys.readouterr().out) == offline_search
        main(cli + similar)
        assert json.loads(capsys.readouterr().out) == offline_similar
        status, _, body = call(server, "/api/similar?" + urlencode({"id": "folder:unknown"}))
        assert status == 400 and "埋め込みがありません" in json.loads(body)["error"]
    assert not (work / "serve.json").exists() and not (work / "api-token").exists()


COMMANDS = ["init", "index", "serve", "drive", "drive login", "drive logout", "photos",
            "photos login", "photos logout", "photos list", "photos pick", "photos remove",
            "passphrase", "models", "models list", "models check", "search", "similar"]


def test_all_command_help():
    executable = Path(sys.executable).with_name("photosearch.exe" if os.name == "nt" else "photosearch")
    entry = [str(executable)] if executable.is_file() else [sys.executable, "-m", "photosearch"]
    for command in ("", *COMMANDS):
        result = subprocess.run([*entry, *command.split(), "--help"], capture_output=True, check=True)
        assert b"usage:" in result.stdout
    for script in ("photosearch.py", "eval/measure.py", "eval/measure_resize.py", "eval/compare_figure.py"):
        result = subprocess.run([sys.executable, script, "--help"], capture_output=True, check=True)
        assert b"usage:" in result.stdout
