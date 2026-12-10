"""Local HTTP search, uploads and evaluation."""

import argparse
from base64 import b64encode
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import date, datetime, timedelta, timezone
import hashlib
import hmac
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import signal
import stat
from tempfile import NamedTemporaryFile
from threading import Lock, current_thread, main_thread
from time import monotonic, time
from uuid import uuid4

from PIL import Image

from photosearch.lock import file_lock
from photosearch.export import Export, ExportBusy, ExportRequest, absolute_path, export_lock
from photosearch.index import validate_work_dir
from photosearch.paths import LinkedPathError, THUMB_NAME, replace_text, require_unlinked, thumbnail_path
from photosearch.sources import IMAGE_FORMATS, open_image
from urllib.parse import parse_qs, quote, urlsplit

from photosearch.search import DEVICES, MODELS, WORK_DIR, open_indexes, photo_id, positive_int, read_jsonl
from photosearch.query import instance_proof, load_labels, query_response, valid_query

SESSION_SECONDS = 30 * 24 * 60 * 60
TICKET_SECONDS = 300
ZIP_DOWNLOAD = "/api/export.zip/download"
SOURCE_POSTS = {"/api/sources/folders", "/api/sources/folders/remove", "/api/sources/drive/login"}


class ZipTickets:
    def __init__(self):
        self.pending = {}
        self.lock = Lock()

    def issue(self, origin, request):
        with self.lock:
            now = monotonic()
            self.pending = {key: entry for key, entry in self.pending.items() if entry[0] > now}
            if len(self.pending) >= 32:
                raise ExportBusy("有効な ZIP ダウンロード URL が多すぎます")
            token = secrets.token_urlsafe(32)
            self.pending[token] = (now + TICKET_SECONDS, origin, request)
        expires = datetime.now(timezone.utc) + timedelta(seconds=TICKET_SECONDS)
        return {"download_url": ZIP_DOWNLOAD + "?ticket=" + token, "expires_at": expires.isoformat()}

    def redeem(self, token, origin):
        with self.lock:
            entry = self.pending.get(token)
            if entry is None or entry[1] != origin:
                return None
            deadline, _, request = self.pending.pop(token)
            return request if deadline > monotonic() else None


class LanSessions:
    def __init__(self, work_dir, passphrase):
        self.path = work_dir / "lan-sessions.json"
        self.lock_path = work_dir / ".lan-sessions.lock"
        self.passphrase = passphrase

    def read(self, passphrase):
        generation = hashlib.sha256(passphrase.encode()).hexdigest()
        try:
            saved = json.loads(require_unlinked(self.path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return generation, {}
        if not isinstance(saved, dict):
            raise ValueError("セッションファイルの形式が不正です")
        if saved.get("generation") != generation:
            return generation, {}
        sessions = saved.get("sessions")
        if not isinstance(sessions, dict) or any(type(expiry) not in (int, float) for expiry in sessions.values()):
            raise ValueError("セッションファイルの形式が不正です")
        return generation, sessions

    def issue(self, key):
        if not hmac.compare_digest(key.encode(), self.passphrase().encode()):
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_path):
            passphrase = self.passphrase()
            if not passphrase or not hmac.compare_digest(key.encode(), passphrase.encode()):
                return None
            generation, stored = self.read(passphrase)
            now = time()
            sessions = {token: expiry for token, expiry in stored.items() if expiry > now}
            token = secrets.token_urlsafe(32)
            sessions[token] = now + SESSION_SECONDS
            replace_text(self.path, json.dumps({"generation": generation, "sessions": sessions}))
            return token

    def accepts(self, token):
        passphrase = self.passphrase()
        if not passphrase:
            return False
        _, sessions = self.read(passphrase)
        expiry = sessions.get(token)
        return expiry is not None and expiry > time()


def save_labels(work_dir, labels):
    lines = [
        json.dumps({"query": query, "paths": sorted(paths)}, ensure_ascii=True)
        for query, paths in sorted(labels.items()) if paths
    ]
    replace_text(work_dir / "labels.jsonl", "".join(line + "\n" for line in lines))


def load_queries(work_dir):
    try:
        lines = (work_dir / "queries.txt").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return list(dict.fromkeys(line.strip() for line in lines if line.strip()))


def read_thumbnail(work_dir, name):
    if not THUMB_NAME.fullmatch(name):
        raise FileNotFoundError(name)
    if os.name == "nt":
        folder = work_dir / "thumbs"
        path = folder / name
        for candidate in (folder, path):
            if candidate.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise FileNotFoundError(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        return path.read_bytes()
    directory = os.open(work_dir / "thumbs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise FileNotFoundError(name)
            return stream.read()
    finally:
        os.close(directory)


MCP_VIEW_DISABLED = "設定で mcp_allow_view = true にすると使えます。画像が AI に送られます。"
MCP_VIEW_LIMIT = 8


def mcp_thumbnails(config, work_dir, engines, ids):
    if not config.mcp_allow_view:
        return {"message": MCP_VIEW_DISABLED}
    if not isinstance(ids, list) or not 1 <= len(ids) <= MCP_VIEW_LIMIT or any(
        not isinstance(key, str) or not key for key in ids
    ):
        raise ValueError(f"写真 ID を 1〜{MCP_VIEW_LIMIT} 件指定してください")
    wanted = set(ids)
    names = {}
    for engine in engines.values():
        for row in engine.index.rows:
            key = photo_id(row["path"])
            if key in wanted and key not in names:
                path = thumbnail_path(work_dir, row.get("thumbnail"))
                if path is not None:
                    names[key] = path.name
        if len(names) == len(wanted):
            break
    images = {}
    for key, name in names.items():
        try:
            data = read_thumbnail(work_dir, name)
            with Image.open(BytesIO(data), formats=["JPEG"]) as image:
                if max(image.size) > 512:
                    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    with BytesIO() as output:
                        image.save(output, "JPEG", quality=90)
                        data = output.getvalue()
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        images[key] = b64encode(data).decode("ascii")
    return {"images": [images.get(key) for key in ids]}


class PhotoServer(ThreadingHTTPServer):
    def __init__(self, work_dir, engines, port=8240, top=20, *, app=None, lan_ip=None):
        self.work_dir = work_dir.expanduser().resolve()
        self.engines = engines
        self.top = top
        self.max_top = app.config.search_max_top if app else top
        self.app = app
        self.lan_ip = lan_ip
        self.write_lock = Lock()
        self.zip_tickets = ZipTickets()
        self.check_origin = True
        if lan_ip and not (app and app.config.passphrase):
            raise ValueError("LAN で使うには合言葉が必要です")
        super().__init__(("0.0.0.0" if lan_ip else "127.0.0.1", port), PhotoHandler)

    def get_request(self):
        request, address = super().get_request()
        request.settimeout(30)
        return request, address


@contextmanager
def server_identity(server):
    work_dir = server.work_dir
    with file_lock(work_dir / ".serve.lock", blocking=False) as acquired:
        if not acquired:
            raise ValueError("この作業フォルダで serve が起動済みです")
        state = require_unlinked(work_dir / "serve.json")
        secret = require_unlinked(work_dir / "api-token")
        server.api_token = secrets.token_urlsafe(32)

        def stop_on_signal(signum, frame):
            raise KeyboardInterrupt

        previous_handler = None
        if current_thread() is main_thread():
            previous_handler = signal.signal(signal.SIGTERM, stop_on_signal)
        try:
            replace_text(secret, server.api_token + "\n", private=True)
            replace_text(state, json.dumps({"port": server.server_port, "pid": os.getpid(),
                                            "started_at": datetime.now(timezone.utc).isoformat()}) + "\n")
            yield
        finally:
            state.unlink(missing_ok=True)
            secret.unlink(missing_ok=True)
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)


class UploadPixelsExceeded(ValueError):
    pass


def save_upload(root, stream, length, max_pixels, decode_lock):
    require_unlinked(root)
    folder = require_unlinked(root / date.today().isoformat())
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            remaining = length
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("写真を最後まで受信できませんでした")
                temporary.write(chunk)
                remaining -= len(chunk)
            temporary.close()
            with decode_lock, open_image(staged) as image:
                if image.width * image.height > max_pixels:
                    raise UploadPixelsExceeded
                image.load()
                suffix = IMAGE_FORMATS[image.format]
            require_unlinked(root)
            require_unlinked(folder)
            destination = folder / (uuid4().hex + suffix)
            staged.replace(destination)
            return destination
        finally:
            temporary.close()
            staged.unlink(missing_ok=True)


class PhotoHandler(BaseHTTPRequestHandler):
    @property
    def app(self):
        return getattr(self.server, "app", None)

    def log_request(self, code="-", size="-"):
        # The query may contain a passphrase or a ZIP ticket.
        self.log_message("%s %s %s", self.command, self.path.partition("?")[0], code)

    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, data, status=HTTPStatus.OK):
        self.respond(status, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"))

    def authorized(self):
        self.has_api_token = False
        host = self.headers.get("Host")
        port = self.server.server_port
        local = f"127.0.0.1:{port}"
        lan_ip = getattr(self.server, "lan_ip", None)
        allowed = {local}
        if lan_ip:
            allowed.add(f"{lan_ip}:{port}")
        if port == 80:
            allowed.update(entry.removesuffix(":80") for entry in tuple(allowed))
        if host not in allowed or len(self.headers.get_all("Host", [])) != 1:
            self.json_response({"error": "起動時に表示されたアドレスを開いてください"}, HTTPStatus.FORBIDDEN)
            return False
        local_peer = self.client_address[0] == "127.0.0.1"
        url = urlsplit(self.path)
        token = getattr(self.server, "api_token", None)
        authorization = self.headers.get_all("Authorization", [])
        if local_peer and token and authorization and url.path.startswith("/api/"):
            expected = f"Bearer {token}".encode("ascii")
            if len(authorization) != 1 or not hmac.compare_digest(authorization[0].encode("utf-8"), expected):
                self.json_response({"error": "ローカル API の鍵が一致しません"}, HTTPStatus.UNAUTHORIZED)
                return False
            self.has_api_token = True
        keyed = self.has_api_token and url.path != ZIP_DOWNLOAD
        if not keyed and not self.local_request():
            if lan_ip:
                try:
                    result = self.lan_authorized(url)
                    if result is not False:
                        return self.origin_allowed() if result else False
                except (OSError, ValueError):
                    self.json_response({"error": "LAN 認証の設定またはセッションを読み書きできません"},
                                       HTTPStatus.INTERNAL_SERVER_ERROR)
                    return False
            self.deny_session(lan_ip, url)
            return False
        return self.origin_allowed()

    def origin_allowed(self):
        if (self.command == "POST" and (self.app or getattr(self.server, "check_origin", False))
                and not self.has_api_token and self.headers.get_all("Origin") != [f'http://{self.headers["Host"]}']):
            self.json_response({"error": "検索画面から送信してください"}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def local_request(self):
        return self.client_address[0] == "127.0.0.1" and self.headers["Host"].split(":")[0] == "127.0.0.1"

    def download_origin(self):
        origin = f'http://{self.headers["Host"]}'
        origins = self.headers.get_all("Origin", [])
        sites = self.headers.get_all("Sec-Fetch-Site", [])
        referrers = self.headers.get_all("Referer", [])
        # HTTP on a LAN may omit Fetch Metadata. The download link opts into a same-origin Referer.
        if ((origins and origins != [origin]) or (sites and sites != ["same-origin"])
                or (referrers and (len(referrers) != 1 or not referrers[0].startswith(origin + "/")))):
            return None
        return origin if origins or sites or referrers else None

    def deny_session(self, lan_ip, url):
        if lan_ip and self.command == "GET" and url.path == "/":
            self.respond(HTTPStatus.UNAUTHORIZED, "text/html; charset=utf-8", WEB.joinpath("login.html").read_bytes())
        else:
            self.json_response({"error": "合言葉付きのURLで開いてください"}, HTTPStatus.UNAUTHORIZED)

    def lan_authorized(self, url):
        if self.command == "GET" and url.path == "/":
            params = parse_qs(url.query)
            key = params.get("key", [""])[0]
            token = self.app.sessions.issue(key) if key else None
            if token:
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Location", "/?eval=1" if params.get("eval") == ["1"] else "/")
                self.send_header(
                    "Set-Cookie",
                    f"photosearch_session={token}; Path=/; Max-Age={SESSION_SECONDS}; HttpOnly; SameSite=Strict",
                )
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except CookieError:
            return False
        session = cookie.get("photosearch_session")
        return bool(session and self.app.sessions.accepts(session.value))

    def upload(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > self.app.config.upload_max_mb * 1_000_000:
            self.json_response({"error": "写真が大きすぎます"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        if length < 1:
            self.json_response({"error": "写真を1枚指定してください"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            path = save_upload(self.app.uploads, self.rfile, length, self.app.config.upload_max_pixels,
                               self.app.upload_decode_lock)
        except (UploadPixelsExceeded, Image.DecompressionBombError):
            self.json_response({"error": "写真の画素数が上限を超えています"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        except LinkedPathError:
            self.json_response({"error": "送信先のフォルダにリンクは使えません"}, HTTPStatus.BAD_REQUEST)
            return
        except (OSError, ValueError, SyntaxError):
            self.json_response({"error": "JPEG・HEIC/HEIF・PNG・WebP の写真を読み込めませんでした"}, HTTPStatus.BAD_REQUEST)
            return
        self.app.wake.set()
        self.json_response({"name": path.name}, HTTPStatus.CREATED)

    def do_GET(self):
        if not self.authorized():
            return
        url = urlsplit(self.path)
        work_dir = self.server.work_dir
        engines = self.app.engines if self.app else self.server.engines
        params = parse_qs(url.query, keep_blank_values=True)
        try:
            if url.path == "/":
                evaluation = not self.app or self.app.config.evaluation or params.get("eval") == ["1"]
                page = WEB.joinpath("index.html").read_text(encoding="utf-8").replace("__DOWNLOAD_HINT__", DOWNLOAD_HINT).replace("__BODY_FLAGS__", f'data-eval="{int(evaluation)}" data-app="{int(bool(self.app))}"')
                picker = WEB.joinpath("picker.html").read_text(encoding="utf-8") if self.app and self.app.config.photos_enabled else ""
                page = page.replace("__PICKER_CONTROLS__", picker)
                self.respond(HTTPStatus.OK, "text/html; charset=utf-8", page.encode("utf-8"))
            elif url.path == "/app.js":
                self.respond(HTTPStatus.OK, "text/javascript; charset=utf-8", WEB.joinpath("app.js").read_bytes())
            elif url.path == "/manifest.webmanifest":
                self.respond(HTTPStatus.OK, "application/manifest+json", WEB.joinpath("manifest.webmanifest").read_bytes())
            elif url.path == "/icon.svg":
                self.respond(HTTPStatus.OK, "image/svg+xml", WEB.joinpath("icon.svg").read_bytes())
            elif url.path == "/api/status" and self.app:
                challenge = self.headers.get("X-Photosearch-Challenge", "")
                token = getattr(self.server, "api_token", None)
                if token and self.client_address[0] == "127.0.0.1" and re.fullmatch(r"[0-9a-f]{64}", challenge):
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("X-Photosearch-Proof", instance_proof(token, challenge))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                count = len({row["path"] for engine in engines.values() for row in engine.index.rows})
                data = {"count": count, "progress": self.app.progress, "error": self.app.error,
                        "search_max_top": self.app.config.search_max_top,
                        "default_model": self.app.config.search_model,
                        "models": self.app.statuses(engines)}
                if self.app.config.photos_enabled:
                    data["picker"] = self.app.picker_status
                self.json_response(data)
            elif url.path == "/api/sources" and self.app:
                self.json_response(self.app.source_status(local=self.local_request()))
            elif url.path == ZIP_DOWNLOAD and self.app:
                self.download_ticket(params)
            elif url.path == "/api/queries":
                self.json_response(load_queries(work_dir))
            elif url.path in ("/api/search", "/api/similar"):
                action = url.path.removeprefix("/api/")
                values = {key: value[0] for key, value in params.items()}
                roots = self.app.roots if self.app else ()
                snapshot = self.app.search_snapshot() if self.app else nullcontext(engines)
                with snapshot as search_engines:
                    default_model = self.app.config.search_model if self.app else next(iter(search_engines), "")
                    self.json_response(query_response(
                        action, values, search_engines, work_dir, roots, default_model,
                        getattr(self.server, "max_top", self.server.top), all_models=True,
                    ))
            elif url.path.startswith("/thumbs/"):
                try:
                    body = read_thumbnail(work_dir, url.path.removeprefix("/thumbs/"))
                except OSError:
                    self.json_response({"error": "縮小版がありません"}, HTTPStatus.NOT_FOUND)
                else:
                    self.respond(HTTPStatus.OK, "image/jpeg", body)
            else:
                self.json_response({"error": "ページがありません"}, HTTPStatus.NOT_FOUND)
        except ValueError as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self):
        if not self.authorized():
            return
        if self.path == "/api/upload" and self.app:
            self.upload()
            return
        if self.path in SOURCE_POSTS and self.app:
            if self.path == "/api/sources/drive/login":
                allowed = self.local_request() and self.headers.get_all("Origin") == [f'http://{self.headers["Host"]}']
            else:
                allowed = self.local_request() or self.has_api_token
            if not allowed:
                self.json_response({"error": "この操作は PC の検索画面から実行してください"}, HTTPStatus.FORBIDDEN)
                return
        work_dir = self.server.work_dir
        try:
            length = int(self.headers.get("Content-Length", "0"))
            export_route = self.path in ("/api/export", "/api/export.zip", "/api/export.zip/ticket",
                                         "/api/export/cli-folder", "/api/export/mcp")
            max_length = 8 * 1024 * 1024 if self.app and export_route else 65536
            if self.headers.get_content_type() != "application/json" or not 0 < length <= max_length:
                raise ValueError("JSONのリクエストが必要です")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("JSONオブジェクトが必要です")
            if self.app and self.path in ("/api/mcp/view", "/api/export/mcp") and not self.has_api_token:
                self.json_response({"error": "ローカル API の鍵が必要です"}, HTTPStatus.FORBIDDEN)
                return
            if self.app and self.path == "/api/mcp/view":
                with self.app.search_snapshot() as engines:
                    self.json_response(mcp_thumbnails(self.app.config, work_dir, engines, data.get("ids")))
                return
            if self.app and export_route:
                self.post_export(data)
                return
            if self.app and self.path in SOURCE_POSTS:
                self.post_source(data)
                return
            if self.app and self.path in ("/api/photos/pick", "/api/photos/remove"):
                self.post_photos(data)
                return
            query = valid_query(data.get("query"))
            with getattr(self.server, "write_lock", nullcontext()):
                if self.path == "/api/labels":
                    name, selected = data.get("id", data.get("path")), data.get("selected")
                    engines = self.app.engines if self.app else self.server.engines
                    path = next((row["path"] for engine in engines.values() for row in engine.index.rows
                                 if name in (row["path"], photo_id(row["path"]))), None)
                    if path is None or not isinstance(selected, bool):
                        raise ValueError("索引にある写真と選択状態を指定してください")
                    labels = load_labels(work_dir)
                    paths = labels.setdefault(query, set())
                    if selected:
                        paths.add(path)
                    else:
                        paths.difference_update({path, photo_id(path)})
                    save_labels(work_dir, labels)
                    self.json_response(sorted({photo_id(path) for path in paths}))
                    return
                if self.path == "/api/queries":
                    queries = load_queries(work_dir)
                    if query not in queries:
                        queries.append(query)
                        replace_text(work_dir / "queries.txt", "".join(line + "\n" for line in queries))
                    self.json_response(queries)
                    return
            self.json_response({"error": "ページがありません"}, HTTPStatus.NOT_FOUND)
        except ValueError as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def post_export(self, data):
        dest = None
        max_items = self.app.config.export_max_items
        max_bytes = None
        if self.path == "/api/export/cli-folder":
            if not self.has_api_token:
                self.json_response({"error": "端末からの書き出しにはローカル API の鍵が必要です"},
                                   HTTPStatus.FORBIDDEN)
                return
            dest = data.get("dest")
            if not isinstance(dest, str) or not Path(dest).is_absolute():
                raise ValueError("dest に端末で指定した絶対パスが必要です")
        elif "dest" in data:
            raise ValueError("この API では書き出し先のパスを指定できません")
        if self.path == "/api/export/mcp":
            max_items = min(max_items, self.app.config.mcp_export_max_items)
            if data.get("export_dir") != str(absolute_path(self.app.config.export_dir)):
                raise ValueError("MCP と serve の export_dir が一致しません")
            max_bytes = data.get("max_bytes")
            if type(max_bytes) is not int or max_bytes < 1:
                raise ValueError("書き出しの容量上限が正しくありません")
        try:
            request = ExportRequest.parse(data, max_items)
            if self.path == "/api/export.zip/ticket":
                origin = f'http://{self.headers["Host"]}'
                self.json_response(self.server.zip_tickets.issue(origin, request))
            else:
                self.export_response(request, zip_download=self.path == "/api/export.zip", dest=dest, max_bytes=max_bytes)
        except ExportBusy as error:
            self.json_response({"error": str(error)}, HTTPStatus.CONFLICT)
        except (OSError, RuntimeError, ValueError) as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def download_ticket(self, params):
        origin = self.download_origin()
        if not origin:
            self.json_response({"error": "検索画面からダウンロードしてください"}, HTTPStatus.FORBIDDEN)
            return
        tokens = params.get("ticket", [])
        request = self.server.zip_tickets.redeem(tokens[0], origin) if len(tokens) == 1 else None
        if request is None:
            self.json_response({"error": "ダウンロード URL の有効期限が切れたか、使用済みです"}, HTTPStatus.GONE)
            return
        try:
            self.export_response(request, zip_download=True)
        except ExportBusy as error:
            self.json_response({"error": str(error)}, HTTPStatus.CONFLICT)
        except (OSError, RuntimeError, ValueError) as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def export_response(self, request, *, zip_download, dest=None, max_bytes=None):
        with export_lock(self.app.work_dir), self.app.search_snapshot() as engines:
            export = Export(self.app, engines, request, max_bytes=max_bytes)
            if zip_download:
                self.send_zip(export)
            else:
                self.json_response(export.folder(dest))

    def post_source(self, data):
        try:
            if self.path == "/api/sources/folders":
                identity = self.app.add_folder(data.get("path"))
                self.json_response({"id": identity, "reindex_pending": True}, HTTPStatus.CREATED)
            elif self.path == "/api/sources/folders/remove":
                identity = data.get("id")
                self.app.remove_folder(identity)
                self.json_response({"removed": identity})
            else:
                self.json_response({"authorization_url": self.app.start_drive_login()})
        except (OSError, RuntimeError):
            self.json_response({"error": "設定または索引を更新できませんでした"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def send_zip(self, export):
        started = False

        def send(data):
            nonlocal started
            if not started:
                started = True
                self.close_connection = True
                self.protocol_version = "HTTP/1.1"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", "attachment; filename=photos.zip; filename*=UTF-8''" +
                                 quote(export.request.name + ".zip", safe=""))
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")

        try:
            export.zip(send)
            self.wfile.write(b"0\r\n\r\n")
        except Exception as error:
            if not started:
                raise ValueError(str(error) or "ZIP を書き出せません") from error
            # Without the terminating chunk, the client observes an incomplete transfer.
            self.log_error("ZIP の書き出しを中断しました (%s)", type(error).__name__)

    def post_photos(self, data):
        try:
            if self.path == "/api/photos/pick":
                if self.app.config.photos_enabled:
                    self.json_response({"pickerUri": self.app.start_picker()}, HTTPStatus.CREATED)
                else:
                    self.json_response({"error": "ページがありません"}, HTTPStatus.NOT_FOUND)
                return
            name = data.get("id")
            if not isinstance(name, str) or not name.startswith("photos:") or name == "photos:":
                raise ValueError("Google フォトの写真 ID を指定してください")
            self.json_response({"removed": self.app.remove_picker({name.removeprefix("photos:")})})
        except (OSError, RuntimeError, ValueError) as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)


# Serve only named resources from the package.
WEB = files("photosearch").joinpath("web")
DOWNLOAD_HINT = "モデルが手元にない場合、初回の起動時に --download-model を指定して取得できます。"


def main():
    parser = argparse.ArgumentParser(description="写真検索と正解選びの画面を起動")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--port", type=positive_int, default=8240)
    parser.add_argument("--top", type=positive_int, default=20)
    args = parser.parse_args()
    work_dir = validate_work_dir(args.work_dir)
    if not work_dir.is_dir():
        parser.error("index で索引を先に作ってください")
    with ExitStack() as lease:
        with file_lock(work_dir / ".index-writer.lock"):
            if not lease.enter_context(file_lock(work_dir / ".snapshots.lock", shared=True, blocking=False)):
                parser.error("別のサーバーがこの作業フォルダを使用中です")
            engines = open_indexes(work_dir, MODELS, args.device)
        if not engines:
            parser.error("index で索引を先に作ってください")
        with PhotoServer(work_dir, engines, args.port, args.top) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
