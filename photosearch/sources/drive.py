"""Google Drive inventory, desktop OAuth, and in-memory image retrieval."""

from collections import Counter, defaultdict, deque
from hashlib import md5, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore
from time import sleep
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
import webbrowser

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow, WSGITimeoutError
from oauthlib.oauth2 import OAuth2Error
from PIL import Image
from requests import RequestException

from photosearch.paths import in_checkout, protect_token, replace_text, require_unlinked
from photosearch.sources import Photo, PhotoImage, PhotoMissing, PhotoUnavailable, resized_image

SCOPE = "https://www.googleapis.com/auth/drive.readonly"
API = "https://www.googleapis.com/drive/v3"
FOLDER = "application/vnd.google-apps.folder"
FILE_ID = re.compile(r"[A-Za-z0-9_-]+")
FIELDS = ("id,name,size,mimeType,parents,trashed,md5Checksum,version,modifiedTime,createdTime,"
          "imageMediaMetadata(time),thumbnailLink,webViewLink")


POC = Path(__file__).resolve().parents[2]


def credential_path(path):
    path = Path(path).expanduser()
    if in_checkout(path.absolute()) or in_checkout(path.resolve()):
        raise ValueError("認証ファイルは PoC の外に置いてください")
    return require_unlinked(path)


def drive_paths(config, work_dir, config_dir):
    return oauth_paths(config_dir, work_dir, config.drive_client_secret, config.drive_token, "drive_token")


def oauth_paths(config_dir, work_dir, client_secret, token_file, token_setting):
    secret = credential_path(config_dir / Path(client_secret or "client_secret.json").expanduser())
    token = credential_path(work_dir / Path(token_file).expanduser())
    if token.resolve() == work_dir.resolve() or not token.resolve().is_relative_to(work_dir.resolve()):
        raise ValueError(f"{token_setting} は作業フォルダ内に指定してください")
    reserved = {work_dir.resolve() / name for name in ("serve.json", "api-token", ".serve.lock", ".source-scopes.json")}
    if {secret.resolve(), token.resolve()} & reserved:
        raise ValueError("ローカル API と索引管理用のファイル名は認証設定に使えません")
    if secret.resolve() == token.resolve():
        raise ValueError("OAuth クライアントとトークンは別のファイルに指定してください")
    return secret, token


def save_token(path, credentials):
    path = credential_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            protect_token(staged)
            stream.write(credentials.to_json())
            stream.close()
            staged.replace(path)
        finally:
            stream.close()
            staged.unlink(missing_ok=True)


def login(secret, token, *, scope=SCOPE, service="Drive", publish_url=None):
    class BrowserFlow(InstalledAppFlow):
        def authorization_url(self, **kwargs):
            url, state = super().authorization_url(**kwargs)
            publish_url(url)
            return url, state

    try:
        factory = BrowserFlow if publish_url else InstalledAppFlow
        flow = factory.from_client_secrets_file(str(credential_path(secret)), scopes=[scope])
        options = {"authorization_prompt_message": None} if publish_url else {}
        flow.run_local_server(host="127.0.0.1", port=0, open_browser=publish_url is None,
                              timeout_seconds=180, prompt="consent", **options)
        save_token(token, flow.credentials)
    except (GoogleAuthError, OAuth2Error, RequestException, WSGITimeoutError,
            subprocess.SubprocessError, webbrowser.Error) as error:
        raise RuntimeError(f"{service} のログインに失敗しました") from error


def oauth_credentials(token, scope, service, command):
    token = credential_path(token)
    try:
        if os.name != "nt" and stat.S_IMODE(token.stat().st_mode) & 0o077:
            raise ValueError(f"{service} のトークンの権限を 600 にしてください")
        return Credentials.from_authorized_user_file(str(token), scopes=[scope])
    except FileNotFoundError:
        raise RuntimeError(f"{service} の設定に対して {command} login を実行してください") from None
    except (KeyError, ValueError):
        raise ValueError(f"{service} のトークン形式または権限を確認してください") from None


def drive_session(token):
    credentials = oauth_credentials(token, SCOPE, "Drive", "drive")
    identity = sha256((credentials.refresh_token or "").encode()).hexdigest()
    return AuthorizedSession(credentials), identity


class DriveHTTPError(PhotoUnavailable):
    def __init__(self, status):
        super().__init__(f"Drive の取得に失敗しました（HTTP {status}）")
        self.status = status


def retry_delay(headers, attempt):
    after = headers.get("Retry-After", "")
    seconds = 2 ** attempt
    return min(8, max(seconds, int(after[:9]))) if after.isdecimal() else seconds


def version(item):
    if item.get("md5Checksum"):
        return {"md5Checksum": item["md5Checksum"]}
    return {"version": item.get("version"), "modifiedTime": item.get("modifiedTime")}


def image_file(item):
    return not item.get("trashed") and item.get("mimeType", "").startswith("image/")


def checked_file(item):
    if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
            or not FILE_ID.fullmatch(item["id"]) or not isinstance(item.get("mimeType"), str)):
        raise PhotoUnavailable("Drive の応答にファイルの ID または種類がありません")
    parents = item.get("parents", [])
    if not isinstance(parents, list) or any(not isinstance(parent, str) for parent in parents):
        raise PhotoUnavailable("Drive の応答に有効な親フォルダ ID がありません")
    return item


def google_url(url, *, view=False):
    try:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443):
            return False
        host = parts.hostname or ""
    except ValueError:
        return False
    if view:
        return host in {"drive.google.com", "docs.google.com"}
    return host in {"drive.google.com", "www.googleapis.com"} or bool(re.fullmatch(r"lh[0-9]+\.googleusercontent\.com", host))


class DriveSource:
    def __init__(self, work_dir, folder_ids, token, *, thumb_edge=512, concurrency=4,
                 session_factory=drive_session, wait=sleep):
        self.roots = tuple(sorted(set(folder_ids)))
        self.state_path = work_dir / "drive-inventory.json"
        self.token = token
        self.thumb_edge = thumb_edge
        self.session_factory = session_factory
        self.wait = wait
        self.slots = BoundedSemaphore(concurrency)
        self.session = None
        self.candidate = None
        self.routes = Counter()

    def owns(self, photo_id):
        return photo_id.startswith("drive:")

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def request(self, url, params=None):
        for attempt in range(4):
            try:
                with self.slots, self.session.get(url, params=params, timeout=(5, 30),
                                                  allow_redirects=False) as response:
                    status = response.status_code
                    if 200 <= status < 300 or status in (301, 302, 303, 307, 308):
                        return response.content, response.headers
                    if (status != 429 and not 500 <= status < 600) or attempt == 3:
                        raise DriveHTTPError(status)
                    delay = retry_delay(response.headers, attempt)
            except (RequestException, GoogleAuthError):
                raise PhotoUnavailable("Drive に接続できませんでした") from None
            self.wait(delay)

    def data(self, endpoint, **params):
        payload, _ = self.request(f"{API}/{endpoint}", params)
        try:
            data = json.loads(payload)
        except (UnicodeError, ValueError):
            raise PhotoUnavailable("Drive の一覧の応答を読めませんでした") from None
        if not isinstance(data, dict):
            raise PhotoUnavailable("Drive の一覧の応答が不完全です")
        return data

    def file(self, file_id, fields=FIELDS):
        return checked_file(self.data(f"files/{quote(file_id, safe='')}", fields=fields))

    def children(self, parent):
        params = {
            "q": f"'{parent}' in parents and trashed = false and (mimeType = '{FOLDER}' or mimeType contains 'image/')",
            "fields": f"nextPageToken,incompleteSearch,files({FIELDS})",
            "pageSize": 1000,
            "corpora": "user",
        }
        for page in self.pages("files", params):
            if page.get("incompleteSearch") or not isinstance(page.get("files"), list):
                raise PhotoUnavailable("Drive のフォルダ一覧が不完全です")
            for item in page["files"]:
                if not checked_file(item).get("trashed"):
                    if parent not in item.get("parents", [parent]):
                        raise PhotoUnavailable("Drive の応答で親フォルダが一致しません")
                    item.setdefault("parents", [parent])
                    yield item

    def pages(self, endpoint, params):
        seen = set()
        while True:
            page = self.data(endpoint, **params)
            yield page
            token = page.get("nextPageToken")
            if not token:
                return
            if token in seen:
                raise PhotoUnavailable("Drive のページ送りが完了しませんでした")
            seen.add(token)
            params = params | {"pageToken": token}

    def scoped_files(self, roots, items, covered):
        # Follow reachable folders. Scan only folders that weren't covered by
        # the previous inventory, or every folder when starting from scratch.
        children = defaultdict(set)

        def add(item):
            file_id = item["id"]
            items[file_id] = item
            for parent in item.get("parents", []):
                children[parent].add(file_id)

        for item in list(items.values()):
            add(item)
        scoped = {}
        pending = deque(roots)
        while pending:
            file_id = pending.popleft()
            if file_id in scoped or file_id not in items:
                continue
            item = items[file_id]
            if item.get("trashed"):
                continue
            scoped[file_id] = item
            if item.get("mimeType") != FOLDER:
                continue
            if file_id not in covered:
                for child in self.children(file_id):
                    if child["id"] not in items:
                        add(child)
            pending.extend(sorted(children[file_id]))
        return scoped

    def full_inventory(self):
        cursor = self.data("changes/startPageToken", fields="startPageToken").get("startPageToken")
        roots = []
        items = {}
        for root in self.roots or ("root",):
            try:
                item = self.file(root)
            except DriveHTTPError as error:
                if error.status == 404 and self.roots:
                    roots.append(root)
                    continue
                raise
            if not item.get("trashed") and item.get("mimeType") != FOLDER:
                raise ValueError("drive_folders にはフォルダの ID を指定してください")
            roots.append(item["id"])
            items[item["id"]] = item
        return roots, self.scoped_files(roots, items, set()), cursor

    def incremental_inventory(self, state):
        roots = state["roots"]
        items = dict(state["files"])
        covered = {file_id for file_id, item in items.items() if item.get("mimeType") == FOLDER}
        changes = {}
        cursor = None
        params = {
            "pageToken": state["cursor"], "pageSize": 1000, "includeRemoved": "true",
            "fields": f"nextPageToken,newStartPageToken,changes(fileId,removed,file({FIELDS}))",
        }
        for page in self.pages("changes", params):
            if not isinstance(page.get("changes"), list):
                raise PhotoUnavailable("Drive の変更一覧が不完全です")
            for change in page["changes"]:
                file_id = change.get("fileId")
                if not isinstance(file_id, str) or not FILE_ID.fullmatch(file_id):
                    raise PhotoUnavailable("Drive の変更一覧にファイル情報がありません")
                item = None if change.get("removed") else checked_file(change.get("file"))
                if item and file_id != item["id"]:
                    raise PhotoUnavailable("Drive の変更一覧でファイル ID が一致しません")
                changes[file_id] = None if item is None or item.get("trashed") else item
            cursor = page.get("newStartPageToken")
        for file_id, item in changes.items():
            if item is None:
                items.pop(file_id, None)
            else:
                items[file_id] = item
        return roots, self.scoped_files(roots, items, covered), cursor

    def photos(self):
        self.close()
        self.routes.clear()
        self.candidate = None
        self.session, identity = self.session_factory(self.token)
        state = None
        try:
            state = json.loads(require_unlinked(self.state_path).read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, UnicodeError):
            pass
        scope = list(self.roots)
        # An empty delta cannot supply names missing from an older inventory.
        if (isinstance(state, dict) and state.get("scope") == scope and state.get("identity") == identity
                and isinstance(state.get("files"), dict) and state.get("roots") and state.get("cursor")
                and all(not image_file(item) or "name" in item for item in state["files"].values())):
            try:
                roots, items, cursor = self.incremental_inventory(state)
            except DriveHTTPError as error:
                if error.status not in (400, 404, 410):
                    raise
                roots, items, cursor = self.full_inventory()
        else:
            roots, items, cursor = self.full_inventory()
        if not cursor:
            raise PhotoUnavailable("Drive のページトークンがありません")
        self.candidate = {"scope": scope, "identity": identity, "roots": roots, "files": items, "cursor": cursor}
        for file_id, item in items.items():
            if image_file(item):
                link = item.get("webViewLink", "")
                yield Photo(
                    f"drive:{file_id}", version(item), item,
                    {"web_view_link": link if google_url(link, view=True) else "",
                     **({"filename": item["name"]} if "name" in item else {}),
                     "source_bytes": item.get("size"),
                     "taken_at": (item.get("imageMediaMetadata") or {}).get("time") or item.get("createdTime")},
                )

    def original(self, file_id, expected, chunk_size):
        """Read a single export in its own session, separate from indexing."""
        if not FILE_ID.fullmatch(file_id) or not expected or not any(expected.values()):
            raise PhotoUnavailable("Drive の一覧に元の写真の版がありません")
        fields = "id,name,size,mimeType,trashed,md5Checksum,version,modifiedTime"
        url = f"{API}/files/{quote(file_id, safe='')}"

        def verify(item):
            if item["id"] != file_id or not image_file(item) or version(item) != expected:
                raise PhotoUnavailable("一覧の取得後に Drive の写真が変更されました")

        session, _ = self.session_factory(self.token)
        # Reuse the metadata reader without using the background scanner's session.
        reader = DriveSource(self.state_path.parent, (), self.token, wait=self.wait)
        reader.session = session
        try:
            item = reader.file(file_id, fields=fields)
            verify(item)
            checksum = md5(usedforsecurity=False)
            count = 0
            with session.get(url, params={"alt": "media"}, timeout=(5, 30),
                             allow_redirects=False, stream=True) as response:
                if response.status_code != 200:
                    raise DriveHTTPError(response.status_code)
                yield item.get("name")
                for block in response.iter_content(chunk_size):
                    if block:
                        count += len(block)
                        checksum.update(block)
                        yield block
            size = item.get("size")
            if isinstance(size, str) and re.fullmatch(r"[0-9]{1,20}", size) and count != int(size):
                raise PhotoUnavailable("Drive の元の写真のバイト数が一覧と一致しません")
            if expected.get("md5Checksum") and checksum.hexdigest() != expected["md5Checksum"]:
                raise PhotoUnavailable("Drive の元の写真が一覧のチェックサムと一致しません")
            verify(reader.file(file_id, fields=fields))
        except (RequestException, GoogleAuthError):
            raise PhotoUnavailable("Drive の元の写真を取得できませんでした") from None
        finally:
            reader.close()

    def commit_inventory(self, removed):
        for name in removed:
            if self.owns(name):
                self.candidate["files"].pop(name.removeprefix("drive:"), None)
        replace_text(require_unlinked(self.state_path), json.dumps(self.candidate, ensure_ascii=False))
        print(f"Drive の画像取得: 縮小版 {self.routes['thumbnail']}枚、元の写真 {self.routes['original']}枚",
              file=sys.stderr)

    def thumbnail(self, link, edge):
        if not google_url(link):
            raise PhotoUnavailable("Drive の縮小版 URL を使えません")
        parts = urlsplit(link)
        path = re.sub(r"=s[0-9]+(?:-[A-Za-z0-9-]+)?$", "", parts.path)
        url = urlunsplit(parts._replace(path=f"{path}=s{edge}"))
        for _ in range(4):
            payload, headers = self.request(url)
            location = headers.get("Location")
            if not location:
                return payload
            url = urljoin(url, location)
            if not google_url(url):
                break
        raise PhotoUnavailable("Drive の縮小版 URL の転送先を使えません")

    def embedding_image(self, photo, edge):
        file_id = photo.locator["id"]
        route = "thumbnail"
        try:
            payload = self.thumbnail(photo.locator.get("thumbnailLink", ""), edge)
            with BytesIO(payload) as stream, Image.open(stream) as original:
                if 2 * max(original.size) < edge:
                    raise PhotoUnavailable("Drive の縮小版が小さすぎます")
                image = resized_image(original, edge)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            route = "original"
            try:
                payload, _ = self.request(f"{API}/files/{quote(file_id, safe='')}", {"alt": "media"})
            except DriveHTTPError as error:
                if error.status == 404:
                    raise PhotoMissing(str(error)) from error
                raise
            checksum = photo.version.get("md5Checksum")
            if checksum and md5(payload, usedforsecurity=False).hexdigest() != checksum:
                raise PhotoUnavailable("Drive の元の写真が一覧のチェックサムと一致しません")
            with BytesIO(payload) as stream, Image.open(stream) as original:
                image = resized_image(original, edge)
        del payload
        try:
            latest = self.file(file_id, fields="id,mimeType,trashed,md5Checksum,version,modifiedTime")
            if not image_file(latest):
                raise PhotoMissing("Drive の写真が削除されたかゴミ箱にあります")
            if version(latest) != photo.version:
                raise PhotoUnavailable("一覧の取得後に Drive の写真が変更されました")
        except DriveHTTPError as error:
            image.close()
            if error.status == 404:
                raise PhotoMissing(str(error)) from error
            raise
        except BaseException:
            image.close()
            raise
        self.routes[route] += 1
        return PhotoImage(image, route=route)
