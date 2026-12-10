"""Google Photos Picker sessions and the local inventory of selected photos."""

from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
from threading import BoundedSemaphore
from time import monotonic, sleep
from urllib.parse import quote, urlsplit, urlunsplit

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import AuthorizedSession
from PIL import Image
from requests import RequestException

from photosearch.sources.drive import oauth_credentials, oauth_paths, retry_delay
from photosearch.paths import replace_text, require_unlinked
from photosearch.sources import Photo, PhotoImage, PhotoUnavailable, resized_image

API = "https://photospicker.googleapis.com/v1"
SCOPE = "https://www.googleapis.com/auth/photospicker.mediaitems.readonly"
PREFIX = "photos:"
RESELECT = "Google フォトからもう一度選んでください"
TIMED_OUT = "Google フォトでの写真選択が時間切れになりました"


def photos_paths(config, work_dir, config_dir):
    secret, token = oauth_paths(
        config_dir, work_dir, config.photos_client_secret or config.drive_client_secret,
        config.photos_token, "photos_token",
    )
    forbidden = (work_dir / Path(config.drive_token).expanduser(), work_dir / "photos-picked.json",
                 work_dir / ".photos-picker.lock",
                 config_dir / Path(config.drive_client_secret or "client_secret.json").expanduser())
    if any(token.resolve() == path.resolve() for path in forbidden):
        raise ValueError("photos_token は Drive のトークンや Picker の記録と別のファイルに指定してください")
    return secret, token


def picker_session(token):
    return AuthorizedSession(oauth_credentials(token, SCOPE, "Google フォト", "photos"))


class PickerHTTPError(PhotoUnavailable):
    def __init__(self, status):
        super().__init__(f"Google フォトの取得に失敗しました（HTTP {status}）")
        self.status = status


def https_parts(url):
    if isinstance(url, str):
        try:
            parts = urlsplit(url)
            if parts.scheme == "https" and not parts.username and not parts.password and parts.port in (None, 443):
                return parts
        except ValueError:
            pass
    raise PhotoUnavailable("Google フォトの応答に有効な URL がありません")


def duration(config, name):
    value = config.get(name) if isinstance(config, dict) else None
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,9})?s", value):
        seconds = float(value[:-1])
        if seconds or name == "timeoutIn":
            return seconds
    raise PhotoUnavailable(f"Picker の待ち時間 {name} が無効です")


class PhotosPickerSource:
    def __init__(self, work_dir, token, *, thumb_edge=512, concurrency=4,
                 session_factory=None, clock=monotonic, wait=sleep, exclude=None):
        self.state_path = work_dir / "photos-picked.json"
        self.token = token
        self.thumb_edge = thumb_edge
        self.slots = BoundedSemaphore(concurrency)
        self.session_factory = session_factory or picker_session
        self.clock = clock
        self.wait = wait
        self.session = None
        self.selection = None
        self.imported = set()
        self.exclude = exclude
        self.remaining = None
        self.removed_count = 0

    def owns(self, photo_id):
        return photo_id.startswith(PREFIX)

    def records(self):
        try:
            records = json.loads(require_unlinked(self.state_path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        fields = {"id", "createTime", "filename", "mimeType", "width", "height", "addedAt"}
        if not isinstance(records, dict) or any(
            not key or not isinstance(record, dict) or not fields <= record.keys() or record["id"] != key
            for key, record in records.items()
        ):
            raise ValueError("Google フォトの選択記録を読めませんでした")
        return records

    def save_records(self, records):
        replace_text(require_unlinked(self.state_path), json.dumps(records, ensure_ascii=False))

    def photos(self):
        records = self.records()
        if self.exclude is not None:
            remaining = {key: value for key, value in records.items() if not self.exclude(key)}
            self.removed_count = len(records) - len(remaining)
            self.remaining = remaining if self.removed_count else None
            records = remaining
        selected = self.selection
        if selected is not None:
            updates = {}
            for key, (record, _) in selected.items():
                previous = records.get(key)
                if previous is not None:
                    record = previous | record | {"addedAt": previous["addedAt"]}
                if record != previous:
                    updates[key] = record
            if updates:
                records.update(updates)
                self.save_records(records)
        for key in records if selected is None else selected:
            record = records[key]
            yield Photo(
                PREFIX + key, {"id": key, "createTime": record["createTime"]},
                selected[key][1] if selected is not None else None,
                {"filename": record["filename"], "mimeType": record["mimeType"],
                 "width": record["width"], "height": record["height"], "taken_at": record["createTime"]},
            )

    def commit_inventory(self, removed):
        if self.remaining is not None:
            self.save_records(self.remaining)
            self.remaining = None

    def request(self, method, url, *, deadline=None, **kwargs):
        for attempt in range(4):
            remaining = deadline - self.clock() if deadline is not None else 30
            if remaining <= 0:
                raise PhotoUnavailable(TIMED_OUT)
            try:
                with self.slots, self.session.request(
                    method, url, timeout=(min(5, remaining), min(30, remaining)),
                    max_allowed_time=remaining if deadline is not None else None,
                    allow_redirects=False, **kwargs,
                ) as response:
                    status = response.status_code
                    if deadline is not None and self.clock() >= deadline:
                        raise PhotoUnavailable(TIMED_OUT)
                    if 200 <= status < 300:
                        return response.content
                    if (status != 429 and not 500 <= status < 600) or attempt == 3:
                        raise PickerHTTPError(status)
                    delay = retry_delay(response.headers, attempt)
            except (RequestException, GoogleAuthError):
                if deadline is not None and self.clock() >= deadline:
                    raise PhotoUnavailable(TIMED_OUT) from None
                raise PhotoUnavailable("Google フォトに接続できませんでした") from None
            if deadline is not None:
                delay = min(delay, max(0, deadline - self.clock()))
            if self.wait(delay) and deadline is not None:
                raise PhotoUnavailable("Google フォトの選択を中断しました")

    def data(self, method, endpoint, **kwargs):
        payload = self.request(method, f"{API}/{endpoint}", **kwargs)
        try:
            data = json.loads(payload)
        except (UnicodeError, ValueError):
            raise PhotoUnavailable("Picker の応答を読めませんでした") from None
        if not isinstance(data, dict):
            raise PhotoUnavailable("Picker の応答が不完全です")
        return data

    @contextmanager
    def picking(self):
        self.session = self.session_factory(self.token)
        self.imported.clear()
        try:
            session = self.data("POST", "sessions", json={})
            session_id = session.get("id")
            if not isinstance(session_id, str) or not session_id:
                raise PhotoUnavailable("Picker のセッション ID がありません")
            endpoint = f"sessions/{quote(session_id, safe='')}"
            try:
                uri = session.get("pickerUri")
                if https_parts(uri).hostname != "photos.google.com":
                    raise PhotoUnavailable("Picker を開く URL が無効です")
                yield uri, session
            finally:
                try:
                    self.request("DELETE", f"{API}/{endpoint}")
                except PickerHTTPError as error:
                    if error.status not in (404, 410):
                        raise
        finally:
            self.selection = None
            self.session.close()
            self.session = None

    def wait_for_selection(self, session):
        if session.get("mediaItemsSet") is True:
            return
        endpoint = f"sessions/{quote(session['id'], safe='')}"
        config = session.get("pollingConfig")
        deadline = self.clock() + duration(config, "timeoutIn")
        interval = duration(config, "pollInterval")
        while self.clock() < deadline:
            delay = min(interval, deadline - self.clock())
            if self.wait(max(0, delay)):
                raise PhotoUnavailable("Google フォトの選択を中断しました")
            session = self.data("GET", endpoint, deadline=deadline)
            if session.get("mediaItemsSet") is True:
                return
            config = session.get("pollingConfig")
            if isinstance(config, dict) and "pollInterval" in config:
                interval = duration(config, "pollInterval")
        raise PhotoUnavailable(TIMED_OUT)

    def load_selection(self, session):
        selection, videos = {}, set()
        added_at = datetime.now(timezone.utc).isoformat()
        params = {"sessionId": session["id"], "pageSize": 100}
        seen = set()
        while True:
            page = self.data("GET", "mediaItems", params=params)
            items = page.get("mediaItems", [])
            if not isinstance(items, list):
                raise PhotoUnavailable("Picker の写真一覧を読み込めませんでした")
            for item in items:
                key = item.get("id") if isinstance(item, dict) else None
                if not isinstance(key, str) or not key:
                    raise PhotoUnavailable("選んだ写真の ID がありません")
                if item.get("type") == "VIDEO":
                    videos.add(key)
                    continue
                media = item.get("mediaFile") or {}
                if not isinstance(media, dict):
                    raise PhotoUnavailable("Picker の写真情報を読み込めませんでした")
                mime = media.get("mimeType", "")
                if item.get("type") != "PHOTO" or not isinstance(mime, str) or not mime.startswith("image/"):
                    continue
                metadata = media.get("mediaFileMetadata") or {}
                if not isinstance(metadata, dict):
                    raise PhotoUnavailable("Picker の画像サイズを読み込めませんでした")
                record = {
                    "id": key, "createTime": item.get("createTime"), "filename": media.get("filename", ""),
                    "mimeType": mime, "width": metadata.get("width"), "height": metadata.get("height"),
                    "addedAt": added_at,
                }
                selection.setdefault(key, (record, media.get("baseUrl")))
            token = page.get("nextPageToken")
            if not token:
                self.selection = selection
                return len(selection), len(videos)
            if not isinstance(token, str) or token in seen:
                raise PhotoUnavailable("Picker のページ送りが完了しませんでした")
            seen.add(token)
            params = params | {"pageToken": token}

    def embedding_image(self, photo, edge):
        if not photo.locator or self.session is None:
            raise PhotoUnavailable(RESELECT)
        parts = https_parts(photo.locator)
        if not re.fullmatch(r"lh[0-9]+\.googleusercontent\.com", parts.hostname or ""):
            raise PhotoUnavailable("Google フォトの画像 URL が無効です")
        url = urlunsplit(parts._replace(path=f"{parts.path}=w{edge}-h{edge}"))
        try:
            payload = self.request("GET", url)
        except PickerHTTPError as error:
            if error.status in (401, 403, 404, 410):
                raise PhotoUnavailable(RESELECT) from None
            raise
        with BytesIO(payload) as stream, Image.open(stream) as original:
            image = resized_image(original, edge)
        self.imported.add(photo.id)
        return PhotoImage(image, taken_at=photo.version["createTime"])
