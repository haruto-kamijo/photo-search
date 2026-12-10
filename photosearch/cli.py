"""Entry point for the local photo search app."""

import argparse
from collections import Counter
from concurrent.futures import Future, TimeoutError
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import socket
import sys
from threading import Condition, Event, Lock, Thread
from urllib.parse import urlencode
import webbrowser
from zipfile import BadZipFile, ZipFile

from photosearch.config import Config, default_paths, load_config, save_config, save_folders, with_passphrase
from photosearch.export import Export, ExportLimit, ExportRequest, absolute_path, blocks, export_lock, save_zip
from photosearch.sources.drive import SCOPE as DRIVE_SCOPE, DriveSource, drive_paths, login, oauth_credentials
from photosearch.index import cleanup_thumbnails, update_indexes, validate_work_dir
from photosearch.lock import file_lock
from photosearch.paths import replace_text, require_unlinked
from photosearch.sources.picker import PREFIX, RESELECT, SCOPE as PICKER_SCOPE, PhotosPickerSource, photos_paths
from photosearch.models import MODELS, ModelSpec, PhotoEncoder, check_embeddings, model_registry, snapshot_for
from photosearch.search import IndexReadError, folder_id, open_indexes, photo_root, photo_source, positive_int
from photosearch.storage import active_folder, model_folder, saved_models
from photosearch.server import DOWNLOAD_HINT, LanSessions, PhotoServer, server_identity
from photosearch.query import FILTER_KEYS, query_response, request_server, model_status
from photosearch.sources import FolderSource, PhotoUnavailable


class PickerBusy(ValueError):
    pass


def picker_index_error(error):
    return IndexReadError(f"{error}。索引ファイルを復旧してから、{RESELECT}。")


class PhotoApp:
    def __init__(self, config, work_dir, encoder_factory=None, *, config_path=None, download=False, read_only=False):
        self.config = config
        self.config_path = config_path or default_paths()[0]
        self.work_dir = validate_work_dir(work_dir)
        roots = [Path(folder).expanduser().resolve() for folder in config.folders]
        if any(self.work_dir.is_relative_to(root) or root.is_relative_to(self.work_dir) for root in roots):
            raise ValueError("写真のフォルダと作業フォルダは別々に指定してください")
        self.uploads = require_unlinked(self.work_dir / "uploads")
        self.sources = [FolderSource(root) for root in roots]
        self.roots = (*roots, self.uploads)
        if config.drive_enabled and not read_only:
            _, token = drive_paths(config, self.work_dir, (config_path or default_paths()[0]).parent)
            self.sources.append(DriveSource(
                self.work_dir, config.drive_folders, token,
                thumb_edge=config.drive_thumb_edge, concurrency=config.drive_concurrency,
            ))
        if config.photos_enabled and not read_only:
            self.sources.append(self.picker_source())
        self.sessions = LanSessions(
            self.work_dir, lambda: load_config(config_path).passphrase if config_path else self.config.passphrase
        )
        self.upload_decode_lock = Lock()
        self.encoder_factory = encoder_factory
        self.download = download
        self.specs = model_registry(config)
        self.encoders = {}
        self.engines = {}
        self.readers = Counter()
        self.snapshots = Condition()
        self.lease_lock = Lock()
        self.source_lock = Lock()
        self.drive_login_lock = Lock()
        self.lease = None
        self.progress = None
        self.error = None
        self.picker_status = None
        self.picker_lock = Lock()
        self.picker_worker = None
        self.live_picker = None
        self.wake = Event()
        self.stop = Event()

    def encoder(self, key, device, revision=None, *, spec=None):
        spec = spec or self.specs[key]
        identity = key, spec, revision
        if identity not in self.encoders:
            if self.encoder_factory:
                encoder = self.encoder_factory(key, device, revision=revision)
            else:
                encoder = PhotoEncoder(key, device, revision=revision, download=self.download, spec=spec)
            self.encoders[identity] = encoder
            resolved = encoder.meta["revision"]
            self.encoders[key, spec, resolved] = encoder
            self.encoders[key, replace(spec, revision=resolved), resolved] = encoder
        return self.encoders[identity]

    def saved_encoder(self, key, meta):
        spec = meta.get("generation_settings", {}).get("spec")
        definition = ModelSpec.parse(key, spec) if spec else MODELS.get(key) or self.specs[key]
        return self.encoder(key, self.config.device, revision=meta["revision"], spec=definition)

    def update_specs(self, keys):
        if self.encoder_factory:
            return None
        specs = {}
        for key in keys:
            spec = self.specs[key]
            if spec.kind == "sentence-transformers" and not re.fullmatch(r"[0-9a-f]{40}", spec.revision):
                revision = Path(snapshot_for(spec, download=self.download)).name
                spec = replace(spec, revision=revision)
            specs[key] = spec
        return specs

    def index_encoder(self, key, device, revision=None, *, specs=None):
        spec = specs[key] if specs else self.specs[key]
        if not revision and spec.revision:
            revision = spec.revision
        return self.encoder(key, device, revision=revision, spec=spec)

    def restore(self, *, allow_pending=False, load_encoder=True):
        keys = [key for key in self.model_keys()
                if not allow_pending or not (active_folder(model_folder(self.work_dir, key)) / ".pending").exists()]
        try:
            engines = open_indexes(self.work_dir, keys, self.config.device,
                                   saved_encoder=self.saved_encoder, load_encoder=load_encoder)
        except IndexReadError as error:
            if self.config.photos_enabled:
                raise picker_index_error(error) from error
            raise
        with self.snapshots:
            previous = self.engines
            self.engines = engines
        return previous

    @contextmanager
    def search_snapshot(self):
        with self.snapshots:
            engines = self.engines
            generation = id(engines)
            self.readers[generation] += 1
        try:
            yield engines
        finally:
            with self.snapshots:
                self.readers[generation] -= 1
                if not self.readers[generation]:
                    del self.readers[generation]
                    self.snapshots.notify_all()

    @contextmanager
    def serving(self):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as lease:
            with file_lock(self.work_dir / ".index-writer.lock"):
                if not lease.enter_context(file_lock(self.work_dir / ".snapshots.lock", shared=True, blocking=False)):
                    raise ValueError("別のサーバーがこの作業フォルダを使用中です")
                self.restore(allow_pending=True)
            self.lease = lease
            try:
                yield
            finally:
                with self.lease_lock:
                    self.lease = None
                    lease.close()

    def publish_and_cleanup(self):
        previous = self.restore()
        with self.snapshots:
            self.snapshots.wait_for(lambda: id(previous) not in self.readers)
        # Other processes may still be serving an older snapshot. Cleanup can
        # retry on the next update once those servers release their leases.
        with self.lease_lock:
            lease = self.lease
            if lease is not None:
                lease.close()
        try:
            cleanup_thumbnails(self.work_dir)
        finally:
            with self.lease_lock:
                if lease is not None and self.lease is lease:
                    lease.enter_context(file_lock(self.work_dir / ".snapshots.lock", shared=True))

    def model_keys(self):
        if self.config.enabled_models is not None:
            return self.config.enabled_models
        saved = saved_models(self.work_dir) & self.specs.keys()
        return (self.config.search_model, *sorted(saved - {self.config.search_model}))

    def source_scopes(self):
        path = require_unlinked(self.work_dir / ".source-scopes.json")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"drive": (self.work_dir / "drive-inventory.json").is_file(),
                    "photos": (self.work_dir / "photos-picked.json").is_file()}

    def save_source_scopes(self, scopes):
        replace_text(require_unlinked(self.work_dir / ".source-scopes.json"), json.dumps(scopes, ensure_ascii=True))

    def removed_scope(self):
        previous = self.source_scopes()
        roots = self.roots[:-1]
        previous_roots = tuple(map(Path, previous.get("folders", ())))
        current = {"folders": list(map(str, roots)), "drive": self.config.drive_enabled,
                   "photos": self.config.photos_enabled}

        def removed(name):
            if name.startswith("drive:"):
                return previous.get("drive", False) and not current["drive"]
            if name.startswith("photos:"):
                return previous.get("photos", False) and not current["photos"]
            original = Path(name)
            return (any(original.is_relative_to(root) for root in previous_roots)
                    and not any(original.is_relative_to(root) for root in self.roots))

        return removed, lambda: self.save_source_scopes(current)

    def source_status(self, *, local):
        roots = self.roots
        paths = {row["path"] for engine in self.engines.values() for row in engine.index.rows}
        counts, folder_counts = Counter(), Counter()
        for path in paths:
            source = photo_source(path)
            counts[source] += 1
            if source == "folder":
                folder_counts[photo_root(path, roots)] += 1
        home = Path.home()
        folders = [
            {"id": folder_id(root), "name": root.name or str(root), "count": folder_counts[root],
             **({"path_hint": str(Path("~") / root.relative_to(home)) if root.is_relative_to(home) else str(root)}
                if local else {})}
            for root in dict.fromkeys(roots[:-1])
        ]

        def signed_in(paths_for, scope, service, command):
            try:
                _, token = paths_for(self.config, self.work_dir, self.config_path.parent)
                return bool(oauth_credentials(token, scope, service, command).refresh_token)
            except (OSError, RuntimeError, ValueError):
                return False

        return {
            "folders": folders,
            "drive": {"enabled": self.config.drive_enabled, "folder_ids": self.config.drive_folders,
                      "signed_in": signed_in(drive_paths, DRIVE_SCOPE, "Drive", "drive"),
                      "count": counts["drive"]},
            "photos": {"enabled": self.config.photos_enabled,
                       "signed_in": signed_in(photos_paths, PICKER_SCOPE, "Google フォト", "photos"),
                       "count": counts["photos"]},
        }

    def set_folders(self, folders):
        # Store the original spellings of all untouched paths.
        roots = tuple(Path(folder).expanduser().resolve() for folder in folders)
        if any(self.work_dir.is_relative_to(root) or root.is_relative_to(self.work_dir) for root in roots):
            raise ValueError("写真のフォルダと作業フォルダは別々に指定してください")
        sources = [FolderSource(root) for root in roots]
        save_folders(self.config_path, folders, previous=self.config.folders)
        self.config = replace(self.config, folders=folders)
        self.roots = (*roots, self.uploads)
        self.sources = [*sources, *(source for source in self.sources if not isinstance(source, FolderSource))]

    def add_folder(self, value):
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError("追加するフォルダのパスを指定してください")
        try:
            path = Path(value).expanduser()
            value.encode("utf-8")
        except (RuntimeError, UnicodeError):
            raise ValueError("追加するフォルダのパスを確認してください") from None
        if not path.is_absolute():
            raise ValueError("フォルダは絶対パスまたは ~ から指定してください")
        with self.source_lock:
            try:
                root = path.resolve(strict=True)
                if not root.is_dir():
                    raise ValueError("写真のフォルダが見つかりません")
                if self.work_dir.is_relative_to(root) or root.is_relative_to(self.work_dir):
                    raise ValueError("写真のフォルダと作業フォルダは別々に指定してください")
                if root in self.roots:
                    raise ValueError("このフォルダはすでに追加されています")
                if not os.access(root, os.R_OK | os.X_OK):
                    raise PermissionError
                next(root.iterdir(), None)
            except FileNotFoundError:
                raise ValueError("写真のフォルダが見つかりません") from None
            except (OSError, RuntimeError):
                raise ValueError("写真のフォルダを読み取れません") from None
            self.set_folders((*self.config.folders, str(root)))
            self.wake.set()
        return folder_id(root)

    def remove_folder(self, identity):
        with self.source_lock:
            entries = list(zip(self.config.folders, self.roots[:-1]))
            root = next((root for _, root in entries if folder_id(root) == identity), None)
            if root is None:
                raise ValueError("外すフォルダの ID を指定してください")
            self.work_dir.mkdir(parents=True, exist_ok=True)
            with file_lock(self.work_dir / ".index-writer.lock"):
                # Record the removal before saving the config so it can be retried after interruption.
                scopes = self.source_scopes()
                scopes["folders"] = list(dict.fromkeys([*scopes.get("folders", ()), str(root)]))
                self.save_source_scopes(scopes)
                self.set_folders(tuple(value for value, entry in entries if entry != root))
            try:
                update_indexes([], self.work_dir, (), refresh=False, create_empty=False,
                               scope=self.removed_scope, publish=self.publish_and_cleanup)
            except Exception:
                self.wake.set()
                raise

    def start_drive_login(self):
        if not self.config.drive_enabled:
            raise ValueError("設定ファイルで drive_enabled を有効にしてください")
        secret, token = drive_paths(self.config, self.work_dir, self.config_path.parent)
        if not self.drive_login_lock.acquire(blocking=False):
            raise ValueError("Google ドライブのログインを待っています")
        ready = Future()

        def authenticate():
            try:
                login(secret, token, publish_url=ready.set_result)
                self.wake.set()
            except Exception:
                if not ready.done():
                    ready.set_exception(ValueError("Google ドライブのログインを開始できません"))
                else:
                    print("Google ドライブのログインに失敗しました", file=sys.stderr, flush=True)
            finally:
                self.drive_login_lock.release()

        try:
            Thread(target=authenticate, name="drive-login", daemon=True).start()
        except RuntimeError:
            self.drive_login_lock.release()
            raise
        try:
            return ready.result(timeout=10)
        except TimeoutError:
            raise ValueError("Google ドライブのログインを開始できませんでした") from None

    def statuses(self, engines):
        source = self.live_picker
        selection = (source.selection or {}) if source else {}
        live = {PREFIX + key for key, (_, url) in selection.items() if url}
        return model_status(self.config, self.work_dir, self.specs, self.model_keys(), engines, live)

    def update(self):
        with self.source_lock:
            return self.update_sources()

    def update_sources(self):
        def progress(i, n):
            self.progress = i, n

        self.progress = 0, 0
        try:
            uploads = FolderSource(require_unlinked(self.uploads), missing_ok=True)
            keys = self.model_keys()
            specs = self.update_specs(keys)
            skipped = update_indexes(
                [*self.sources, uploads], self.work_dir, keys, self.config.device,
                encoder_factory=lambda key, device, revision=None: self.index_encoder(key, device, revision, specs=specs),
                progress=progress, create_empty=False, publish=self.publish_and_cleanup, specs=specs,
                scope=self.removed_scope, embed_edge=self.config.embed_edge, thumb_edge=self.config.thumb_edge,
                picker_thumb_edge=self.config.photos_thumb_edge,
            )
            self.error = f"読み込めない写真 {len(skipped)} 枚" if skipped else None
            if any(str(error) == RESELECT for error in skipped.values()):
                self.error += f"。{RESELECT}。"
        except IndexReadError as error:
            if self.config.photos_enabled:
                failure = picker_index_error(error)
                self.error = str(failure)
                raise failure from error
            raise
        finally:
            self.progress = None
        return skipped

    def picker_source(self, **kwargs):
        _, token = photos_paths(self.config, self.work_dir, self.config_path.parent)
        return PhotosPickerSource(self.work_dir, token, thumb_edge=self.config.photos_thumb_edge,
                                  concurrency=self.config.photos_concurrency, **kwargs)

    def update_picker_indexes(self, source, **kwargs):
        keys = self.model_keys()
        specs = self.update_specs(keys) if kwargs.get("refresh", True) else None
        return update_indexes(
            [source], self.work_dir, keys, self.config.device,
            encoder_factory=lambda key, device, revision=None: self.index_encoder(key, device, revision, specs=specs),
            create_empty=False, publish=self.publish_and_cleanup if self.lease is not None else None,
            embed_edge=self.config.embed_edge, thumb_edge=self.config.thumb_edge, specs=specs,
            picker_thumb_edge=self.config.photos_thumb_edge, partial=True, **kwargs,
        )

    def start_picker(self):
        if not self.picker_lock.acquire(blocking=False):
            raise PickerBusy("Google フォトで写真を選択中です")
        ready = Future()
        self.picker_status = {"state": "waiting"}
        self.picker_worker = Thread(target=self.import_picker, args=(ready,), name="photos-picker", daemon=True)
        try:
            self.picker_worker.start()
        except BaseException:
            self.picker_lock.release()
            raise
        return ready.result()

    def import_picker(self, ready):
        try:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            with file_lock(self.work_dir / ".photos-picker.lock", blocking=False) as acquired:
                if not acquired:
                    raise PickerBusy("別の操作が Google フォトを使用中です")
                source = self.picker_source(wait=self.stop.wait)
                self.live_picker = source
                with source.picking() as (uri, session):
                    ready.set_result(uri)
                    source.wait_for_selection(session)
                    total, videos = source.load_selection(session)

                    def progress(done, count):
                        self.picker_status = {"state": "importing", "done": done, "total": count}

                    progress(0, total)
                    skipped = self.update_picker_indexes(source, prune=lambda _: False, progress=progress) if total else {}
                    added = len(source.imported)
                status = {"state": "done", "added": added, "videos": videos, "skipped": len(skipped)}
                if skipped:
                    status["error"] = " / ".join(dict.fromkeys(map(str, skipped.values())))
                self.picker_status = status
        except Exception as error:
            if isinstance(error, IndexReadError):
                error = picker_index_error(error)
            self.picker_status = {"state": "failed", "error": str(error)}
            if not ready.done():
                ready.set_exception(error)
        finally:
            self.live_picker = None
            self.picker_lock.release()

    def remove_picker(self, ids=None):
        def exclude(key):
            return ids is None or key in ids

        self.work_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.work_dir / ".photos-picker.lock", blocking=False) as acquired:
            if not acquired:
                raise PickerBusy("別の操作が Google フォトを使用中です")
            source = self.picker_source(exclude=exclude)
            self.update_picker_indexes(source, refresh=False, prune=lambda name: exclude(name.removeprefix(PREFIX)))
        return source.removed_count

    def run(self):
        while not self.stop.is_set():
            self.wake.clear()
            if self.stop.is_set():
                break
            try:
                self.update()
            except Exception as error:
                self.error = str(error)
                print(f"索引を更新できませんでした: {error}", file=sys.stderr, flush=True)
            self.wake.wait(self.config.interval_seconds)


def lan_address():
    # UDP connect lets the OS choose a local interface without transmitting data.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.0.2.1", 9))
            return route.getsockname()[0]
    except OSError as error:
        raise RuntimeError("LAN の IP を選べません。設定の lan_ip に PC の IPv4 アドレスを書いてください") from error


def serve(app):
    lan_ip = (app.config.lan_ip or lan_address()) if app.config.lan else None
    with app.serving(), PhotoServer(app.work_dir, app.engines, app.config.port, app=app, lan_ip=lan_ip) as server, server_identity(server):
        worker = Thread(target=app.run, name="photo-index", daemon=True)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        if lan_ip:
            query = urlencode({"key": app.config.passphrase})
            print(f"スマホ: http://{lan_ip}:{server.server_port}/?{query}", flush=True)
        worker.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.stop.set()
            app.wake.set()
            worker.join(timeout=1)
            if app.picker_worker is not None:
                app.picker_worker.join(timeout=1)


def export_command(args, config, work_dir, config_path, encoder_factory):
    app = None

    def local_app():
        nonlocal app
        if app is None:
            app = PhotoApp(config, work_dir, encoder_factory, config_path=config_path, read_only=True)
            app.restore(load_encoder=False)
        return app

    if args.query is not None:
        model = args.model or config.search_model
        params = {"top": args.top or 20, "model": model, "q": args.query}
        search = request_server(work_dir, "search", params)
        if search is None:
            local = local_app()
            search = query_response("search", params, local.engines, work_dir, local.roots,
                                    config.search_model, config.search_max_top, saved_encoder=local.saved_encoder)
        hits = search["results"][model]
        ids = [hit["id"] for hit in hits]
        context = {hit["id"]: {"score": hit["score"]} for hit in hits}
        context.update(query=args.query.strip(), model=model)
    else:
        if args.model is not None or args.top is not None:
            raise ValueError("--model と --top は --query と一緒に指定してください")
        with ExitStack() as stack:
            source = sys.stdin if args.ids == "-" else stack.enter_context(
                Path(args.ids).expanduser().open(encoding="utf-8-sig"))
            ids = []
            for line in source:
                if key := line.strip():
                    ids.append(key)
                    if len(ids) > config.export_max_items:
                        raise ExportLimit(f"書き出しの枚数上限は {config.export_max_items} 枚です")
        context = {}
    dest = absolute_path(args.dest) if args.dest is not None else None
    zip_path = absolute_path(args.zip) if args.zip is not None else None
    for target in (dest, zip_path):
        if target is not None and not target.parent.is_dir():
            raise ValueError(f"書き出し先の親フォルダがありません: {target.parent}")
    body = dict(ids=ids, name=args.to or "photos", size=args.size, naming=args.naming,
                manifest=not args.no_manifest, context=context)
    request = ExportRequest.parse(body, config.export_max_items)

    def receive(response):
        def download(stream):
            for block in blocks(response):
                stream.write(block)
            try:
                with ZipFile(stream) as archive:
                    count = len(archive.infolist()) - (2 if request.manifest else 0)
            except BadZipFile as error:
                raise ValueError("書き出し API から完全な ZIP を受け取れませんでした") from error
            if count != len(ids):
                raise ValueError("書き出し API の ZIP の枚数が一致しません")
            return {"count": count, "skipped": []}
        return save_zip(zip_path, download)

    if zip_path is not None:
        result = request_server(work_dir, "export.zip", {}, body=body, receive=receive)
    elif dest is not None:
        result = request_server(work_dir, "export/cli-folder", {}, body={**body, "dest": str(dest)})
    else:
        result = request_server(work_dir, "export", {}, body=body)
    if result is None:
        with export_lock(work_dir), file_lock(work_dir / ".snapshots.lock", shared=True):
            local = local_app()
            with local.search_snapshot() as engines:
                export = Export(local, engines, request)
                if zip_path is not None:
                    result = save_zip(zip_path, lambda stream: export.zip(stream.write))
                else:
                    result = export.folder(dest)
    if args.json:
        print(json.dumps(result, ensure_ascii=True))
    else:
        print(f'{result.get("folder", result.get("zip"))}: {result["count"]} 枚')
        for item in result["skipped"]:
            print(f'{item["id"]}: {item["reason"]}', file=sys.stderr)


def main(argv=None, *, encoder_factory=None):
    parser = argparse.ArgumentParser(description="PCで写真を索引にし、日本語で検索")
    config_path, default_work = default_paths()
    parser.add_argument("--config", type=Path, default=config_path, help="設定ファイル")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="設定ファイルを作る")
    index = commands.add_parser("index", help="写真の索引を更新する")
    web = commands.add_parser("serve", help="検索画面と索引の自動更新を起動する")
    mcp = commands.add_parser("mcp", help="標準入出力の写真検索 MCP サーバーを起動する")
    mcp.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="設定ファイル")
    drive = commands.add_parser("drive", help="Google ドライブのログインを管理する")
    drive_actions = drive.add_subparsers(dest="drive_action", required=True)
    drive_login = drive_actions.add_parser("login", help="ブラウザーから読み取り専用でログインする")
    drive_logout = drive_actions.add_parser("logout", help="作業フォルダからトークンを削除する")
    photos = commands.add_parser("photos", help="Google フォトから写真を選び、索引に足す")
    photos_actions = photos.add_subparsers(dest="photos_action", required=True)
    photos_login = photos_actions.add_parser("login", help="Picker の読み取り権限でログインする")
    photos_logout = photos_actions.add_parser("logout", help="Picker のトークンを削除する")
    photos_pick = photos_actions.add_parser("pick", help="ブラウザーで選んだ写真を索引に足す")
    photos_list = photos_actions.add_parser("list", help="選んだ写真の記録数を表示する")
    photos_remove = photos_actions.add_parser("remove", help="選んだ写真を索引と記録から外す")
    photos_remove.add_argument("ids", nargs="*", metavar="ID", help="写真 ID（photos: は省略可）")
    photos_remove.add_argument("--all", action="store_true", help="選んだ写真をすべて外す")
    models = commands.add_parser("models", help="埋め込みモデルの確認")
    model_actions = models.add_subparsers(dest="model_action", required=True)
    model_list = model_actions.add_parser("list", help="登録と索引の状態を表示")
    model_check = model_actions.add_parser("check", help="手元のモデルを画像と文で確認")
    model_check.add_argument("name")
    search = commands.add_parser("search", help="文で写真を検索")
    search.add_argument("query")
    similar = commands.add_parser("similar", help="写真 ID から似た写真を検索")
    similar.add_argument("id")
    for command in (search, similar):
        selection = command.add_mutually_exclusive_group()
        selection.add_argument("--model")
        if command is search:
            selection.add_argument("--compare", metavar="a,b")
        command.add_argument("--top", type=positive_int, default=20)
        command.add_argument("--source", choices=("folder", "drive", "photos"))
        command.add_argument("--folder", metavar="ID", help="写真の入口の ID")
        command.add_argument("--date-from", metavar="YYYY-MM-DD")
        command.add_argument("--date-to", metavar="YYYY-MM-DD")
        command.add_argument("--json", action="store_true")
    export = commands.add_parser("export", help="選んだ写真をフォルダまたは ZIP に書き出す")
    selection = export.add_mutually_exclusive_group(required=True)
    selection.add_argument("--ids", help="写真 ID を1行ずつ並べたファイル（- は標準入力）")
    selection.add_argument("--query", help="検索結果の上位を書き出す検索文")
    export.add_argument("--top", type=positive_int, help="書き出す検索結果の上位件数（既定 20）")
    export.add_argument("--model")
    destination = export.add_mutually_exclusive_group(required=True)
    destination.add_argument("--to", help="export_dir の下に作るフォルダ名")
    destination.add_argument("--dest", type=Path, help="新しく作るフォルダのパス")
    destination.add_argument("--zip", type=Path, help="新しく作る ZIP のパス")
    export.add_argument("--size", choices=("original", "thumb"), default="original")
    export.add_argument("--naming", choices=("original", "date"), default="original")
    export.add_argument("--no-manifest", action="store_true")
    export.add_argument("--json", action="store_true")
    passphrase = commands.add_parser("passphrase", help="LAN 用の合言葉を作り直す")
    passphrase.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="設定ファイル")
    passphrase.add_argument("--reset", action="store_true", required=True, help="新しい合言葉で全セッションを無効にする")
    for command in (init, index, web, drive, drive_login, drive_logout, photos, photos_login,
                    photos_logout, photos_pick, photos_list, photos_remove, models, model_list, model_check,
                    search, similar, export):
        command.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="設定ファイル")
        command.add_argument("--work-dir", type=Path, default=argparse.SUPPRESS, help="データを保存する作業フォルダ")
    init.add_argument("--folder", type=Path, action="append", default=[], help="写真フォルダ（複数指定可）")
    for command in (index, web):
        command.add_argument("--download-model", action="store_true", help="初回にキャッシュにないモデルを取得する")
    web.add_argument("--lan", action="store_true", help="同じLANのスマホから接続できるようにする")
    args = parser.parse_args(argv)
    path = args.config.expanduser()
    try:
        if args.command == "init":
            work_dir = validate_work_dir(getattr(args, "work_dir", default_work))
            folders = tuple(str(folder.expanduser().resolve()) for folder in args.folder)
            save_config(path, with_passphrase(Config(str(work_dir), folders)), create=True)
            print(f"設定ファイル: {path}")
            print(DOWNLOAD_HINT)
            return
        config = load_config(path)
        if args.command == "passphrase":
            save_config(path, with_passphrase(replace(config, passphrase="")))
            print("合言葉を作り直しました。serve を起動し直して新しい URL を確認してください。")
            return
        work_dir = validate_work_dir(getattr(args, "work_dir", Path(config.work_dir)))
        if args.command == "mcp":
            from photosearch.mcp_server import create_server

            app = PhotoApp(config, work_dir, encoder_factory, config_path=path, read_only=True)
            create_server(app).run(transport="stdio")
            return
        if args.command == "export":
            export_command(args, config, work_dir, path, encoder_factory)
            return
        if args.command in ("models", "search", "similar"):
            app = PhotoApp(config, work_dir, encoder_factory, config_path=path, read_only=True)
            if args.command == "models":
                if args.model_action == "check":
                    if args.name not in app.specs:
                        raise ValueError(f"未登録のモデル: {args.name}")
                    encoder = app.encoder(args.name, config.device)
                    print(f"{args.name}: 読み込み成功、次元 {check_embeddings(encoder)}")
                else:
                    app.restore(load_encoder=False)
                    for row in app.statuses(app.engines):
                        state = "有効" if row["enabled"] else "無効"
                        print(f'{row["name"]}\t{row["kind"]}\t{state}\t{row["generation"] or "-"}'
                              f'\t{row["count"]} 枚\t選び直し待ち {row["reselect_pending"]} 枚')
                return
            params = {"top": args.top}
            params.update({key: getattr(args, key) for key in FILTER_KEYS if getattr(args, key) is not None})
            if getattr(args, "compare", None) is None:
                params["model"] = config.search_model if args.model is None else args.model
            if args.command == "search":
                params["q"] = args.query
                if args.compare is not None:
                    params["compare"] = args.compare
            else:
                params["id"] = args.id
            data = request_server(work_dir, args.command, params)
            if data is None:
                app.restore(load_encoder=False)
                data = query_response(args.command, params, app.engines, work_dir, app.roots,
                                      config.search_model, config.search_max_top, saved_encoder=app.saved_encoder)
            if args.json:
                print(json.dumps(data, ensure_ascii=True))
            else:
                for rows in data["results"].values():
                    for row in rows:
                        print(row["rank"], row["id"], row["taken_at"] or "-", row["source"], row["score"],
                              row["location"], sep="\t")
            return
        if args.command == "drive":
            secret, token = drive_paths(config, work_dir, path.parent)
            if args.drive_action == "login":
                login(secret, token)
                print("Google ドライブにログインしました。")
            else:
                token.unlink(missing_ok=True)
                print("Google ドライブのトークンを削除しました。")
            return
        if args.command == "photos":
            action = args.photos_action
            if action in ("login", "logout", "list"):
                secret, token = photos_paths(config, work_dir, path.parent)
                if action == "list":
                    print(f"Google フォトの選択記録 {len(PhotosPickerSource(work_dir, token).records())} 枚")
                    return
                work_dir.mkdir(parents=True, exist_ok=True)
                with file_lock(work_dir / ".photos-picker.lock", blocking=False) as acquired:
                    if not acquired:
                        raise PickerBusy("別の操作が Google フォトを使用中です")
                    if action == "login":
                        login(secret, token, scope=PICKER_SCOPE, service="Google フォト")
                        print("Google フォトにログインしました。")
                    else:
                        token.unlink(missing_ok=True)
                        print("Google フォトのトークンを削除しました。")
                return
            app = PhotoApp(config, work_dir, encoder_factory, config_path=path)
            if action == "remove":
                if args.all == bool(args.ids) or any(not name.removeprefix(PREFIX) for name in args.ids):
                    raise ValueError("外す写真の ID、または --all を指定してください")
                ids = None if args.all else {name.removeprefix(PREFIX) for name in args.ids}
                print(f"Google フォトの選択記録から {app.remove_picker(ids)} 枚を外しました。")
                return
            try:
                uri = app.start_picker()
                print(uri, flush=True)
                try:
                    if not webbrowser.open(uri):
                        print("表示した URL をブラウザーで開いてください。", file=sys.stderr)
                except webbrowser.Error:
                    print("表示した URL をブラウザーで開いてください。", file=sys.stderr)
                app.picker_worker.join()
            except KeyboardInterrupt:
                app.stop.set()
                if app.picker_worker is not None:
                    app.picker_worker.join()
                parser.exit(130, "Google フォトの選択を中断しました。\n")
            status = app.picker_status
            if status["state"] == "failed":
                raise RuntimeError(status["error"])
            print(f"索引に {status['added']} 枚を追加。動画 {status['videos']} 件をスキップ。")
            if status["skipped"]:
                print(f"読み込めない写真 {status['skipped']} 枚。{status['error']}", file=sys.stderr)
            return
        if args.command == "serve" and (args.lan or config.lan):
            if not config.passphrase:
                config = with_passphrase(config)
                save_config(path, config)
            config = replace(config, lan=True)
        print(DOWNLOAD_HINT, flush=True)
        app = PhotoApp(config, work_dir, encoder_factory, config_path=path, download=args.download_model)
        if args.command == "index":
            app.update()
        else:
            serve(app)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"写真検索: {error}\n")


if __name__ == "__main__":
    main()
