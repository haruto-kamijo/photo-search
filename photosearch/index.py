"""Build and incrementally update photo indexes."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from PIL import Image

from photosearch.lock import file_lock
from photosearch.models import generation_meta, image_preprocessing
from photosearch.storage import active_folder, generation_folder, has_index, model_folder, saved_folders
from photosearch.paths import THUMB_NAME, in_checkout, is_link, replace_text, require_unlinked, thumbnail_path
from photosearch.sources import FolderSource, PhotoMissing
from photosearch.search import (
    DEVICES, INDEX_FILES, MODELS, WORK_DIR, IndexReadError, PhotoEncoder, normalize, positive_int,
    read_index, read_jsonl, validate_compatibility,
)

THUMB_EDGE = 1024


def version_columns(photo):
    if photo.version.keys() == {"size", "mtime_ns"}:
        return photo.version
    return {"source_version": photo.version}


def prepare_photo(source, photo, path, embed_edge, thumb_edge):
    stamp = version_columns(photo)
    if "source_version" not in stamp:
        fingerprint = f"{photo.id}\0{stamp['size']}\0{stamp['mtime_ns']}"
    else:
        fingerprint = f"{photo.id}\0{json.dumps(stamp, sort_keys=True)}"
    if (embed_edge, thumb_edge) != (THUMB_EDGE, THUMB_EDGE):
        fingerprint += f"\0{embed_edge}\0{thumb_edge}"
    digest = hashlib.sha256(fingerprint.encode("utf-8", "surrogateescape")).hexdigest()
    destination = path / f"{digest}.jpg"
    opened = source.embedding_image(photo, embed_edge)
    image = opened.image
    try:
        with image.copy() as display:
            display.thumbnail((thumb_edge, thumb_edge), Image.Resampling.LANCZOS)
            with NamedTemporaryFile(dir=require_unlinked(path), delete=False) as temporary:
                staged = Path(temporary.name)
                try:
                    display.save(temporary, format="JPEG", quality=90)
                    temporary.close()
                    staged.replace(destination)
                finally:
                    staged.unlink(missing_ok=True)
        row = {
            "path": photo.id, "thumbnail": f"thumbs/{destination.name}",
            "taken_at": opened.taken_at, "embed_edge": embed_edge, "thumb_edge": thumb_edge,
            **stamp, **(photo.metadata or {}),
        }
        if opened.route:
            row["drive_image_source"] = opened.route
        elif embed_edge == thumb_edge:
            # Keep the existing local JPEG input at equal sizes.
            image.close()
            image = Image.open(destination)
        return row, image
    except BaseException:
        image.close()
        raise


def reusable_photo(row, photo, work_dir, embed_edge, thumb_edge):
    if row is None or row.get("embed_edge", THUMB_EDGE) != embed_edge or row.get("thumb_edge", THUMB_EDGE) != thumb_edge:
        return False
    if any(row.get(key) != value for key, value in version_columns(photo).items()):
        return False
    path = thumbnail_path(work_dir, row.get("thumbnail"))
    return path is not None and path.is_file()


def finish_pending(folder):
    pending = require_unlinked(folder / ".pending")
    if pending.exists():
        for name in INDEX_FILES:
            staged = pending / name
            if staged.exists():
                staged.replace(folder / name)
        pending.rmdir()


def save_index(folder, rows, matrix=None, meta=None):
    # Publish the staged update as a unit. The next writer can finish it after interruption.
    with TemporaryDirectory(dir=folder) as temporary:
        staged = Path(temporary)
        with (staged / "index.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        if meta is not None:
            with (staged / "meta.json").open("w", encoding="utf-8") as stream:
                json.dump(meta, stream, ensure_ascii=False, indent=2)
            np.save(staged / "embeddings.npy", matrix, allow_pickle=False)
        with file_lock(folder / ".lock"):
            staged.rename(folder / ".pending")
            finish_pending(folder)


def build_indexes(root, work_dir, keys, device="auto", batch_size=8, limit=None, encoder_factory=PhotoEncoder):
    root = root.expanduser().resolve()
    work_dir = validate_work_dir(work_dir)
    if work_dir.is_relative_to(root):
        raise ValueError("作業フォルダは写真のフォルダの外に指定してください")
    source = FolderSource(root, suffixes={".jpg", ".jpeg"}, limit=limit)
    return update_indexes([source], work_dir, keys, device, batch_size, encoder_factory)


def validate_work_dir(work_dir):
    work_dir = work_dir.expanduser().resolve()
    if in_checkout(work_dir):
        raise ValueError("作業フォルダはPoCの外に指定してください")
    return work_dir


def cleanup_thumbnails(work_dir):
    # Call with the work directory's writer lock held.
    with file_lock(work_dir / ".snapshots.lock", blocking=False) as acquired:
        if not acquired:
            return
        referenced = set()
        for _, folder in saved_folders(work_dir):
            if (folder / ".pending").exists():
                return
            try:
                rows = read_jsonl(require_unlinked(folder / "index.jsonl"))
            except FileNotFoundError:
                if any((folder / name).exists() for name in INDEX_FILES):
                    raise
                continue
            for row in rows:
                path = thumbnail_path(work_dir, row.get("thumbnail"))
                if path is not None:
                    referenced.add(path.name)
        thumbs = require_unlinked(work_dir / "thumbs")
        for path in thumbs.iterdir() if thumbs.is_dir() else ():
            if THUMB_NAME.fullmatch(path.name) and path.name not in referenced and not is_link(path) and path.is_file():
                path.unlink(missing_ok=True)


def collect_inventory(sources, locks):
    inventory, complete, failed = {}, [], {}
    for source in sources:
        if close := getattr(source, "close", None):
            locks.callback(close)
        try:
            photos = list(source.photos())
        except (OSError, ValueError, RuntimeError) as error:
            failed[source] = error
            continue
        complete.append(source)
        for photo in photos:
            inventory.setdefault(photo.id, (source, photo))
    return inventory, complete, failed


class IndexUpdate:
    def __init__(self, key, folder, index, *, spec=None, embed_edge=THUMB_EDGE, preprocessing=None):
        self.key = key
        self.folder = folder
        self.index = index
        self.rows = {row["path"]: row for row in index.rows} if index else {}
        self.vectors = dict(zip(self.rows, index.embeddings)) if index else {}
        self.meta = dict(index.meta) if index else None
        self.encoder = None
        self.changed = False
        self.metadata_changed = False
        self.spec = spec
        self.embed_edge = embed_edge
        self.preprocessing = preprocessing

    def update_metadata(self, photo):
        row = self.rows[photo.id]
        metadata = photo.metadata or {}
        if any(key not in row or row[key] != value for key, value in metadata.items()):
            self.rows[photo.id] = row | metadata
            self.metadata_changed = True

    def encode(self, rows, inputs, factory, device):
        if self.encoder is None:
            self.encoder = factory(self.key, device, revision=self.meta["revision"] if self.meta else None)
            meta = dict(self.encoder.meta)
            devices = {meta["device"]}
            if self.meta:
                validate_compatibility(self.meta, meta)
                devices.update(self.meta.get("devices", [self.meta["device"]]))
            self.meta = (self.meta or {}) | meta | {"devices": sorted(devices)}
        encoded = normalize(self.encoder.encode_images(inputs))
        if encoded.shape != (len(rows), self.meta["dimension"]):
            raise ValueError(f"{self.key}の画像埋め込みの形状が想定と一致しません")
        for row, vector in zip(rows, encoded):
            self.rows[row["path"]] = row
            self.vectors[row["path"]] = vector
        self.changed = True

    def publish(self, removed, factory, device, create_empty):
        ordered = sorted(self.rows.keys() - removed)
        if self.meta is None:
            if not create_empty:
                return
            meta = dict(factory(self.key, device, revision=None).meta)
            self.meta = meta | {"devices": [meta["device"]]}
        if not self.meta.get("generation"):
            if self.index is None:
                generation = generation_meta(self.key, self.meta, self.spec, self.embed_edge, self.preprocessing)
            else:
                builtin = MODELS.get(self.key)
                legacy_spec = builtin if builtin and builtin.repo == self.meta["model"] else self.spec
                generation = legacy_generation(self.key, self.index, legacy_spec)
            self.meta.update(generation)
            self.changed = True
        if not self.changed and not (self.rows.keys() & removed):
            if self.metadata_changed:
                # Keep the saved row order aligned with the existing matrix.
                save_index(self.folder, self.rows.values())
                print(f"{self.key}: 索引のメタデータを更新（{len(ordered)}枚）", file=sys.stderr)
            else:
                print(f"{self.key}: 追加・更新なし（{len(ordered)}枚）", file=sys.stderr)
            return
        rows = [self.rows[name] for name in ordered]
        routes = Counter(row["drive_image_source"] for row in rows if "drive_image_source" in row)
        if routes or "drive_image_sources" in self.meta or (self.index and "drive_image_sources" in self.index.meta):
            self.meta["drive_image_sources"] = {route: routes[route] for route in ("thumbnail", "original")}
        matrix = (np.stack([self.vectors[name] for name in ordered]) if ordered else
                  np.empty((0, self.meta["dimension"]), dtype=np.float32))
        self.folder.mkdir(parents=True, exist_ok=True)
        save_index(self.folder, rows, matrix, self.meta)
        print(f"{self.key}: 索引に{len(ordered)}枚", file=sys.stderr)


def writer_index(folder):
    if not has_index(folder):
        return None
    with file_lock(folder / ".lock"):
        finish_pending(folder)
        return read_index(folder)


def legacy_generation(key, index, spec):
    edge = index.meta.get("embed_edge", next((r.get("embed_edge", THUMB_EDGE) for r in index.rows), THUMB_EDGE))
    local_edge = next((r.get("thumb_edge", THUMB_EDGE) for r in index.rows
                       if Path(r["path"]).is_absolute()), THUMB_EDGE)
    picker_edge = next((r.get("thumb_edge", 512) for r in index.rows
                        if r["path"].startswith("photos:")), 512)
    return generation_meta(key, index.meta, spec, edge, image_preprocessing(edge, local_edge, picker_edge))


def index_target(work_dir, key, old, spec, embed_edge, preprocessing, factory, device):
    base = model_folder(work_dir, key)
    active = active_folder(base)
    options = {"spec": spec, "embed_edge": embed_edge, "preprocessing": preprocessing}
    if old is None:
        return IndexUpdate(key, active, None, **options), None
    if "generation" not in old.meta:
        # Legacy generations already contain compatible vectors. Use their saved
        # revision/prompt and infer the edge from the rows, without re-encoding.
        legacy_spec = MODELS.get(key) if spec is not None else None
        old.meta.update(legacy_generation(key, old, legacy_spec))
        with file_lock(active / ".lock"):
            replace_text(active / "meta.json", json.dumps(old.meta, ensure_ascii=False, indent=2))
    settings = old.meta["generation_settings"]
    expected = generation_meta(key, old.meta, spec, embed_edge, preprocessing)["generation_settings"]
    spec_matches = spec is None or (
        expected["spec"] == settings.get("spec") and (not spec.revision or spec.revision == old.meta["revision"])
    )
    if spec_matches and settings["embed_edge"] == embed_edge and settings["preprocessing"] == preprocessing:
        return IndexUpdate(key, active, old, **options), None

    encoder = factory(key, device, revision=None)
    meta = dict(encoder.meta, devices=[encoder.meta["device"]])
    meta.update(generation_meta(key, meta, spec, embed_edge, preprocessing))
    if meta["generation"] == old.meta["generation"]:
        return IndexUpdate(key, active, old, **options), None
    # The legacy folder can itself be the desired generation when reverting settings.
    legacy = writer_index(base) if base != active else None
    folder = (base if legacy and legacy.meta.get("generation") == meta["generation"]
              else generation_folder(base, meta["generation"]))
    saved = writer_index(folder)
    target = IndexUpdate(key, folder, saved, **options)
    target.encoder = encoder
    target.meta = target.meta or meta
    target.changed = saved is None
    return target, active


def update_indexes(sources, work_dir, keys, device="auto", batch_size=8,
                   encoder_factory=PhotoEncoder, prune=None, progress=lambda i, n: None,
                   create_empty=True, publish=None, embed_edge=THUMB_EDGE, thumb_edge=THUMB_EDGE,
                   refresh=True, specs=None, scope=None, partial=False, picker_thumb_edge=512):
    work_dir = validate_work_dir(work_dir)
    thumbs = require_unlinked(work_dir / "thumbs")
    for key in {*MODELS, *keys}:
        model_folder(work_dir, key)
    work_dir.mkdir(parents=True, exist_ok=True)
    skipped = {}
    preprocessing = image_preprocessing(embed_edge, thumb_edge, picker_thumb_edge)
    with file_lock(work_dir / ".index-writer.lock"), ExitStack() as locks:
        require_unlinked(thumbs).mkdir(exist_ok=True)
        removed_scope, save_scope = scope() if scope else (lambda _: False, None)
        stored = {}
        for key, folder in saved_folders(work_dir):
            with file_lock(folder / ".lock"):
                finish_pending(folder)
                try:
                    rows = read_jsonl(require_unlinked(folder / "index.jsonl"))
                except (OSError, ValueError) as error:
                    raise IndexReadError(f"索引を読み込めません（{folder}）: {error}") from error
            stored[folder] = key, rows
        inventory, complete, failed = collect_inventory(sources, locks)
        indexes, switches = [], {}
        for key in sorted(keys):
            base = model_folder(work_dir, key)
            active = active_folder(base)
            old = writer_index(active) if active in stored else None
            spec = specs.get(key) if specs else MODELS.get(key) if encoder_factory is PhotoEncoder else None
            if not refresh:
                if old is not None:
                    indexes.append(IndexUpdate(key, active, old))
                continue
            target, previous = index_target(work_dir, key, old, spec, embed_edge, preprocessing, encoder_factory, device)
            indexes.append(target)
            if previous is not None:
                switches[target] = old
        known = {row["path"] for _, rows in stored.values() for row in rows}
        removed = {
            name for name in known - inventory.keys()
            if (prune is None or prune(name))
            and (removed_scope(name) or any(source.owns(name) for source in complete))
            and not any(source.owns(name) for source in failed)
        }
        candidates = list(inventory.items()) if refresh else []
        count = len(candidates)
        progress(0, count)
        print(f"写真候補: {count}枚", file=sys.stderr)

        for start in range(0, count, batch_size):
            batch = candidates[start:start + batch_size]
            with ExitStack() as images:
                pending = {index: ([], []) for index in indexes}
                for name, (source, photo) in batch:
                    display_edge = getattr(source, "thumb_edge", thumb_edge)
                    needed = []
                    for index in indexes:
                        if reusable_photo(index.rows.get(name), photo, work_dir, embed_edge, display_edge):
                            index.update_metadata(photo)
                        else:
                            needed.append(index)
                    if not needed:
                        continue
                    try:
                        row, image = prepare_photo(source, photo, thumbs, embed_edge, display_edge)
                    except PhotoMissing:
                        if not any(other.owns(name) for other in failed):
                            removed.add(name)
                        continue
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                        skipped[name] = error
                        continue
                    images.enter_context(image)
                    for index in needed:
                        rows, inputs = pending[index]
                        rows.append(row)
                        inputs.append(image)
                for index, (rows, inputs) in pending.items():
                    if rows:
                        index.encode(rows, inputs, encoder_factory, device)
            progress(start + len(batch), count)

        for index in indexes:
            index.publish(removed, encoder_factory, device, create_empty and not failed)
            if index not in switches or failed or partial:
                continue
            old_paths = {row["path"] for row in switches[index].rows}
            unresolved = (old_paths - index.rows.keys() | (old_paths & skipped.keys())) - removed
            if any(not name.startswith("photos:") for name in unresolved):
                continue
            base = model_folder(work_dir, index.key)
            pointer = require_unlinked(base / ".active")
            if index.folder == base:
                pointer.unlink(missing_ok=True)
            else:
                replace_text(pointer, index.meta["generation"] + "\n")
        updated = {index.folder for index in indexes}
        for folder, (key, rows) in stored.items():
            if folder not in updated and any(row["path"] in removed for row in rows):
                saved = writer_index(folder)
                IndexUpdate(key, folder, saved).publish(removed, encoder_factory, device, False)
        for source in complete:
            if commit := getattr(source, "commit_inventory", None):
                commit(removed)
        if save_scope:
            save_scope()
        if publish is None:
            cleanup_thumbnails(work_dir)
        else:
            publish()
    print(f"読み飛ばし: {len(skipped)}枚", file=sys.stderr)
    for name, error in skipped.items():
        print(f"  {name}: {error}", file=sys.stderr)
    if failed:
        raise RuntimeError("一覧を取得できなかったソース: " + " / ".join(map(str, failed.values())))
    return skipped


def main():
    parser = argparse.ArgumentParser(description="JPEGの縮小版と検索用の索引を作成")
    parser.add_argument("photos", type=Path)
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--limit", type=positive_int)
    args = parser.parse_args()
    keys = MODELS if args.model == "both" else [args.model]
    build_indexes(args.photos, args.work_dir, keys, args.device, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
