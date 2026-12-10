"""Offline model adapters and cosine search over a photo index."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path

from photosearch.models import DEVICES, MODELS, ModelSpec, PhotoEncoder
from photosearch.lock import file_lock
from photosearch.paths import require_unlinked, thumbnail_path
from photosearch.storage import INDEX_FILES, active_folder, has_index, model_folder

import numpy as np

WORK_DIR = Path("~/Playground/_shared/models/try-photo-search")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1以上を指定してください")
    return number


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("埋め込みは2次元の配列である必要があります")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("有限で長さが0より大きい埋め込みが必要です")
    return vectors / lengths


@dataclass
class PhotoIndex:
    rows: list
    embeddings: np.ndarray
    meta: dict


class IndexReadError(ValueError):
    """The saved index files cannot be loaded together."""


def read_index(folder):
    try:
        index = PhotoIndex(
            read_jsonl(require_unlinked(folder / "index.jsonl")),
            np.load(require_unlinked(folder / "embeddings.npy"), allow_pickle=False),
            json.loads(require_unlinked(folder / "meta.json").read_text(encoding="utf-8")),
        )
        if index.embeddings.shape != (len(index.rows), index.meta["dimension"]):
            raise ValueError("索引と埋め込みの形状が一致しません")
    except (OSError, ValueError, KeyError, TypeError, EOFError) as error:
        raise IndexReadError(f"索引を読み込めません（{folder}）: {error}") from error
    return index


def load_folder(folder):
    lock = require_unlinked(folder / ".lock")

    def read():
        if require_unlinked(folder / ".pending").exists():
            raise IndexReadError("索引の更新が中断されています。index を再実行してください")
        return read_index(folder)

    # Old indexes can lack a lock file. Readers never create one or recover a pending write.
    if not lock.exists():
        try:
            index = read()
        except IndexReadError:
            if not lock.exists():
                raise
        else:
            if not lock.exists():
                return index
    with file_lock(lock, shared=True, readonly=True):
        return read()


def load_index(work_dir, key):
    return load_folder(active_folder(model_folder(work_dir.expanduser().resolve(), key)))


def encoder_from_index(key, device, meta, factory=PhotoEncoder):
    spec = meta.get("generation_settings", {}).get("spec")
    if spec and factory is PhotoEncoder:
        return factory(key, device, revision=meta["revision"], spec=ModelSpec.parse(key, spec))
    return factory(key, device, revision=meta["revision"])


def open_indexes(work_dir, keys, device, encoder_factory=PhotoEncoder, *, saved_encoder=None, load_encoder=True):
    work_dir = work_dir.expanduser().resolve()
    indexes = {}
    for key in keys:
        folder = active_folder(model_folder(work_dir, key))
        if not has_index(folder):
            continue
        index = load_folder(folder)
        for row in index.rows:
            if thumbnail_path(work_dir, row.get("thumbnail")) is None:
                row["thumbnail"] = ""
        encoder = None
        if load_encoder:
            encoder = (saved_encoder(key, index.meta) if saved_encoder else
                       encoder_from_index(key, device, index.meta, encoder_factory))
            validate_compatibility(index.meta, encoder.meta)
        indexes[key] = SearchEngine(index, encoder)
    return indexes


def photo_id(path):
    if path.startswith(("drive:", "photos:")):
        return path
    digest = hashlib.sha256(("folder\0" + path).encode("utf-8", "surrogateescape")).hexdigest()
    return "folder:" + digest


def folder_id(root):
    return hashlib.sha256(("root\0" + str(root)).encode("utf-8", "surrogateescape")).hexdigest()


def photo_source(path):
    prefix = path.split(":", 1)[0]
    return prefix if prefix in ("drive", "photos") else "folder"


def photo_root(path, roots):
    local = Path(path)
    return max((root for root in roots if local.is_relative_to(root)),
               key=lambda root: len(root.parts), default=None)


def public_photo(row, roots):
    path = row["path"]
    source = photo_source(path)
    root = photo_root(path, roots) if source == "folder" else None
    location = (Path(root.name) / Path(path).relative_to(root)).as_posix() if root else (
        Path(path).name if source == "folder" else row.get("filename") or path
    )
    return {
        "id": photo_id(path), "source": source, "location": location, "taken_at": row.get("taken_at"),
        "rank": row["rank"], "score": row["score"], "thumbnail": row.get("thumbnail", ""),
        **({"folder_id": folder_id(root)} if root else {}),
        **{key: row[key] for key in ("filename", "web_view_link") if key in row},
    }


def validate_compatibility(saved, current):
    for field in ("model", "revision", "dimension", "image_prompt", "image_resize",
                  "query_prompt_name", "query_prompt", "normalization", "dtype"):
        if saved.get(field) != current.get(field):
            raise ValueError(f"索引とモデルの {field} が一致しません。別の作業フォルダで索引を作り直してください")


@dataclass
class SearchEngine:
    index: PhotoIndex
    encoder: object

    def search(self, query, top=None, *, matches=None):
        if not self.index.rows:
            return []
        query_vector = normalize(self.encoder.encode_texts([query], self.index.meta["query_prompt"]))
        if query_vector.shape != (1, self.index.embeddings.shape[1]):
            raise ValueError("検索文と写真の埋め込み次元が一致しません")
        return self.rank(query_vector[0], top, matches=matches)

    def similar(self, identity, top, *, matches=None):
        for i, row in enumerate(self.index.rows):
            if photo_id(row["path"]) == identity:
                return self.rank(self.index.embeddings[i], top, exclude=i, matches=matches)
        raise ValueError("この世代の索引に写真の埋め込みがありません")

    def rank(self, vector, top, *, exclude=None, matches=None):
        scores = self.index.embeddings @ vector
        candidates = np.arange(len(scores)) if matches is None else np.array(
            [i for i, row in enumerate(self.index.rows) if matches(row)], dtype=np.intp
        )
        order = (i for i in candidates[np.argsort(-scores[candidates], kind="stable")] if i != exclude)
        return [
            {**self.index.rows[row], "rank": rank, "score": float(scores[row])}
            for rank, row in enumerate(islice(order, top), start=1)
        ]


def main():
    parser = argparse.ArgumentParser(description="日本語の文で写真を検索")
    parser.add_argument("query")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--model", choices=MODELS, default="gemma")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--top", type=positive_int, default=10)
    args = parser.parse_args()
    engines = open_indexes(args.work_dir, [args.model], args.device)
    if not engines:
        parser.error(f"{args.model}の索引を先に作ってください")
    for row in engines[args.model].search(args.query, args.top):
        print(f"{row['rank']:>3} {row['score']:.6f} {row['path']}")


if __name__ == "__main__":
    main()
