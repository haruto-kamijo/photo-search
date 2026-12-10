"""Locations of legacy and versioned indexes."""

import re

from photosearch.models import MODEL_NAME, MODELS
from photosearch.paths import is_link, require_unlinked

INDEX_FILES = ("embeddings.npy", "index.jsonl", "meta.json")
GENERATION = re.compile(r"[a-f0-9]{64}")


def model_folder(work_dir, key):
    if not MODEL_NAME.fullmatch(key):
        raise ValueError(f"不正なモデル名: {key}")
    root = work_dir if key in MODELS else require_unlinked(work_dir / "model-indexes")
    return require_unlinked(root / key)


def generation_folder(base, generation):
    if not GENERATION.fullmatch(generation):
        raise ValueError("索引の世代の形式が不正です")
    return require_unlinked(require_unlinked(base / "generations") / generation)


def active_folder(base):
    try:
        generation = require_unlinked(base / ".active").read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return base
    return generation_folder(base, generation)


def has_index(folder):
    return require_unlinked(folder / ".pending").exists() or any((folder / name).exists() for name in INDEX_FILES)


def saved_models(work_dir):
    return {key for key, _ in saved_folders(work_dir)}


def saved_folders(work_dir):
    keys = set(MODELS)
    custom = require_unlinked(work_dir / "model-indexes")
    if custom.is_dir():
        keys.update(
            path.name for path in custom.iterdir()
            if MODEL_NAME.fullmatch(path.name) and path.is_dir() and not is_link(path)
        )
    for key in sorted(keys):
        base = model_folder(work_dir, key)
        if has_index(base):
            yield key, base
        generations = require_unlinked(base / "generations")
        if generations.is_dir():
            for path in sorted(generations.iterdir()):
                if GENERATION.fullmatch(path.name) and has_index(require_unlinked(path)):
                    yield key, path
