"""Configured image and text encoders and their index identities."""

from dataclasses import asdict, dataclass
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import sys
from threading import Lock

import numpy as np
from PIL import Image

DEVICES = ("auto", "cuda", "mps", "cpu")
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class ModelSpec:
    kind: str = "sentence-transformers"
    repo: str = ""
    revision: str = ""
    query_prompt: str = ""
    query_prompt_name: str = ""
    image_prompt: str = ""
    trust_remote_code: bool = False
    factory: str = ""

    @classmethod
    def parse(cls, name, values):
        if not MODEL_NAME.fullmatch(name) or not isinstance(values, dict):
            raise ValueError(f"モデルの定義が不正です: {name}")
        try:
            spec = cls(**values)
        except TypeError as error:
            raise ValueError(f"モデルの設定項目が不正です: {name}") from error
        if any(type(value) is not type(getattr(cls(), key)) for key, value in asdict(spec).items()):
            raise ValueError(f"モデルの設定値の型が不正です: {name}")
        if spec.kind == "sentence-transformers":
            if not spec.repo or spec.factory or (spec.query_prompt and spec.query_prompt_name):
                raise ValueError(f"repo と検索プロンプトの指定を確認してください: {name}")
        elif spec.kind == "python":
            if not re.fullmatch(r"[\w.]+:[\w.]+", spec.factory) or any(
                (spec.repo, spec.query_prompt, spec.query_prompt_name, spec.image_prompt, spec.trust_remote_code)
            ):
                raise ValueError(f"Python モデルは factory と任意の revision を指定してください: {name}")
        else:
            raise ValueError(f"不明なモデルの種類: {spec.kind}")
        return spec


MODELS = {
    "gemma": ModelSpec(repo="google/embeddinggemma-2", query_prompt_name="SearchQuery",
                       revision="f9972ac22e696a105c482202646979e33e4b5a1e"),
    "clipstral": ModelSpec(repo="mistralai/Mistral-Multimodal-Embed-1B", trust_remote_code=True,
                           revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"),
}


def model_registry(config):
    return MODELS | {name: ModelSpec.parse(name, values) for name, values in config.models.items()}


def snapshot_for(spec, revision=None, *, download=False):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    revision = revision or spec.revision or None
    try:
        snapshot = snapshot_download(spec.repo, revision=revision, local_files_only=True)
        if not (Path(snapshot) / "modules.json").is_file():
            raise LocalEntryNotFoundError("モデルの modules.json がありません")
    except OSError as error:
        if not download:
            raise RuntimeError(f"{spec.repo} ({revision or 'main'}) を手元のキャッシュから読み込めません") from error
        snapshot = snapshot_download(spec.repo, revision=revision)
    return snapshot


def check_embeddings(encoder):
    # Import here so the model registry stays independent of the index reader.
    from photosearch.search import normalize

    with Image.new("RGB", (32, 32), (128, 64, 32)) as image:
        images = normalize(encoder.encode_images([image]))
    texts = normalize(encoder.encode_texts(["写真"], encoder.meta["query_prompt"]))
    if images.shape != texts.shape or images.shape != (1, encoder.meta["dimension"]):
        raise ValueError("画像と文の埋め込み次元が一致しません")
    return images.shape[1]


class PhotoEncoder:
    def __init__(self, key, device="auto", revision=None, download=False, *, spec=None):
        spec = spec or MODELS[key]
        self.lock = Lock()
        self.kind = spec.kind
        if spec.kind == "python":
            module, factory = spec.factory.split(":")
            try:
                create = import_module(module)
                for attribute in factory.split("."):
                    create = getattr(create, attribute)
            except (ImportError, AttributeError) as error:
                raise ValueError(f"{key}: factory {spec.factory} を読み込めません: {error}") from error
            if not callable(create):
                raise ValueError(f"{key}: factory は呼び出し可能である必要があります")
            self.model = create()
            if not all(callable(getattr(self.model, name, None)) for name in ("encode_images", "encode_texts")):
                raise ValueError(f"{key}: encode_images と encode_texts が必要です")
            revision = revision or spec.revision or str(getattr(self.model, "revision", spec.factory))
            with Image.new("RGB", (32, 32), (128, 64, 32)) as image:
                encoded = np.asarray(self.model.encode_images([image]))
            if encoded.ndim != 2 or encoded.shape[0] != 1 or not encoded.shape[1]:
                raise ValueError(f"{key}: 画像埋め込みの形状が不正です")
            dimension = encoded.shape[1]
            model_id, resize, query_prompt = spec.factory, "model_default", ""
        else:
            from sentence_transformers import SentenceTransformer
            import torch

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("この環境ではCUDAを使用できません")
            if device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("この環境ではMPSを使用できません")
            snapshot = snapshot_for(spec, revision, download=download)
            revision = Path(snapshot).name
            model_id = spec.repo
            print(f"{key}: {revision} を {device} で読み込み中", file=sys.stderr, flush=True)
            def load():
                return SentenceTransformer(
                    model_id, revision=revision, local_files_only=True,
                    trust_remote_code=spec.trust_remote_code, device=device,
                    model_kwargs={"dtype": torch.float32},
                )
            try:
                self.model = load()
            except OSError as error:
                if not download:
                    raise RuntimeError(f"{model_id} ({revision}) のモデルファイルを読み込めません: {error}") from error
                from huggingface_hub import snapshot_download
                snapshot_download(model_id, revision=revision)
                self.model = load()
            resize = "model_default"
            if model_id == MODELS["clipstral"].repo:
                self.model[0].processor.image_processor.use_cv2_resize = False
                resize = "torchvision_bicubic_antialias"
            dimension_method = getattr(self.model, "get_embedding_dimension", None)
            if dimension_method is None:
                dimension_method = self.model.get_sentence_embedding_dimension
            dimension = dimension_method()
            if dimension is None:
                with Image.new("RGB", (32, 32), (128, 64, 32)) as image:
                    encoded = np.asarray(self._encode([image], spec.image_prompt))
                if encoded.ndim != 2 or encoded.shape[0] != 1 or not encoded.shape[1]:
                    raise ValueError(f"{key}: モデルから埋め込み次元を取得できません")
                dimension = encoded.shape[1]
            try:
                query_prompt = self.model.prompts[spec.query_prompt_name] if spec.query_prompt_name else spec.query_prompt
            except KeyError:
                raise ValueError(f"{key}: query_prompt_name がモデルにありません: {spec.query_prompt_name}") from None
        self.meta = {
            "model": model_id, "revision": revision, "device": device, "dimension": dimension,
            "image_prompt": spec.image_prompt, "query_prompt_name": spec.query_prompt_name or None,
            "image_resize": resize, "query_prompt": query_prompt, "normalization": "L2", "dtype": "float32",
        }

    def _encode(self, inputs, prompt):
        return self.model.encode(
            inputs, prompt=prompt, batch_size=len(inputs), show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True,
        )

    def encode_images(self, images):
        with self.lock:
            if self.kind == "python":
                return self.model.encode_images(images)
            return self._encode(images, self.meta["image_prompt"])

    def encode_texts(self, texts, prompt):
        with self.lock:
            if self.kind == "python":
                return self.model.encode_texts(texts)
            return self._encode(texts, prompt)


def image_preprocessing(embed_edge, thumb_edge, picker_thumb_edge):
    return {"pipeline": "exif-rgb-lanczos-v1",
            "folder_jpeg_input": embed_edge == thumb_edge,
            "picker_jpeg_input": embed_edge == picker_thumb_edge}


def generation_meta(key, meta, spec, embed_edge, preprocessing=None):
    signature = {field: meta.get(field) for field in (
        "model", "revision", "dimension", "image_prompt", "image_resize",
        "query_prompt_name", "query_prompt", "normalization", "dtype",
    )}
    signature.update(name=key, embed_edge=embed_edge, preprocessing=(
        preprocessing or image_preprocessing(embed_edge, 1024, 512)
    ))
    if spec is not None:
        signature["spec"] = asdict(spec) | {"revision": meta["revision"]}
    encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
    return {"generation": hashlib.sha256(encoded).hexdigest(), "generation_settings": signature,
            "embed_edge": embed_edge}
