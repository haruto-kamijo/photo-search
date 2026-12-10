from photosearch.search import photo_id
from io import BytesIO
from itertools import combinations
import json
import os

import numpy as np
from PIL import Image
import pytest

from eval.measure import evaluate, random_metrics
from photosearch.index import build_indexes
from photosearch.search import load_index, open_indexes
from photosearch.server import load_labels, load_queries, PhotoHandler, save_labels


class FakeEncoder:
    def __init__(self, seen):
        self.seen = seen
        self.meta = {
            "model": "fake", "revision": "test", "device": "cpu", "dimension": 2,
            "image_prompt": "", "query_prompt_name": "SearchQuery", "query_prompt": "テスト: ",
            "normalization": "L2",
        }

    def encode_images(self, images):
        vectors = []
        for image in images:
            self.seen.append(image.size)
            red, _, blue = image.getpixel((0, 0))
            vectors.append([red, blue])
        return vectors

    def encode_texts(self, texts, prompt):
        assert texts == ["夕方の海"]
        assert prompt == "テスト: "
        return [[0, 2]]


@pytest.fixture
def photos(tmp_path):
    source = tmp_path / "photos"
    day = source / "day"
    day.mkdir(parents=True)
    exif = Image.Exif()
    exif[274] = 6
    exif[34665] = {36867: "2025:05:04 17:00:00"}
    red = source / "DSC.JpG"
    blue = day / "DSC.JpG"
    Image.new("RGB", (1200, 600), "red").save(red, exif=exif)
    Image.new("RGB", (80, 100), "blue").save(blue)
    corrupt = source / "zzz.JPEG"
    corrupt.write_bytes(b"bad JPEG")
    return source, red, blue, corrupt


@pytest.fixture
def factory():
    seen = []
    return seen, lambda key, device, revision=None: FakeEncoder(seen)


def test_incremental_index(tmp_path, photos, factory, capsys):
    source, red, blue, corrupt = photos
    seen, create = factory
    work = tmp_path / "work"
    assert not build_indexes(source, work, ["gemma"], limit=1, encoder_factory=create)
    assert seen == [(512, 1024)]
    assert load_index(work, "gemma").rows[0]["path"] == str(red)
    skipped = build_indexes(source, work, ["gemma", "clipstral"], batch_size=1, encoder_factory=create)
    assert list(skipped) == [str(corrupt)]
    assert seen == [(512, 1024), (512, 1024), (80, 100), (80, 100)]
    assert str(corrupt) in capsys.readouterr().err

    index = load_index(work, "gemma")
    first, second = index.rows
    assert first["taken_at"] == "2025:05:04 17:00:00"
    assert first["size"] == red.stat().st_size and first["mtime_ns"] == red.stat().st_mtime_ns
    assert second["path"] == str(blue)
    assert first["thumbnail"] != second["thumbnail"]
    with Image.open(work / first["thumbnail"]) as thumb:
        assert thumb.format == "JPEG" and thumb.size == (512, 1024)
        assert thumb.getexif().get(274) is None
    np.testing.assert_allclose(np.linalg.norm(index.embeddings, axis=1), 1)

    seen.clear()
    build_indexes(source, work, ["gemma"], encoder_factory=create)
    assert seen == []
    Image.new("RGB", (40, 40), "blue").save(red)
    build_indexes(source, work, ["gemma"], encoder_factory=create)
    assert seen == [(40, 40)]
    updated = load_index(work, "gemma")
    assert updated.rows[0]["thumbnail"] != first["thumbnail"]
    np.testing.assert_array_equal(updated.embeddings[1], index.embeddings[1])


def test_search_and_measure(tmp_path, photos, factory):
    source, red, blue, _ = photos
    _, create = factory
    work = tmp_path / "work"
    build_indexes(source, work, ["gemma"], encoder_factory=create)
    engine = open_indexes(work, ["gemma", "clipstral"], "cpu", create)["gemma"]
    hits = engine.search("夕方の海")
    assert [hit["path"] for hit in hits] == [str(blue), str(red)]
    assert [hit["rank"] for hit in hits] == [1, 2]
    assert [hit["score"] for hit in hits] == pytest.approx([1, 0], abs=0.005)
    assert engine.search("夕方の海", 1) == hits[:1]

    assert load_labels(work) == {}
    labels = {"夕方の海": {str(red)}, "未収録": {"/missing.jpg"}}
    save_labels(work, labels)
    assert load_labels(work) == labels
    result = evaluate({"gemma": engine}, labels)
    row = result["gemma"]
    assert (row["top1"], row["top5"], row["mrr"]) == (0, 0.5, 0.25)
    # 夕方の海 has its one correct photo at rank 2; 未収録 has none in the index.
    assert (row["p10"], row["p20"]) == pytest.approx((0.05, 0.025))
    assert row["random"] == pytest.approx({"top1": 0.25, "top5": 0.5, "mrr": 0.375, "p10": 0.25, "p20": 0.25})
    assert ".jpg" not in json.dumps(result)


@pytest.mark.parametrize(("n", "correct"), [(1, 1), (7, 2), (9, 3), (9, 9), (7, 0), (0, 0)])
def test_random_baseline(n, correct):
    first = [min(ranks) for ranks in combinations(range(1, n + 1), correct)] if correct else []
    count = len(first) or 1
    assert random_metrics(n, correct) == pytest.approx({
        "top1": first.count(1) / count,
        "top5": sum(rank <= 5 for rank in first) / count,
        "mrr": sum(1 / rank for rank in first) / count,
        "p10": correct / n if n else 0.0,
        "p20": correct / n if n else 0.0,
    })


class MemoryRequest:
    """Pass HTTP bytes through the standard handler without binding a socket."""

    def __init__(self, data):
        self.input = BytesIO(data)
        self.output = BytesIO()

    def makefile(self, mode, *args):
        return self.input if mode == "rb" else self.output

    def sendall(self, data):
        self.output.write(data)


def test_http_api(tmp_path, photos, factory):
    from types import SimpleNamespace

    source, _, blue, _ = photos
    _, create = factory
    work = tmp_path / "work"
    keys = ["gemma", "clipstral"]
    build_indexes(source, work, keys, encoder_factory=create)
    engines = open_indexes(work, keys, "cpu", create)
    server = SimpleNamespace(work_dir=work, engines=engines, server_port=8240, top=1, indexed_paths={str(blue)})

    def call(path, body=None, host="127.0.0.1:8240"):
        data = json.dumps(body).encode() if body is not None else b""
        method = "POST" if body is not None else "GET"
        request = MemoryRequest((
            f"{method} {path} HTTP/1.1\r\nHost: {host}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
        ).encode() + data)
        PhotoHandler(request, ("127.0.0.1", 9999), server)
        headers, payload = request.output.getvalue().split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), payload

    query = "夕方の海"
    search = "/api/search?q=%E5%A4%95%E6%96%B9%E3%81%AE%E6%B5%B7"
    assert call("/")[0] == 200
    assert load_queries(work) == []
    assert call("/api/queries", {"query": query})[0] == 200
    assert json.loads(call("/api/queries")[1]) == [query]
    assert call("/api/labels", {"query": query, "path": str(blue), "selected": True})[0] == 200
    response = json.loads(call(search)[1])
    assert response["labels"] == [photo_id(str(blue))]
    for key in keys:
        hit, = response["results"][key]
        assert hit["id"] == photo_id(str(blue))
        status, body = call("/" + hit["thumbnail"])
        assert status == 200 and body.startswith(b"\xff\xd8")
    assert call("/api/labels", {"query": query, "path": str(blue), "selected": False})[0] == 200
    assert json.loads(call(search)[1])["labels"] == []
    assert call("/api/labels", {"query": query, "path": "unknown", "selected": True})[0] == 400
    assert call("/", host="example.test:8240")[0] == 403

    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    symlink = "0" * 64 + ".jpg"
    (work / "thumbs" / symlink).symlink_to(outside)
    for path in ["/thumbs/../../outside.jpg", "/thumbs/%2e%2e%2foutside.jpg", f"/thumbs/{symlink}"]:
        assert call(path)[0] == 404
    os.rename(work / "thumbs", work / "original")
    (work / "thumbs").symlink_to(work / "original", target_is_directory=True)
    assert call("/" + hit["thumbnail"])[0] == 404


def test_recovers_interrupted_index_publish(tmp_path, photos, factory, monkeypatch):
    from pathlib import Path

    source, red, _, _ = photos
    seen, create = factory
    work = tmp_path / "work"
    build_indexes(source, work, ["gemma"], limit=1, encoder_factory=create)
    Image.new("RGB", (32, 64), "blue").save(red)

    replace = Path.replace

    def interrupt_publish(path, target):
        if path.parent.name == ".pending" and path.name == "index.jsonl":
            raise OSError("interrupted")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_publish)
        with pytest.raises(OSError, match="interrupted"):
            build_indexes(source, work, ["gemma"], limit=1, encoder_factory=create)
    with pytest.raises(ValueError, match="中断"):
        load_index(work, "gemma")

    seen.clear()
    build_indexes(source, work, ["gemma"], limit=1, encoder_factory=create)
    assert seen == []
    index = load_index(work, "gemma")
    assert index.rows[0]["size"] == red.stat().st_size
    np.testing.assert_allclose(index.embeddings, [[0, 1]], atol=0.005)
