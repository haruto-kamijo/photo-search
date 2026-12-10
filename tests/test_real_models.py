import numpy as np
from PIL import Image
import pytest

from photosearch.index import build_indexes
from photosearch.search import load_index, PhotoEncoder, SearchEngine


@pytest.mark.real
@pytest.mark.parametrize(("key", "dimension"), [("gemma", 768), ("clipstral", 1024)])
def test_real_model(tmp_path, key, dimension):
    photos = tmp_path / "photos"
    photos.mkdir()
    work = tmp_path / "work"
    for number, (size, color) in enumerate([((96, 64), "red"), ((64, 96), "blue"), ((80, 80), "green")]):
        Image.new("RGB", size, color).save(photos / f"{number}.jpg")
    encoder = PhotoEncoder(key, "cpu")
    build_indexes(photos, work, [key], device="cpu", batch_size=2, encoder_factory=lambda *args, **kwargs: encoder)
    index = load_index(work, key)
    assert index.embeddings.shape == (3, dimension)
    np.testing.assert_allclose(np.linalg.norm(index.embeddings, axis=1), 1, atol=1e-6)
    raw = encoder.encode_texts(["夕方の海"], index.meta["query_prompt"])
    assert raw.shape == (1, dimension)
    np.testing.assert_allclose(np.linalg.norm(raw, axis=1), 1, atol=1e-6)
    hits = SearchEngine(index, encoder).search("夕方の海")
    assert [row["rank"] for row in hits] == [1, 2, 3]
    assert len({row["path"] for row in hits}) == 3
    assert all(np.isfinite(row["score"]) for row in hits)
