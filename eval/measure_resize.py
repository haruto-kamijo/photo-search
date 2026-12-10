"""Re-embed saved thumbnails at different sizes and compare labeled retrieval."""

import argparse
from contextlib import ExitStack
from datetime import date
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval.measure import METRICS, evaluate
from photosearch.index import THUMB_EDGE, save_index, validate_work_dir
from photosearch.paths import replace_text, thumbnail_path
from photosearch.storage import active_folder, model_folder
from photosearch.search import (
    DEVICES, MODELS, WORK_DIR, PhotoEncoder, PhotoIndex, SearchEngine, normalize,
    encoder_from_index, load_folder, positive_int, validate_compatibility,
)
from photosearch.query import load_labels
from photosearch.sources import resized_image


def measure_resize(work_dir, output_work_dir, model, edges, device="auto", batch_size=8,
                   encoder_factory=PhotoEncoder):
    work_dir = work_dir.expanduser().resolve()
    output_work_dir = validate_work_dir(output_work_dir)
    if output_work_dir.is_relative_to(work_dir) or work_dir.is_relative_to(output_work_dir):
        raise ValueError("計測先は入力とは別の作業フォルダに指定してください")
    sizes = sorted(set(edges) | {THUMB_EDGE}, reverse=True)
    if min(sizes) < 1 or max(sizes) > THUMB_EDGE:
        raise ValueError(f"長辺は 1〜{THUMB_EDGE} に指定してください")
    labels = load_labels(work_dir)
    if not any(labels.values()):
        raise ValueError("入力の作業フォルダに写真の正解ラベルが必要です")
    for key in (model, *(key for key in MODELS if key != model)):
        folder = active_folder(model_folder(work_dir, key))
        if (folder / ".pending").exists():
            raise ValueError("入力の索引の更新が中断されています")
        if (folder / "index.jsonl").is_file():
            source = load_folder(folder)
            break
    else:
        raise ValueError("入力の作業フォルダに写真の索引が必要です")
    paths = [thumbnail_path(work_dir, row.get("thumbnail")) for row in source.rows]
    if not paths or any(path is None or not path.is_file() for path in paths):
        raise ValueError("入力の索引の全写真に作業フォルダ内の縮小版が必要です")

    if key == model:
        encoder = encoder_from_index(model, device, source.meta, encoder_factory)
        validate_compatibility(source.meta, encoder.meta)
    else:
        encoder = encoder_factory(model, device, revision=None)
    output_work_dir.mkdir(parents=True)
    rows = [{"path": row["path"]} for row in source.rows]
    results = {}
    for edge in sizes:
        batches = []
        for start in range(0, len(paths), batch_size):
            with ExitStack() as images:
                batch = []
                for path in paths[start:start + batch_size]:
                    with Image.open(path) as original:
                        batch.append(images.enter_context(resized_image(original, edge)))
                encoded = normalize(encoder.encode_images(batch))
                if encoded.shape != (len(batch), encoder.meta["dimension"]):
                    raise ValueError("画像埋め込みの形状が想定と一致しません")
                batches.append(encoded)
        matrix = np.concatenate(batches)
        meta = dict(encoder.meta, embed_edge=edge, devices=[encoder.meta["device"]])
        folder = output_work_dir / str(edge) / model
        folder.mkdir(parents=True)
        save_index(folder, rows, matrix, meta)
        engine = SearchEngine(PhotoIndex(rows, matrix, meta), encoder)
        results[str(edge)] = evaluate({model: engine}, labels)[model]
    return {"model": model, "revision": encoder.meta["revision"], "sizes": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description="保存してある縮小版を使い、長辺による検索精度の差を計測")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR, help="既存の縮小版、索引、正解ラベルの場所")
    parser.add_argument("--output-work-dir", type=Path, required=True, help="計測用の索引を保存する新しい作業フォルダ")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--edges", type=positive_int, nargs="+", default=[512, 256], help="比較する長辺。1024 は常に計測")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    args = parser.parse_args(argv)
    try:
        results = measure_resize(args.work_dir, args.output_work_dir, args.model,
                                 args.edges, args.device, args.batch_size)
        output = Path(__file__).resolve().parents[1] / "results" / f"resize_{date.today().isoformat()}.json"
        output.parent.mkdir(exist_ok=True)
        replace_text(output, json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"縮小版の計測: {error}\n")
    print("\t".join(("長辺", "写真数", "文の数", *METRICS, *(f"random_{metric}" for metric in METRICS))))
    for edge, row in results["sizes"].items():
        fields = (edge, row["photo_count"], row["query_count"],
                  *(row[metric] for metric in METRICS), *(row["random"][metric] for metric in METRICS))
        print("\t".join(map(str, fields)))
    print(output)


if __name__ == "__main__":
    main()
