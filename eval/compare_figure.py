"""Draw one query's top photos from each model as a single PNG for the article."""

import argparse
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from photosearch.search import DEVICES, MODELS, WORK_DIR, open_indexes, positive_int
from photosearch.query import load_labels

LABELS = {"gemma": "EmbeddingGemma 2", "clipstral": "Clipstral"}
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
TILE = (240, 160)
GAP, MARGIN, BORDER = 8, 24, 6
CORRECT, WRONG = (22, 163, 74), (190, 190, 190)


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def load_blur(work_dir):
    """blur.json maps an original photo path to boxes [left, top, right, bottom] as fractions of the photo."""
    try:
        return json.loads((work_dir / "blur.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def blurred(photo, boxes):
    if not boxes:
        return photo
    photo = photo.copy()
    width, height = photo.size
    for left, top, right, bottom in boxes:
        area = (int(left * width), int(top * height), int(right * width), int(bottom * height))
        photo.paste(photo.crop(area).filter(ImageFilter.GaussianBlur(max(width, height) / 40)), area[:2])
    return photo


def output_path(work_dir, query):
    return work_dir / "figures" / f"{re.sub(r'[/\\:*?\"<>|\s]+', '_', query)}.png"


def draw_figure(query, results, work_dir, correct, columns, blur=None):
    """results: {model: [search rows]}. correct: labeled paths, or None to draw no marks."""
    blur = blur or {}
    rows_per_model = -(-max(len(hits) for hits in results.values()) // columns)
    grid_w = columns * TILE[0] + (columns - 1) * GAP
    grid_h = rows_per_model * TILE[1] + (rows_per_model - 1) * GAP
    title_h, header_h = 64, 44
    width = grid_w + 2 * MARGIN
    height = MARGIN + title_h + len(results) * (header_h + grid_h + MARGIN)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((MARGIN, MARGIN), f"「{query}」", fill="black", font=font(34))

    y = MARGIN + title_h
    for key, hits in results.items():
        header = LABELS.get(key, key)
        if correct is not None:
            header += f"　正解 {sum(hit['path'] in correct for hit in hits)}/{len(hits)}"
        draw.text((MARGIN, y + 6), header, fill="black", font=font(24))
        y += header_h
        for number, hit in enumerate(hits):
            x = MARGIN + (number % columns) * (TILE[0] + GAP)
            top = y + (number // columns) * (TILE[1] + GAP)
            with Image.open(work_dir / hit["thumbnail"]) as photo:
                photo = blurred(photo.convert("RGB"), blur.get(hit["path"]))
                canvas.paste(ImageOps.fit(photo, TILE), (x, top))
            if correct is not None:
                colour = CORRECT if hit["path"] in correct else WRONG
                draw.rectangle((x, top, x + TILE[0] - 1, top + TILE[1] - 1), outline=colour, width=BORDER)
            draw.rectangle((x, top, x + 34, top + 28), fill=(0, 0, 0))
            draw.text((x + 17, top + 14), str(hit["rank"]), fill="white", font=font(18), anchor="mm")
        y += grid_h + MARGIN
    return canvas


def main():
    parser = argparse.ArgumentParser(description="1つの文について、モデルごとの上位の写真を並べた比較画像を作る")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--all", action="store_true", help="正解を選んだ文すべての比較画像を作る")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--top", type=positive_int, default=10)
    parser.add_argument("--columns", type=positive_int, default=5)
    parser.add_argument("--no-marks", action="store_true", help="正解の枠と数を描かない")
    parser.add_argument("--out", type=Path, help="既定は <作業フォルダ>/figures/<文>.png（文が1つのときだけ）")
    args = parser.parse_args()
    if bool(args.query) == args.all:
        parser.error("文を1つ渡すか、--allを付けてください")
    work_dir = args.work_dir.expanduser().resolve()
    engines = open_indexes(work_dir, MODELS, args.device)
    if not engines:
        parser.error("photo_index.pyで索引を先に作ってください")
    labels = load_labels(work_dir)
    blur = load_blur(work_dir)
    queries = sorted(query for query, paths in labels.items() if paths) if args.all else [args.query]
    for query in queries:
        correct = None if args.no_marks else labels.get(query)
        results = {key: engine.search(query, args.top) for key, engine in engines.items()}
        figure = draw_figure(query, results, work_dir, correct, args.columns, blur)
        out = args.out if args.out and not args.all else output_path(work_dir, query)
        out.parent.mkdir(parents=True, exist_ok=True)
        figure.save(out)
        print(out)


if __name__ == "__main__":
    main()
