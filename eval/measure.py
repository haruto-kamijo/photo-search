"""Compare retrieval against human labels and uniformly random rankings."""

import argparse
from datetime import date
import json
from pathlib import Path
from statistics import fmean

from photosearch.search import DEVICES, MODELS, WORK_DIR, open_indexes
from photosearch.paths import replace_text
from photosearch.query import load_labels

METRICS = ("top1", "top5", "mrr", "p10", "p20")
PRECISION_KS = (10, 20)


def random_metrics(total, relevant):
    # p is the probability of the first relevant photo appearing at this rank.
    top1 = probability = relevant / total if total else 0.0
    top5 = mrr = 0.0
    if relevant:
        for rank in range(1, total - relevant + 2):
            if rank <= 5:
                top5 += probability
            mrr += probability / rank
            if rank < total:
                probability *= (total - rank - relevant + 1) / (total - rank)
    # Each rank holds a relevant photo with probability relevant / total, so precision@k has the same mean.
    share = relevant / total if total else 0.0
    return {"top1": top1, "top5": min(1.0, top5), "mrr": mrr, **{f"p{k}": share for k in PRECISION_KS}}


def evaluate(engines, labels):
    results = {}
    for key, engine in engines.items():
        paths = {row["path"] for row in engine.index.rows}
        queries = []
        for query, correct in sorted(labels.items()):
            if not correct:
                continue
            relevant = len(correct & paths)
            ranked = engine.search(query) if relevant else []
            hits = [row["rank"] for row in ranked if row["path"] in correct]
            rank = hits[0] if hits else None
            queries.append({
                "query": query,
                "labeled_count": len(correct),
                "indexed_relevant_count": relevant,
                "first_rank": rank,
                "top1": int(rank == 1), "top5": int(rank is not None and rank <= 5),
                "mrr": 1 / rank if rank else 0.0,
                # Share of the top k that are labeled correct; only meaningful when the top k of every model was judged.
                **{f"p{k}": sum(hit <= k for hit in hits) / k for k in PRECISION_KS},
                "random": random_metrics(len(paths), relevant),
            })
        results[key] = {
            "photo_count": len(paths), "query_count": len(queries),
            **{metric: fmean(row[metric] for row in queries) if queries else None for metric in METRICS},
            "random": {
                metric: fmean(row["random"][metric] for row in queries) if queries else None
                for metric in METRICS
            },
            "queries": queries,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="正解ラベルを使って検索精度とランダム基準を計測")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    args = parser.parse_args()
    labels = load_labels(args.work_dir.expanduser())
    if not any(labels.values()):
        parser.error("検索画面で正解の写真を選んでください")
    engines = open_indexes(args.work_dir, MODELS, args.device)
    if not engines:
        parser.error("photo_index.pyで索引を先に作ってください")
    results = evaluate(engines, labels)
    output = Path(__file__).resolve().parents[1] / "results" / f"measure_{date.today().isoformat()}.json"
    output.parent.mkdir(exist_ok=True)
    replace_text(output, json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print("モデル\t写真数\t文の数\t1位の率\t5位以内の率\tMRR\t上位10の正解率\t上位20の正解率\t" + "\t".join(f"ランダム{name}" for name in ("1位", "5位", "MRR", "上位10", "上位20")))
    for key, row in results.items():
        fields = (key, row["photo_count"], row["query_count"],
                  *(row[metric] for metric in METRICS), *(row["random"][metric] for metric in METRICS))
        print("\t".join(map(str, fields)))
    print(output)


if __name__ == "__main__":
    main()
