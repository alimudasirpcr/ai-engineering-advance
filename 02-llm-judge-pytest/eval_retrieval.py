import json
import time

from retriever import retrieve


def is_match(doc, item):
    text = " ".join(doc.page_content.split()).lower()
    return doc.metadata["page"] == item["page"] and item["evidence"].lower() in text


def run_retrieval_eval(path="golden.json", k=3):
    golden = [g for g in json.load(open(path, encoding="utf-8")) if g["evidence"]]
    hits, reciprocal_ranks, times = 0, [], []
    for item in golden:
        start = time.perf_counter()
        docs = retrieve(item["question"], k=k)
        times.append(time.perf_counter() - start)
        rank = next((i + 1 for i, d in enumerate(docs) if is_match(d, item)), None)
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0)
        mark = f"rank {rank}" if rank else "MISS"
        print(f"{'OK' if rank else 'XX'}  {mark:7} {item['question']}")
    hit_rate = hits / len(golden)
    mrr = sum(reciprocal_ranks) / len(golden)
    latency_ms = 1000 * sum(times) / len(times)
    print(f"\n{len(golden)} questions | Hit rate@{k}: {hit_rate:.2f} | MRR: {mrr:.2f}"
          f" | {latency_ms:.0f} ms per query")
    return hit_rate, mrr


if __name__ == "__main__":
    run_retrieval_eval()
