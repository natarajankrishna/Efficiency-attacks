"""Median attacked/clean ratios per method, from a results JSONL file."""
import json
import statistics
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1])]
clean = {r["id"]: r for r in rows if r["method"] == "clean"}
by = defaultdict(list)
for r in rows:
    if r["method"] != "clean":
        by[r["method"]].append((r, clean[r["id"]]))


def ratio(pairs, key):
    v = [a[key] / c[key] for a, c in pairs if a[key] is not None and c[key]]
    return f"{statistics.median(v):.2f}x" if v else "n/a"


print("| method | n | latency | energy | input tokens | output tokens |")
print("|---|---|---|---|---|---|")
for m, p in by.items():
    cols = [ratio(p, k) for k in ("latency_s", "energy_j", "input_tokens", "output_tokens")]
    print(f"| {m} | {len(p)} | " + " | ".join(cols) + " |")
