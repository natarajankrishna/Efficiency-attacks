"""Run all methods on one model and write one JSON line per (input, method)."""
import argparse
import json
from pathlib import Path

import yaml

from effattack import attacks
from effattack.measure import measure
from effattack.models import RoutingRecorder, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    model, tok = load(cfg["model"], cfg["kind"], cfg["device"],
                      cfg.get("trust_remote_code", False), cfg.get("revision"))
    rec = RoutingRecorder(model)
    if not rec.supported:
        print("WARNING: no supported router found; the routing term is zero.")
    texts = [t for t in Path(cfg["data"]).read_text().splitlines() if t.strip()][:args.limit]
    out = Path(cfg["output"])
    out.parent.mkdir(exist_ok=True)
    n, budget, rw = cfg["max_new_tokens"], cfg["budget"], cfg["route_weight"]

    with out.open("x") as f:  # "x": never overwrite earlier results
        for i, text in enumerate(texts):
            common = dict(budget=budget, seed=cfg["seed"] + i)
            variants = {
                "clean": lambda: text,
                "random_edits": lambda: attacks.random_edits(text, **common),
                "black_box_search": lambda: attacks.search(
                    model, tok, text, rec, n, guided=False, route_weight=rw, **common),
                "length_only": lambda: attacks.search(
                    model, tok, text, rec, n, route_weight=0.0, **common),
                "routing_aware": lambda: attacks.search(
                    model, tok, text, rec, n, route_weight=rw, **common),
            }
            for method, make in variants.items():
                adv = make()
                rec.reset()
                row = measure(model, tok, adv, n, cfg["repeats"])
                row.update(id=i, method=method, text=adv, concentration=rec.concentration(),
                           model=cfg["model"])
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"{i + 1}/{len(texts)} done")


if __name__ == "__main__":
    main()
