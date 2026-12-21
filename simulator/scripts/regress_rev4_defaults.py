import argparse
import json
import math
import os
import re
import sys

SEED = 70000
TIMING = {"enum_ms_per_offer", "rank_ms_per_decision"}


def run(sim, module, out, studies, workers):
    sys.path.insert(0, os.path.join(sim, "scripts"))
    sys.path.insert(0, sim)
    rr = __import__(module)
    captured = {}
    orig = rr.run_batch

    def one_seed(tasks, w, label):
        keep = [t for t in tasks if t["seed"] == SEED]
        print(f"{label}: {len(keep)} of {len(tasks)} tasks", flush=True)
        return orig(keep, w, label)

    rr.run_batch = one_seed
    rr.save_json = lambda name, payload, *a, **k: captured.__setitem__(name, payload)
    if hasattr(rr, "OPTIONS"):
        rr.OPTIONS.update(out=os.path.dirname(os.path.abspath(out)), search="baseline")
        for opt in os.environ.get("REV4_OPTS", "").split(";"):
            if opt:
                k, v = opt.split("=", 1)
                rr.OPTIONS[k] = json.loads(v)
    for s in studies:
        if hasattr(rr, "STUDIES"):
            rr.STUDIES[f"study{s}"](workers)
        else:
            getattr(rr, f"run_study{s}")(workers)
    captured = {re.sub(r"_(baseline|aware)\.json$", ".json", k): v
                for k, v in captured.items()}
    dump = {}
    for name, payload in captured.items():
        for key, rows in payload["results"].items():
            for r in rows:
                if isinstance(r, dict) and r.get("seed") == SEED:
                    dump[f"{name}::{key}"] = {k: v for k, v in r.items() if k not in TIMING}
    with open(out, "w") as fh:
        json.dump(dump, fh, indent=0, sort_keys=True)
    print(f"wrote {len(dump)} records to {out}")


def compare(a, b):
    A = json.load(open(a))
    B = json.load(open(b))
    bad = 0
    extra = set()
    for k in sorted(set(A) | set(B)):
        if k not in A or k not in B:
            print("MISSING", k, "in", "A" if k not in A else "B")
            bad += 1
            continue
        extra |= set(B[k]) - set(A[k])
        for f in sorted(A[k]):
            a, b = A[k].get(f, "<absent>"), B[k].get(f, "<absent>")
            if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
                continue
            if a != b:
                bad += 1
                if bad <= 20:
                    print("DIFF", k, f, A[k].get(f, "<absent>"), B[k].get(f, "<absent>"))
    if extra:
        print("new fields in B (not compared):", sorted(extra))
    print(f"{len(A)} vs {len(B)} records; differences: {bad}")
    print("RESULT:", "IDENTICAL" if bad == 0 else "MISMATCH")
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(1 if compare(sys.argv[2], sys.argv[3]) else 0)
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("module")
    ap.add_argument("out")
    ap.add_argument("--studies", default="1,2,3,4,5")
    ap.add_argument("--workers", type=int, default=62)
    a = ap.parse_args()
    run(a.sim, a.module, a.out, [int(x) for x in a.studies.split(",")], a.workers)
