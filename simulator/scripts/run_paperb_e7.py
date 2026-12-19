from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from gtnq import stats
from gtnq.interdomain import baselines as bl
from gtnq.interdomain.experiment import RunConfig, run_method
from gtnq.interdomain.ledger import AdvertisementPolicy
from gtnq.interdomain.trust import AdaptiveMisreporter, FixedMisreporter

SPEC = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
        "border": 4, "peering": "random", "extra_links": 8,
        "aggregation": "mesh", "name": "e7_net12"}


LIARS = {5}

METHODS = ["advertised_shortest", "age_aware_rule", "reputation_rule"]


def link_cfg():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "base.yaml")) as fh:
        return yaml.safe_load(fh)["data"]["link"]


def build(model: str, factor: float):
    if factor <= 1.0:
        return None
    if model == "fixed":
        return FixedMisreporter(domains=set(LIARS), factor=factor)
    if model == "adaptive":
        return AdaptiveMisreporter(domains=set(LIARS), factor=factor,
                                   attention_window=60.0, quiet_threshold=2)
    raise ValueError(f"unknown misreporter model {model!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fixed", choices=["fixed", "adaptive"])
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--duration", type=float, default=90.0,
                    help="mean holding time: the load knob, and the one that "
                         "actually governs how much a capacity lie matters")
    ap.add_argument("--period", type=float, default=40.0)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--aggregate", default=None)
    args = ap.parse_args()

    if args.aggregate:
        return aggregate(args.aggregate)

    out = {"model": args.model, "factor": args.factor,
           "duration": args.duration, "liars": sorted(LIARS), "methods": {}}
    for name in METHODS:
        chooser = bl.CHOOSERS.get(name)
        for use_rep in (True, False):


            if name != "reputation_rule" and not use_rep:
                continue
            if name == "reputation_rule" and not use_rep:
                pass
            cfg = RunConfig(
                spec=SPEC, graph_cfg=link_cfg(),
                policy=AdvertisementPolicy(period=args.period, trigger=0.25,
                                           commit_latency=2.0, level="mesh",
                                           stagger=True, period_spread=0.3),
                n_requests=args.requests, k=8, max_attempts=3,
                arrival_rate=1.0, mean_duration=args.duration,
                misreporter=build(args.model, args.factor),
                use_reputation=use_rep)
            key = name if use_rep else f"{name}__no_signal"
            rows = []
            for s in range(args.seeds):
                r = run_method(name, chooser, cfg, s, collect=True)
                blocked = {idx: (0.0 if adm else 1.0)
                           for idx, _f, adm in r.per_request}
                rows.append({
                    "blocking": r.blocking,
                    "setup_failure_rate": r.setup_failure_rate,
                    "liar_failure_rate": r.liar_failure_rate,
                    "through_liar": r.through_liar,
                    "through_liar_failed": r.through_liar_failed,
                    "declined_share": r.declined_share,
                    "setup_exhausted_share": r.setup_exhausted_share,
                    "blocked_by_idx": blocked,
                })
                print(f"  {key:28s} seed {s}  block={r.blocking:.4f} "
                      f"setupF={r.setup_failure_rate:.4f} "
                      f"liarF={r.liar_failure_rate:.4f} "
                      f"(n={r.through_liar})", flush=True)
            out["methods"][key] = rows

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out,
                            f"{args.model}_d{args.duration:g}.json")
        with open(path, "w") as fh:
            json.dump(out, fh)
        print(f"wrote {path}")
    return 0


def _groups(rows):
    return [np.array([d[k] for k in sorted(d, key=int)], dtype=float)
            for d in (r["blocked_by_idx"] for r in rows)]


def aggregate(directory: str) -> int:
    files = sorted(f for f in os.listdir(directory) if f.endswith(".json"))
    if not files:
        print(f"no results in {directory}")
        return 1
    runs = [json.load(open(os.path.join(directory, f))) for f in files]
    runs.sort(key=lambda r: (r["model"], r.get("duration", 0.0)))

    print("\n=== E7: a misreporting domain ===")
    print("liarF is the first-attempt failure rate for routes crossing the"
          " liar; n is how many such routes were chosen\n")
    print(f"{'model':9s} {'dur':>5s} {'fac':>4s} {'method':28s} {'block':>8s} "
          f"{'setupF':>8s} {'liarF':>8s} {'n':>6s}")
    for run in runs:
        for key, rows in run["methods"].items():
            m = lambda k: float(np.nanmean([r[k] for r in rows]))
            print(f"{run['model']:9s} {run.get('duration',0):5g} "
                  f"{run['factor']:4g} {key:28s} "
                  f"{m('blocking'):8.4f} {m('setup_failure_rate'):8.4f} "
                  f"{m('liar_failure_rate'):8.4f} {m('through_liar'):6.1f}")
        print()

    print("=== does the reputation signal help?  paired on blocking ===")
    for run in runs:
        ms = run["methods"]
        if "reputation_rule" in ms and "reputation_rule__no_signal" in ms:
            d = stats.paired_difference(_groups(ms["reputation_rule"]),
                                        _groups(ms["reputation_rule__no_signal"]))
            print(f"  {run['model']:9s} dur{run.get('duration',0):g} "
                  f"x{run['factor']:g}  "
                  f"signal on minus off: {d.point:+.4f} "
                  f"[{d.low:+.4f},{d.high:+.4f}]"
                  f"{'  (excludes zero)' if d.excludes_zero else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
