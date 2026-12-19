from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from gtnq import stats
from gtnq.interdomain.experiment import RunConfig, run_method
from gtnq.interdomain import baselines as bl
from gtnq.interdomain.ledger import AdvertisementPolicy


SPEC = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
        "border": 4, "peering": "random", "extra_links": 8,
        "aggregation": "mesh", "name": "e5_net12"}

METHODS = ["fresh_oracle", "stale_oracle", "advertised_shortest",
           "max_advertised_margin", "age_discounted_widest", "age_aware_rule",
           "fewest_domains", "random_candidate"]

REFERENCE = "advertised_shortest"
RULE = "age_aware_rule"


def link_cfg():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "base.yaml")) as fh:
        return yaml.safe_load(fh)["data"]["link"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=float, default=20.0)
    ap.add_argument("--trigger", type=float, default=0.25)
    ap.add_argument("--commit-latency", type=float, default=2.0)
    ap.add_argument("--level", default="mesh")
    ap.add_argument("--q", type=int, default=3)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--aggregate", default=None)
    args = ap.parse_args()

    if args.aggregate:
        return aggregate(args.aggregate)

    cfg = RunConfig(
        spec=SPEC, graph_cfg=link_cfg(),
        policy=AdvertisementPolicy(period=args.period, trigger=args.trigger,
                                   commit_latency=args.commit_latency,
                                   level=args.level, q=args.q, stagger=True,
                                   period_spread=0.3),
        n_requests=args.requests, k=8, max_attempts=3,
        arrival_rate=1.0, mean_duration=60.0)

    out = {"period": args.period, "trigger": args.trigger,
           "level": args.level, "requests": args.requests,
           "seeds": args.seeds, "methods": {}}
    for name in METHODS:
        chooser = bl.CHOOSERS.get(name)
        per_seed = []
        for s in range(args.seeds):
            r = run_method(name, chooser, cfg, s, collect=True)


            blocked = {idx: (0.0 if admitted else 1.0)
                       for idx, _feas, admitted in r.per_request}
            per_seed.append({
                "blocking": r.blocking,
                "setup_failure_rate": r.setup_failure_rate,
                "mean_attempts": r.mean_attempts,
                "mean_age": r.mean_age,
                "infeasible_share": r.infeasible_share,
                "declined_share": r.declined_share,
                "setup_exhausted_share": r.setup_exhausted_share,
                "infeasible": r.infeasible, "no_candidate": r.no_candidate,
                "setup_exhausted": r.setup_exhausted,
                "crankback_installs": r.crankback_installs,
                "offered": r.offered, "admitted": r.admitted,
                "attempted": r.attempted,
                "blocked_by_idx": blocked,
            })
            print(f"  {name:22s} seed {s}  block={r.blocking:.4f} "
                  f"setupF={r.setup_failure_rate:.4f} age={r.mean_age:.2f}",
                  flush=True)
        out["methods"][name] = per_seed

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out,
                            f"p{args.period:g}_{args.level}.json")
        with open(path, "w") as fh:
            json.dump(out, fh)
        print(f"wrote {path}")
    return 0


def _groups(per_seed, key="blocked_by_idx"):

    groups = []
    for rec in per_seed:
        d = rec[key]
        groups.append(np.array([d[k] for k in sorted(d, key=int)], dtype=float))
    return groups


def aggregate(directory: str) -> int:
    files = sorted(f for f in os.listdir(directory) if f.endswith(".json"))
    if not files:
        print(f"no results in {directory}")
        return 1
    runs = []
    for f in files:
        with open(os.path.join(directory, f)) as fh:
            runs.append(json.load(fh))
    runs.sort(key=lambda r: (r["level"], r["period"]))

    print("\n=== E5: blocking and setup failure against MEASURED age ===")
    print("(age is measured at decision time, not the configured period)\n")
    print("blocking = infeasible + declined + setup-exhausted, exactly;"
          " shares are over all offered requests\n")
    hdr = (f"{'period':>7s} {'method':24s} {'age':>7s} {'block':>8s} "
           f"{'infeas':>7s} {'declin':>7s} {'setupX':>7s} {'setupF':>8s} "
           f"{'att':>6s} {'level':>9s}")
    print(hdr)
    for run in runs:
        for name in METHODS:
            rs = run["methods"].get(name)
            if not rs:
                continue
            m = lambda k: float(np.mean([r[k] for r in rs]))
            print(f"{run['period']:7g} {name:24s} {m('mean_age'):7.2f} "
                  f"{m('blocking'):8.4f} {m('infeasible_share'):7.4f} "
                  f"{m('declined_share'):7.4f} "
                  f"{m('setup_exhausted_share'):7.4f} "
                  f"{m('setup_failure_rate'):8.4f} {m('mean_attempts'):6.2f} "
                  f"{run['level']:>9s}")
        print()

    print("=== paired differences in blocking, per period ===")
    print("negative favours the method; CI is a hierarchical bootstrap over "
          "seeds then requests\n")
    for run in runs:
        print(f"-- {run['level']} period {run['period']:g} "
              f"(measured age {np.mean([r['mean_age'] for r in run['methods'][REFERENCE]]):.2f})")
        ref = _groups(run["methods"][REFERENCE])
        rule = _groups(run["methods"][RULE]) if RULE in run["methods"] else None
        pvals = {}
        for name in METHODS:
            if name == REFERENCE or name not in run["methods"]:
                continue
            a = _groups(run["methods"][name])
            d = stats.paired_difference(a, ref)
            line = (f"   {name:24s} vs {REFERENCE:20s} "
                    f"{d.point:+.4f} [{d.low:+.4f},{d.high:+.4f}]")
            if rule is not None and name != RULE:
                d2 = stats.paired_difference(a, rule)
                line += (f"   vs rule {d2.point:+.4f} "
                         f"[{d2.low:+.4f},{d2.high:+.4f}]")
            print(line)
            flat_a = np.concatenate(a)
            flat_r = np.concatenate(ref)
            mc = stats.mcnemar((1 - flat_a).astype(bool),
                               (1 - flat_r).astype(bool))
            pvals[name] = mc.p_value
        if pvals:
            corrected = stats.holm(pvals)
            sig = [k for k, v in corrected.items() if v.get("reject")]
            print(f"   Holm-significant against {REFERENCE}: "
                  f"{sig if sig else 'none'}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
