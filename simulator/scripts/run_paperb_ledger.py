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
from gtnq.interdomain.internetwork import build_internetwork
from gtnq.interdomain.ledger import AdvertisementPolicy, Publisher
from gtnq.interdomain.experiment import make_requests

SPEC = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
        "border": 4, "peering": "random", "extra_links": 8,
        "aggregation": "mesh", "name": "e5_net12"}


LATENCIES = [0.0, 5.0, 10.0, 25.0, 50.0, 100.0]
METHODS = ["advertised_shortest", "max_advertised_margin", "age_aware_rule"]


def link_cfg():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "base.yaml")) as fh:
        return yaml.safe_load(fh)["data"]["link"]


def age_shares(latency: float, seed: int, period: float, n_requests: int):

    cfg = RunConfig(spec=SPEC, graph_cfg=link_cfg(),
                    policy=AdvertisementPolicy(period=period, stagger=True,
                                               period_spread=0.5,
                                               commit_latency=latency),
                    n_requests=n_requests)
    net = build_internetwork(cfg.spec, np.random.default_rng(seed), cfg.graph_cfg)
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(seed + 30_000))
    pub.bootstrap(0.0)
    reqs = make_requests(net, cfg, np.random.default_rng(seed + 10_000))
    doms = [d.index for d in net.domains]

    commit_dated, true_age, shares = [], [], []
    for req in reqs:
        now = req.arrival
        pub.step(now)
        view = pub.ledger.view(now, doms)
        for d in doms:
            rec = view.get(d)
            if rec is None:
                continue
            tc = float(now) - rec.committed
            ts = float(now) - rec.submitted
            if ts <= 0:
                continue
            commit_dated.append(tc)
            true_age.append(ts)


            shares.append(min(max((rec.committed - rec.submitted) / ts, 0.0), 1.0))
    return commit_dated, true_age, shares


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--period", type=float, default=40.0)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    results = {}
    for lat in LATENCIES:
        per_lat = {"commit_dated_age": [], "true_age": [], "share": []}
        blocking = {m: [] for m in METHODS}
        setupf = {m: [] for m in METHODS}
        for s in range(a.seeds):
            c, t, sh = age_shares(lat, s, a.period, a.requests)
            per_lat["commit_dated_age"].append(float(np.mean(c)) if c else 0.0)
            per_lat["true_age"].append(float(np.mean(t)) if t else 0.0)
            per_lat["share"].append(float(np.mean(sh)) if sh else 0.0)

            cfg = RunConfig(spec=SPEC, graph_cfg=link_cfg(),
                            policy=AdvertisementPolicy(
                                period=a.period, stagger=True,
                                period_spread=0.5, commit_latency=lat),
                            n_requests=a.requests, k=8, max_attempts=3,
                            arrival_rate=1.0, mean_duration=60.0)
            for m in METHODS:
                r = run_method(m, bl.CHOOSERS[m], cfg, s)
                blocking[m].append(r.blocked / max(r.offered, 1))
                setupf[m].append(r.setup_failures / max(r.attempted, 1))
        results[str(lat)] = {
            "commit_dated_age": float(np.mean(per_lat["commit_dated_age"])),
            "true_age": float(np.mean(per_lat["true_age"])),
            "dissemination_share": float(np.mean(per_lat["share"])),
            "blocking": {m: float(np.mean(blocking[m])) for m in METHODS},
            "setup_failure": {m: float(np.mean(setupf[m])) for m in METHODS},
        }
        r0 = results[str(lat)]
        print(f"latency {lat:6.1f}  commit-dated age {r0['commit_dated_age']:6.2f}  "
              f"true age {r0['true_age']:6.2f}  share {r0['dissemination_share']:.3f}  "
              f"blocking(rule) {r0['blocking']['age_aware_rule']:.4f}  "
              f"setupF(rule) {r0['setup_failure']['age_aware_rule']:.4f}",
              flush=True)

    out = {"latencies": LATENCIES, "methods": METHODS, "seeds": a.seeds,
           "period": a.period, "requests": a.requests, "results": results}
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=2)
    print("LEDGER SWEEP DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
