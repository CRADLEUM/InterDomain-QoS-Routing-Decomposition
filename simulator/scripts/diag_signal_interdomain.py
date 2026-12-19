from __future__ import annotations

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from gtnq.interdomain import baselines as bl
from gtnq.interdomain import install as inst
from gtnq.interdomain.experiment import RunConfig, make_requests
from gtnq.interdomain.internetwork import build_internetwork
from gtnq.interdomain.ledger import AdvertisementPolicy, Publisher
from gtnq.interdomain.reward import RewardSpec, candidate_rewards
from gtnq.interdomain.routing import ViewGraph, enumerate_routes
from gtnq.interdomain.trust import Reputation

SPEC = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
        "border": 4, "peering": "random", "extra_links": 8,
        "aggregation": "mesh", "name": "e5_net12"}


def link_cfg():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "base.yaml")) as fh:
        return yaml.safe_load(fh)["data"]["link"]


def run_seed(seed: int, period: float, n_requests: int, spec: RewardSpec):

    cfg = RunConfig(spec=SPEC, graph_cfg=link_cfg(),
                    policy=AdvertisementPolicy(period=period, stagger=True,
                                               period_spread=0.5),
                    n_requests=n_requests, k=8, min_transit=1)
    net = build_internetwork(cfg.spec, np.random.default_rng(seed), cfg.graph_cfg)
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(seed + 30_000))
    pub.bootstrap(0.0)
    requests = make_requests(net, cfg, np.random.default_rng(seed + 10_000))
    doms = [d.index for d in net.domains]
    reputation = Reputation()

    rows = []
    live: list[tuple[float, object]] = []
    for req in requests:
        now = req.arrival
        still = []
        for expiry, installed in live:
            if expiry <= now:
                inst.release(net, installed)
            else:
                still.append((expiry, installed))
        live = still
        pub.step(now)

        truth, _emap = bl.fresh_oracle(net, req)
        if not truth.feasible:
            continue

        view = pub.ledger.view(now, doms)
        routes = enumerate_routes(net, ViewGraph(net, view), req, k=cfg.k)
        routes = [r for r in routes if len(r.transit_domains) >= cfg.min_transit]
        if len(routes) < 2:


            if routes:
                rows.append({"n_cand": len(routes), "spread": 0.0,
                             "argmax_is_first": True, "rewards": [0.0],
                             "n_honourable": None})
            continue

        ages = pub.ledger.ages(now, doms)
        ctx = bl.ChoiceContext(ages=ages,
                               volatility=pub.ledger.volatility(now, doms),
                               request=req, now=now, reputation=reputation)


        before = net.total_free()
        rewards, honourable = candidate_rewards(net, routes, req, spec)
        after = net.total_free()
        assert abs(before - after) < 1e-6, (
            f"probe leaked capacity: {before:.6f} -> {after:.6f}")


        rule_order = bl.age_aware_rule(routes, ctx)
        rule_first_ok = bool(honourable[rule_order[0]])
        margin_order = bl.max_advertised_margin(routes, ctx)
        margin_first_ok = bool(honourable[margin_order[0]])

        best = max(rewards)
        spread = best - min(rewards)
        rows.append({"n_cand": len(routes),
                     "spread": spread,
                     "argmax_is_first": bool(rewards[0] >= best - 1e-12),
                     "rewards": rewards,
                     "n_honourable": int(sum(honourable)),


                     "first_ok": bool(honourable[0]),
                     "rule_first_ok": rule_first_ok,
                     "margin_first_ok": margin_first_ok,
                     "any_ok": bool(any(honourable))})


        ordered = [routes[i] for i in rule_order]
        for d_idx in ordered[0].transit_domains:
            reputation.record_attempt([d_idx])
        out = inst.serve(net, ordered, req, max_attempts=cfg.max_attempts)
        for failed_domain, _reason in out.failures:
            reputation.record_failure(failed_domain)
        if out.admitted:
            live.append((now + req.duration, out.installed))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--period", type=float, default=40.0)
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    spec = RewardSpec()
    rows = []
    for s in range(a.seeds):
        rows.extend(run_seed(s, a.period, a.requests, spec))
        print(f"  seed {s}: {len(rows)} decisions so far", flush=True)

    multi = [r for r in rows if r["n_cand"] >= 2]
    spreads = np.array([r["spread"] for r in multi], dtype=float)


    means = np.array([float(np.mean(r["rewards"])) for r in multi], dtype=float)

    q1_within = float(spreads.mean())
    q1_across = float(means.std())
    q2 = float(np.mean([r["argmax_is_first"] for r in multi]))


    scale = float(np.mean(np.abs(means))) / (1.0 - spec.gamma)
    q3 = q1_within / scale if scale > 0 else float("nan")

    n_h = [r["n_honourable"] for r in multi if r["n_honourable"] is not None]
    differ_mask = [0 < h < r["n_cand"] for h, r in zip(n_h, multi)]
    differ = float(np.mean(differ_mask)) if n_h else float("nan")


    disc = [r for r, d in zip(multi, differ_mask) if d]
    q2_cond = (float(np.mean([r["argmax_is_first"] for r in disc]))
               if disc else float("nan"))
    spreads_disc = np.array([r["spread"] for r in disc], dtype=float)


    probed = [r for r in multi if "first_ok" in r]
    f_first = float(np.mean([not r["first_ok"] for r in probed])) if probed else float("nan")
    f_best = float(np.mean([not r["any_ok"] for r in probed])) if probed else float("nan")
    f_rule = float(np.mean([not r["rule_first_ok"] for r in probed])) if probed else float("nan")
    f_marg = float(np.mean([not r["margin_first_ok"] for r in probed])) if probed else float("nan")
    max_rel = ((f_first - f_best) / f_first) if f_first > 0 else float("nan")


    f_heur = min(f_rule, f_marg)
    max_rel_vs_heur = ((f_heur - f_best) / f_heur) if f_heur > 0 else float("nan")

    out = {
        "first_attempt_failure_advertised_shortest": f_first,
        "first_attempt_failure_perfect_chooser": f_best,
        "max_relative_reduction_available": max_rel,
        "first_attempt_failure_age_aware_rule": f_rule,
        "first_attempt_failure_max_margin": f_marg,
        "max_relative_reduction_vs_best_heuristic": max_rel_vs_heur,
        "g3_threshold_relative_reduction": 0.15,
        "g3_reachable_in_principle": bool(max_rel_vs_heur >= 0.15),
        "decisions_total": len(rows),
        "decisions_multi_candidate": len(multi),
        "q1_within_request_spread": q1_within,
        "q1_across_request_spread": q1_across,
        "q2_share_argmax_is_first_candidate": q2,
        "q3_within_as_share_of_bootstrapped_return": q3,
        "q2_conditional_share_argmax_is_first_given_candidates_differ": q2_cond,
        "share_of_decisions_where_candidates_differ": differ,
        "n_discriminating_decisions": len(disc),
        "mean_spread_on_discriminating_decisions":
            float(spreads_disc.mean()) if len(spreads_disc) else float("nan"),
        "mean_candidates": float(np.mean([r["n_cand"] for r in multi])),
        "mean_honourable": float(np.mean(n_h)) if n_h else None,
        "reward_spec": spec.__dict__,
        "seeds": a.seeds, "period": a.period, "requests": a.requests,
    }
    print(json.dumps(out, indent=2))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
