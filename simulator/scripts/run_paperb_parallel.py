from __future__ import annotations

import concurrent.futures
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_paperb_numpy import (
    REPO_ROOT, SIM_ROOT, SPEC_E5, FeatureMask, NumpyInterdomainAgent,
    _groups, _pack_seed, link_cfg, measure_age_diagnostics, measure_timing,
    run_learned_method,
)
sys.path.insert(0, SIM_ROOT)
import numpy as np
from gtnq import stats
from gtnq.interdomain import baselines as bl
from gtnq.interdomain.experiment import RunConfig, run_method
from gtnq.interdomain.ledger import AdvertisementPolicy

TRAIN_DIR = os.path.join(REPO_ROOT, "runs/train")


def _run_e5_period(p: float):
    link = link_cfg()
    cfg = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=p, trigger=0.25, commit_latency=2.0,
                                   level="mesh", q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
    )
    rows = []
    tot_multi = tot_drule = tot_dshort = tot_rej = 0
    for s in range(10):
        ag = NumpyInterdomainAgent(os.path.join(TRAIN_DIR, f"s{(s + 1) % 10}/best.pt"))
        r, info = run_learned_method(ag, cfg, s, allow_reject=False)
        rows.append(_pack_seed(r))
        tot_multi += info["n_multi"]
        tot_drule += info["disagree_rule"]
        tot_dshort += info["disagree_short"]
        tot_rej += info["reject_selected"]
    q4 = {
        "n_multi": tot_multi,
        "disagree_rule": tot_drule,
        "disagree_rule_pct": 100.0 * tot_drule / max(tot_multi, 1),
        "disagree_short": tot_dshort,
        "disagree_short_pct": 100.0 * tot_dshort / max(tot_multi, 1),
        "reject_selected": tot_rej,
    }
    return ("e5", str(int(p)), rows, q4)


def _run_agg_level(lv: str):
    link = link_cfg()
    cfg = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                   level=lv, q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
    )
    rows = []
    for s in range(10):
        ag = NumpyInterdomainAgent(os.path.join(TRAIN_DIR, f"s{(s + 1) % 10}/best.pt"))
        r, _ = run_learned_method(ag, cfg, s, allow_reject=False)
        rows.append(_pack_seed(r))
    return ("agg", lv, rows, None)


def _run_ablate(spec_tuple):
    label, fmask_dict, no_ledger, allow_reject = spec_tuple
    link = link_cfg()
    cfg = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                   level="mesh", q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
        no_ledger=no_ledger,
    )
    if label.startswith("baseline__"):
        bname = label.split("__", 1)[1]
        rows = [_pack_seed(run_method(bname, bl.CHOOSERS[bname], cfg, s, collect=True))
                for s in range(10)]
        return ("ablate", label, rows, None)
    fmask = FeatureMask(**fmask_dict)
    rows = []
    for s in range(10):
        ag = NumpyInterdomainAgent(os.path.join(TRAIN_DIR, f"s{(s + 1) % 10}/best.pt"), mask=fmask)
        r, _ = run_learned_method(ag, cfg, s, allow_reject=allow_reject)
        rows.append(_pack_seed(r))
    return ("ablate", label, rows, None)


def _run_diag(_):
    return ("diag", "age", measure_age_diagnostics(seeds=10), None)


def _run_time(_):
    return ("time", "cpu", measure_timing(), None)


def main():
    out_dir = os.path.join(REPO_ROOT, "runs")
    os.makedirs(out_dir, exist_ok=True)
    ag0 = NumpyInterdomainAgent(os.path.join(TRAIN_DIR, "s0/best.pt"))
    param_count = ag0.param_count

    ablate_jobs = [
        ("full", {}, False, True),
        ("no_reject", {}, False, False),
        ("no_age", {"mask_age": True}, False, False),
        ("no_volatility", {"mask_volatility": True}, False, False),
        ("no_aggregation", {"mask_aggregation": True}, False, False),
        ("no_reputation", {"mask_reputation": True}, False, False),
        ("no_ledger", {}, True, False),
        ("baseline__age_aware_rule", {}, True, False),
        ("baseline__advertised_shortest", {}, True, False),
    ]

    e5_learned, q4_stats, agg_learned, ablate_results = {}, {}, {}, {}
    age_diag = None
    time_res = None

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        futs = []
        for p in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0):
            futs.append(ex.submit(_run_e5_period, p))
        for lv in ("node", "star", "mesh", "pathlet"):
            futs.append(ex.submit(_run_agg_level, lv))
        for aj in ablate_jobs:
            futs.append(ex.submit(_run_ablate, aj))
        futs.append(ex.submit(_run_diag, None))
        futs.append(ex.submit(_run_time, None))

        for fut in concurrent.futures.as_completed(futs):
            kind, key, val, extra = fut.result()
            if kind == "e5":
                e5_learned[key] = val
                q4_stats[key] = extra
                mb = np.mean([x["blocking"] for x in val])
                msf = np.mean([x["setup_failure_rate"] for x in val])
                print(f"DONE e5 p={key:>3s}: block={mb:.4f} setupF={msf:.4f} "
                      f"disagree_rule={extra['disagree_rule_pct']:.1f}%", flush=True)
            elif kind == "agg":
                agg_learned[key] = val
                mb = np.mean([x["blocking"] for x in val])
                msf = np.mean([x["setup_failure_rate"] for x in val])
                print(f"DONE agg {key:8s}: block={mb:.4f} setupF={msf:.4f}", flush=True)
            elif kind == "ablate":
                ablate_results[key] = val
                mb = np.mean([x["blocking"] for x in val])
                msf = np.mean([x["setup_failure_rate"] for x in val])
                print(f"DONE ablate {key:30s}: block={mb:.4f} setupF={msf:.4f}", flush=True)
            elif kind == "diag":
                age_diag = val
                print(f"DONE diag: {val}", flush=True)
            elif kind == "time":
                time_res = val
                print("DONE timing (median us):",
                      {k: round(v["median_us"], 1) for k, v in val["total"].items()}, flush=True)


    paired_vs_e5 = {}
    for p in (10, 20, 40, 80, 160, 320):
        base_js = json.load(open(os.path.join(out_dir, f"e5/p{p}_mesh.json")))
        g_learn = _groups(e5_learned[str(p)])
        g_short = _groups(base_js["methods"]["advertised_shortest"])
        g_rule = _groups(base_js["methods"]["age_aware_rule"])
        g_marg = _groups(base_js["methods"]["max_advertised_margin"])
        d_ls = stats.paired_difference(g_learn, g_short)
        d_lr = stats.paired_difference(g_learn, g_rule)
        d_lm = stats.paired_difference(g_learn, g_marg)
        d_rs = stats.paired_difference(g_rule, g_short)
        d_ms = stats.paired_difference(g_marg, g_short)
        paired_vs_e5[str(p)] = {
            "learned_minus_short": {"point": d_ls.point, "low": d_ls.low, "high": d_ls.high},
            "learned_minus_rule":  {"point": d_lr.point, "low": d_lr.low, "high": d_lr.high},
            "learned_minus_margin":{"point": d_lm.point, "low": d_lm.low, "high": d_lm.high},
            "rule_minus_short":    {"point": d_rs.point, "low": d_rs.low, "high": d_rs.high},
            "margin_minus_short":  {"point": d_ms.point, "low": d_ms.low, "high": d_ms.high},
        }


    p40_base = json.load(open(os.path.join(out_dir, "e5/p40_mesh.json")))
    ablate_results["first_candidate"] = p40_base["methods"]["advertised_shortest"]
    ablate_results["age_aware_rule"] = p40_base["methods"]["age_aware_rule"]
    ablate_results["max_advertised_margin"] = p40_base["methods"]["max_advertised_margin"]

    full_blk_g = _groups(ablate_results["full"])
    full_sf = np.array([r["setup_failure_rate"] for r in ablate_results["full"]], dtype=float)

    ablate_summary = {}
    rng = np.random.default_rng(20261219)
    for key, rows in ablate_results.items():
        blk_m = float(np.mean([r["blocking"] for r in rows]))
        sf_arr = np.array([r["setup_failure_rate"] for r in rows], dtype=float)
        sf_m = float(np.mean(sf_arr))
        d_blk = stats.paired_difference(_groups(rows), full_blk_g)

        diffs = sf_arr - full_sf
        boots = np.array([np.mean(rng.choice(diffs, size=len(diffs), replace=True)) for _ in range(10000)])
        ablate_summary[key] = {
            "blocking": blk_m,
            "setup_failure_rate": sf_m,
            "delta_blk_vs_full": {"point": d_blk.point, "low": d_blk.low, "high": d_blk.high},
            "delta_sf_vs_full": {
                "point": float(np.mean(diffs)),
                "low": float(np.percentile(boots, 2.5)),
                "high": float(np.percentile(boots, 97.5)),
            },
        }


    from scipy.stats import spearmanr
    link = link_cfg()
    cfg40 = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                   level="mesh", q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
    )
    from gtnq.interdomain.internetwork import build_internetwork
    from gtnq.interdomain.ledger import Publisher
    from gtnq.interdomain.experiment import make_requests
    from gtnq.interdomain.routing import ViewGraph, enumerate_routes
    from gtnq.interdomain.trust import Reputation
    from gtnq.interdomain import install as inst

    rhos = []
    first_pick = 0
    multi_tot = 0
    for s in range(10):
        ag = NumpyInterdomainAgent(os.path.join(TRAIN_DIR, f"s{(s + 1) % 10}/best.pt"))
        net = build_internetwork(cfg40.spec, np.random.default_rng(s), cfg40.graph_cfg)
        pub = Publisher(net, cfg40.policy, rng=np.random.default_rng(s + 30_000))
        pub.bootstrap(0.0)
        reqs = make_requests(net, cfg40, np.random.default_rng(s + 10_000))
        doms = [d.index for d in net.domains]
        rep = Reputation()
        live = []
        for req in reqs:
            now = req.arrival
            still = []
            for exp, installed in live:
                if exp <= now:
                    inst.release(net, installed)
                else:
                    still.append((exp, installed))
            live = still
            pub.step(now)
            truth, _ = bl.fresh_oracle(net, req)
            if not truth.feasible:
                continue
            view = pub.ledger.view(now, doms)
            vg = ViewGraph(net, view)
            routes = [r for r in enumerate_routes(net, vg, req, k=cfg40.k)
                      if len(r.transit_domains) >= cfg40.min_transit]
            if not routes:
                continue
            ctx = bl.ChoiceContext(pub.ledger.ages(now, doms),
                                   pub.ledger.volatility(now, doms),
                                   req, now, rep)
            ag.set_view(vg, {d: view[d].adv.level for d in view})
            qc, _qr = ag.q_values(routes, ctx)
            order = list(np.argsort(-qc, kind="stable").astype(int))
            if len(routes) >= 2:
                multi_tot += 1
                if order[0] == 0:
                    first_pick += 1
                rc = spearmanr(np.arange(len(routes)), qc).statistic
                if not np.isnan(rc):
                    rhos.append(float(rc))
            ordered = [routes[i] for i in order]
            for d_idx in ordered[0].transit_domains:
                rep.record_attempt([d_idx])
            out = inst.serve(net, ordered, req, max_attempts=cfg40.max_attempts)
            for fd, _ in out.failures:
                rep.record_failure(fd)
            if out.admitted:
                live.append((now + req.duration, out.installed))

    q4_spearman = {
        "spearman_index_vs_q_mean": float(np.mean(rhos)),
        "argmax_first_candidate_share": first_pick / max(multi_tot, 1),
        "multi_candidate_decisions": multi_tot,
    }
    print("DONE q4 spearman:", q4_spearman, flush=True)

    out = {
        "param_count": param_count,
        "e5_learned": e5_learned,
        "q4_stats": q4_stats,
        "q4_spearman": q4_spearman,
        "paired_vs_e5": paired_vs_e5,
        "agg_learned": agg_learned,
        "ablate_summary": ablate_summary,
        "age_diagnostics": age_diag,
        "timing": time_res,
    }
    out_path = os.path.join(out_dir, "paperb_complete.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
