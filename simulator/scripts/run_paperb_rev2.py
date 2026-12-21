from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from gtnq.interdomain import baselines as bl
from gtnq.interdomain.experiment import MethodResult, RunConfig, run_method
from gtnq.interdomain.ledger import AdvertisementPolicy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "runs", "paperb_rev2")

BASE_SPEC = {
    "domains": 12,
    "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
    "border": 4,
    "peering": "random",
    "extra_links": 8,
    "aggregation": "mesh",
    "name": "rev2_net12",
}

BA_SPEC = {
    "domains": 12,
    "interior": {"kind": "barabasi_albert", "n": 30, "m": 2},
    "border": 4,
    "peering": "random",
    "extra_links": 8,
    "aggregation": "mesh",
    "name": "rev2_ba12",
}

USNET_SPEC = {
    "domains": 12,
    "interior": {"kind": "named", "name": "usnet"},
    "border": 4,
    "peering": "random",
    "extra_links": 8,
    "aggregation": "mesh",
    "name": "rev2_usnet12",
}

PILOT_WORLDS = list(range(60000, 60005))
CONFIRMATORY_WORLDS = list(range(70000, 70020))
ROBUSTNESS_WORLDS = list(range(70000, 70010))


def load_link_cfg() -> dict:
    with open(os.path.join(ROOT, "configs", "base.yaml")) as fh:
        return yaml.safe_load(fh)["data"]["link"]


def source_fingerprints() -> dict[str, str]:
    files = [
        "gtnq/interdomain/routing.py",
        "gtnq/interdomain/install.py",
        "gtnq/interdomain/pathlet.py",
        "gtnq/interdomain/ledger.py",
        "gtnq/interdomain/experiment.py",
        "gtnq/interdomain/baselines.py",
        "configs/base.yaml",
    ]
    out = {}
    for rel in files:
        p = os.path.join(ROOT, rel)
        with open(p, "rb") as fh:
            out[rel] = hashlib.sha256(fh.read()).hexdigest()[:16]
    return out


def serialize_result(r: MethodResult) -> dict:
    assert r.admitted + r.no_candidate + r.declined_voluntary + r.setup_exhausted == r.offered, (
        f"4-outcome mismatch on {r.method} seed {r.seed}"
    )
    assert r.blocked == r.no_candidate + r.declined_voluntary + r.setup_exhausted
    assert r.feasible == (
        r.admitted + r.feasible_no_candidate + r.feasible_declined + r.feasible_exhausted
    )
    assert r.infeasible == (
        r.infeasible_no_candidate + r.infeasible_declined + r.infeasible_exhausted
    )
    assert r.post_install_violations == 0, f"QoS violation on {r.method} seed {r.seed}"

    def _safe_div(num: float, den: float) -> float:
        return float(num / den) if den > 0 else float("nan")

    dom_c_all = _safe_div(r.dom_commit_age_all_sum, r.dom_obs_all)
    dom_s_all = _safe_div(r.dom_source_age_all_sum, r.dom_obs_all)
    dom_e_all = _safe_div(r.dom_eta_all_sum, r.dom_eta_obs_all)
    dom_c_post = _safe_div(r.dom_commit_age_post_sum, r.dom_obs_post)
    dom_s_post = _safe_div(r.dom_source_age_post_sum, r.dom_obs_post)
    dom_e_post = _safe_div(r.dom_eta_post_sum, r.dom_eta_obs_post)
    dom_ratio_post = (
        float((r.dom_source_age_post_sum - r.dom_commit_age_post_sum) / r.dom_source_age_post_sum)
        if r.dom_source_age_post_sum > 0
        else float("nan")
    )
    boot_frac = _safe_div(r.dom_obs_bootstrap, r.dom_obs_all)

    return {
        "method": r.method,
        "seed": r.seed,
        "offered": r.offered,
        "admitted": r.admitted,
        "blocked": r.blocked,
        "blocking": r.blocking,
        "attempted": r.attempted,
        "attempted_share": r.attempted_share,
        "no_candidate": r.no_candidate,
        "no_candidate_share": r.declined_share,
        "declined_voluntary": r.declined_voluntary,
        "setup_exhausted": r.setup_exhausted,
        "setup_exhausted_share": r.setup_exhausted_share,
        "feasible": r.feasible,
        "infeasible": r.infeasible,
        "infeasible_share": r.infeasible_share,
        "feasible_no_candidate": r.feasible_no_candidate,
        "feasible_exhausted": r.feasible_exhausted,
        "infeasible_no_candidate": r.infeasible_no_candidate,
        "infeasible_exhausted": r.infeasible_exhausted,
        "adjacent_offered": r.adjacent_offered,
        "adjacent_blocked": r.adjacent_blocked,
        "nonadjacent_offered": r.nonadjacent_offered,
        "nonadjacent_blocked": r.nonadjacent_blocked,
        "setup_failures": r.setup_failures,
        "setup_failure_rate": r.setup_failure_rate,
        "first_failure_per_offer": r.first_failure_per_offer,
        "attempts_total": r.attempts_total,
        "mean_attempts": r.mean_attempts,
        "attempts_per_offer": r.attempts_per_offer,
        "attempts_per_admitted": r.attempts_per_admitted,
        "crankback_installs": r.crankback_installs,
        "post_install_violations": r.post_install_violations,
        "route_commit_age": r.mean_age,
        "route_transit_n": r.route_transit_n,
        "route_source_age": _safe_div(r.route_source_age_sum, r.route_transit_n),
        "route_eta_mean": _safe_div(r.route_eta_sum, r.route_eta_n),
        "route_eta_n": r.route_eta_n,
        "route_post_commit_age": _safe_div(r.route_post_commit_age_sum, r.route_post_n),
        "route_post_source_age": _safe_div(r.route_post_source_age_sum, r.route_post_n),
        "route_post_eta_mean": _safe_div(r.route_post_eta_sum, r.route_post_eta_n),
        "route_post_eta_n": r.route_post_eta_n,
        "route_post_n": r.route_post_n,
        "dom_obs_all": r.dom_obs_all,
        "dom_obs_post": r.dom_obs_post,
        "dom_eta_obs_all": r.dom_eta_obs_all,
        "dom_eta_obs_post": r.dom_eta_obs_post,
        "dom_bootstrap_frac": boot_frac,
        "dom_commit_age_all": dom_c_all,
        "dom_source_age_all": dom_s_all,
        "dom_eta_mean_all": dom_e_all,
        "dom_commit_age_post": dom_c_post,
        "dom_source_age_post": dom_s_post,
        "dom_eta_mean_post": dom_e_post,
        "dom_eta_ratio_post": dom_ratio_post,
        "pub_updates": r.pub_updates,
        "pub_trigger_updates": r.pub_trigger_updates,
        "pub_period_updates": r.pub_period_updates,
        "pub_entries": r.pub_entries,
        "pub_bytes": r.pub_bytes,
        "enum_ms_per_offer": 1000.0 * r.enum_time_s / max(r.offered, 1),
        "rank_ms_per_decision": 1000.0 * r.rank_time_s / max(r.decision_count, 1),
        "decision_count": r.decision_count,
    }


def _worker(task: dict) -> tuple[str, int, dict]:
    link_cfg = task["link_cfg"]
    p = task["policy"]
    pol = AdvertisementPolicy(
        period=p["period"],
        trigger=p["trigger"],
        trigger_mode=p["trigger_mode"],
        commit_latency=p["commit_latency"],
        level=p["level"],
        q=p.get("q", 3),
        stagger=p.get("stagger", True),
        period_spread=p.get("period_spread", 0.3),
    )
    rc_d = task["run_cfg"]
    cfg = RunConfig(
        spec=task["spec"],
        graph_cfg=link_cfg,
        policy=pol,
        n_requests=rc_d["n_requests"],
        warmup_requests=rc_d["warmup_requests"],
        k=rc_d["k"],
        k_oracle=rc_d.get("k_oracle", 64),
        max_attempts=rc_d["max_attempts"],
        arrival_rate=rc_d.get("arrival_rate", 1.0),
        mean_duration=rc_d.get("mean_duration", 60.0),
        bandwidth=rc_d.get("bandwidth", 20.0),
        d_max=rc_d.get("d_max", 300.0),
        demand_choices=tuple(rc_d["demand_choices"]) if rc_d.get("demand_choices") else None,
        demand_range=tuple(rc_d["demand_range"]) if rc_d.get("demand_range") else None,
        min_transit=rc_d.get("min_transit", 0),
        simple_routes=rc_d.get("simple_routes", True),
        decouple_oracle=rc_d.get("decouple_oracle", True),
        no_ledger=rc_d.get("no_ledger", False),
    )
    method = task["method"]
    chooser = bl.CHOOSERS.get(method)
    seed = task["seed"]
    collect = task.get("collect", False)
    r = run_method(method, chooser, cfg, seed, collect=collect)
    rec = serialize_result(r)
    if collect:
        arr = np.array([0.0 if adm else 1.0 for _, _, adm in r.per_request], dtype=float)
        rec["window200_blocking"] = [
            float(arr[i : i + 200].mean()) for i in range(0, len(arr), 200)
        ]
    return task["key"], seed, rec


def run_batch(tasks: list[dict], workers: int, label: str) -> dict[str, list[dict]]:
    t0 = time.perf_counter()
    print(f"[{label}] launching {len(tasks)} trajectories on {workers} workers...", flush=True)
    grouped: dict[str, list[dict]] = {}
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            key, _seed, rec = fut.result()
            grouped.setdefault(key, []).append(rec)
            done += 1
            if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                dt = time.perf_counter() - t0
                print(f"  [{label}] {done}/{len(tasks)} done ({dt:.1f}s)", flush=True)
    for key in grouped:
        grouped[key].sort(key=lambda r: r["seed"])
    print(f"[{label}] finished in {time.perf_counter() - t0:.1f}s", flush=True)
    return grouped


def save_json(name: str, payload: dict) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    tmp = path + ".tmp"
    payload["meta"] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "fingerprints": source_fingerprints(),
    }
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)
    print(f"wrote {path}", flush=True)
    return path


def make_task(key: str, method: str, seed: int, link_cfg: dict,
              period: float = 40.0, trigger: float = 0.25,
              trigger_mode: str = "drift_symmetric", commit_latency: float = 2.0,
              level: str = "mesh", q: int = 3, period_spread: float = 0.3,
              n_requests: int = 2000, warmup_requests: int = 400,
              k: int = 8, max_attempts: int = 3, mean_duration: float = 60.0,
              d_max: float = 300.0,
              spec: dict | None = None, no_ledger: bool = False,
              demand_choices=None, demand_range=None, collect: bool = False) -> dict:
    return {
        "key": key,
        "method": method,
        "seed": seed,
        "link_cfg": link_cfg,
        "spec": spec or BASE_SPEC,
        "policy": {
            "period": period,
            "trigger": trigger,
            "trigger_mode": trigger_mode,
            "commit_latency": commit_latency,
            "level": level,
            "q": q,
            "stagger": True,
            "period_spread": period_spread,
        },
        "run_cfg": {
            "n_requests": n_requests,
            "warmup_requests": warmup_requests,
            "k": k,
            "k_oracle": 64,
            "max_attempts": max_attempts,
            "arrival_rate": 1.0,
            "mean_duration": mean_duration,
            "bandwidth": 20.0,
            "d_max": d_max,
            "demand_choices": demand_choices,
            "demand_range": demand_range,
            "min_transit": 0,
            "simple_routes": True,
            "decouple_oracle": True,
            "no_ledger": no_ledger,
        },
        "collect": collect,
    }


def run_pilot(workers: int) -> None:
    link = load_link_cfg()
    tasks = []
    for mode in ("timer_only", "drift_drop_only", "drift_symmetric"):
        for period in (10.0, 40.0, 320.0):
            for s in PILOT_WORLDS:
                tasks.append(make_task(
                    f"pilot_warmup|{mode}|p{int(period)}|shortest",
                    "advertised_shortest", s, link,
                    period=period, trigger_mode=mode, level="mesh",
                    n_requests=2000, warmup_requests=0, collect=True,
                ))
    for level, q in [("mesh", 3), ("mesh_eligible", 3), ("mesh_widest", 3), ("pathlet", 3)]:
        for m in ("advertised_shortest", "max_advertised_margin"):
            for s in PILOT_WORLDS:
                tasks.append(make_task(
                    f"pilot_summary|{level}|q{q}|{m}", m, s, link,
                    period=40.0, trigger_mode="drift_symmetric",
                    level=level, q=q, n_requests=2000, warmup_requests=400,
                ))
    grouped = run_batch(tasks, workers, "pilot")
    save_json("pilot_convergence.json", {"worlds": PILOT_WORLDS, "results": grouped})


def run_study1(workers: int) -> None:
    link = load_link_cfg()
    tasks = []
    periods_all = [10.0, 20.0, 40.0, 80.0, 160.0, 320.0]
    periods_3 = [10.0, 40.0, 320.0]
    triggers = ["timer_only", "drift_drop_only", "drift_symmetric"]

    for mode in triggers:
        for per in periods_all:
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s1|{mode}|p{int(per)}|r3|advertised_shortest",
                    "advertised_shortest", s, link,
                    period=per, trigger_mode=mode, level="mesh", max_attempts=3,
                ))
    for mode in triggers:
        for per in periods_3:
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s1|{mode}|p{int(per)}|r1|advertised_shortest",
                    "advertised_shortest", s, link,
                    period=per, trigger_mode=mode, level="mesh", max_attempts=1,
                ))
    for per in periods_all:
        for m in ("max_advertised_margin", "age_aware_rule",
                  "age_discounted_widest", "fewest_domains", "random_candidate"):
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s1|drift_symmetric|p{int(per)}|r3|{m}", m, s, link,
                    period=per, trigger_mode="drift_symmetric", level="mesh", max_attempts=3,
                ))
    for s in CONFIRMATORY_WORLDS:
        tasks.append(make_task(
            "s1|oracle|fresh_oracle", "fresh_oracle", s, link,
            period=40.0, trigger_mode="drift_symmetric", level="mesh", max_attempts=3,
        ))
    for mode in ("timer_only", "drift_drop_only"):
        for per in periods_3:
            for m in ("max_advertised_margin", "age_aware_rule"):
                for s in CONFIRMATORY_WORLDS:
                    tasks.append(make_task(
                        f"s1|{mode}|p{int(per)}|r3|{m}", m, s, link,
                        period=per, trigger_mode=mode, level="mesh", max_attempts=3,
                    ))
    for per in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        for s in CONFIRMATORY_WORLDS:
            tasks.append(make_task(
                f"s1_frontier|timer_only|p{int(per)}|t0.25|advertised_shortest",
                "advertised_shortest", s, link,
                period=per, trigger_mode="timer_only", level="mesh", max_attempts=3,
            ))
    for mode in ("drift_drop_only", "drift_symmetric"):
        for th in (0.10, 0.50, 0.75):
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s1_frontier|{mode}|p320|t{th:.2f}|advertised_shortest",
                    "advertised_shortest", s, link,
                    period=320.0, trigger=th, trigger_mode=mode, level="mesh", max_attempts=3,
                ))

    grouped = run_batch(tasks, workers, "study1")
    save_json("study1_triggers.json", {
        "worlds": CONFIRMATORY_WORLDS,
        "n_requests": 2000,
        "warmup_requests": 400,
        "results": grouped,
    })


def run_study2(workers: int) -> None:
    link = load_link_cfg()
    tasks = []
    summaries = [
        ("node", 1),
        ("star", 1),
        ("mesh", 1),
        ("mesh_eligible", 1),
        ("mesh_widest", 1),
        ("pathlet", 2),
        ("pathlet", 3),
        ("pathlet", 5),
    ]
    methods = [
        "advertised_shortest",
        "max_advertised_margin",
        "age_aware_rule",
        "age_discounted_widest",
        "fewest_domains",
        "random_candidate",
    ]
    for level, q in summaries:
        tag = f"{level}{q}" if level == "pathlet" else level
        for m in methods:
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s2|drift_symmetric|{tag}|{m}", m, s, link,
                    period=40.0, trigger_mode="drift_symmetric",
                    level=level, q=q, max_attempts=3,
                ))
    for level, q in [("mesh", 1), ("mesh_eligible", 1), ("mesh_widest", 1),
                     ("pathlet", 2), ("pathlet", 3), ("pathlet", 5)]:
        tag = f"{level}{q}" if level == "pathlet" else level
        for m in ("advertised_shortest", "max_advertised_margin", "age_aware_rule"):
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s2|timer_only|{tag}|{m}", m, s, link,
                    period=40.0, trigger_mode="timer_only",
                    level=level, q=q, max_attempts=3,
                ))
    for level, q in [("mesh", 1), ("mesh_eligible", 1), ("pathlet", 3)]:
        tag = f"{level}{q}" if level == "pathlet" else level
        for m in ("advertised_shortest", "max_advertised_margin"):
            for s in CONFIRMATORY_WORLDS:
                tasks.append(make_task(
                    f"s2|drift_drop_only|{tag}|{m}", m, s, link,
                    period=40.0, trigger_mode="drift_drop_only",
                    level=level, q=q, max_attempts=3,
                ))

    grouped = run_batch(tasks, workers, "study2")
    save_json("study2_summaries.json", {
        "worlds": CONFIRMATORY_WORLDS,
        "n_requests": 2000,
        "warmup_requests": 400,
        "results": grouped,
    })


def run_study3(workers: int) -> None:
    link = load_link_cfg()
    tasks = []
    budgets = [(8, 1), (8, 3), (64, 1), (64, 3), (64, 64)]
    for level in ("node", "star", "mesh", "mesh_eligible"):
        for k, rcap in budgets:
            for m in ("advertised_shortest", "max_advertised_margin"):
                for s in CONFIRMATORY_WORLDS:
                    tasks.append(make_task(
                        f"s3|{level}|M{k}|R{rcap}|{m}", m, s, link,
                        period=40.0, trigger_mode="drift_symmetric",
                        level=level, k=k, max_attempts=rcap,
                    ))
    grouped = run_batch(tasks, workers, "study3")
    save_json("study3_budgets.json", {
        "worlds": CONFIRMATORY_WORLDS,
        "n_requests": 2000,
        "warmup_requests": 400,
        "results": grouped,
    })


def run_study4(workers: int) -> None:
    link = load_link_cfg()
    tasks = []
    latencies = [0.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    for level in ("mesh", "mesh_eligible"):
        for lc in latencies:
            for m in ("advertised_shortest", "max_advertised_margin", "age_aware_rule"):
                for s in CONFIRMATORY_WORLDS:
                    tasks.append(make_task(
                        f"s4|ledger|{level}|Lc{int(lc)}|{m}", m, s, link,
                        period=40.0, trigger_mode="drift_symmetric",
                        commit_latency=lc, level=level, max_attempts=3,
                    ))
        for lc in (2.0, 25.0):
            for m in ("advertised_shortest", "max_advertised_margin", "age_aware_rule"):
                for s in CONFIRMATORY_WORLDS:
                    tasks.append(make_task(
                        f"s4|no_ledger|{level}|Lc{int(lc)}|{m}", m, s, link,
                        period=40.0, trigger_mode="drift_symmetric",
                        commit_latency=lc, level=level, max_attempts=3,
                        no_ledger=True,
                    ))
    grouped = run_batch(tasks, workers, "study4")
    save_json("study4_ledger.json", {
        "worlds": CONFIRMATORY_WORLDS,
        "n_requests": 2000,
        "warmup_requests": 400,
        "results": grouped,
    })


def run_study5(workers: int) -> None:
    link = load_link_cfg()
    tasks = []
    regimes = [
        ("mixed_discrete", dict(demand_choices=(10.0, 20.0, 40.0))),
        ("mixed_continuous", dict(demand_range=(10.0, 40.0))),
        ("light_load", dict(mean_duration=30.0)),
        ("heavy_load", dict(mean_duration=100.0)),
        ("tight_delay", dict(d_max=100.0)),
        ("ba_interior", dict(spec=BA_SPEC)),
        ("usnet_interior", dict(spec=USNET_SPEC)),
    ]
    for rname, kw in regimes:
        for mode in ("timer_only", "drift_drop_only", "drift_symmetric"):
            for per in (10.0, 320.0):
                for s in ROBUSTNESS_WORLDS:
                    tasks.append(make_task(
                        f"s5|{rname}|trig|{mode}|p{int(per)}|shortest",
                        "advertised_shortest", s, link,
                        period=per, trigger_mode=mode, level="mesh", **kw,
                    ))
        for level, q in [("mesh", 1), ("mesh_eligible", 1),
                         ("mesh_widest", 1), ("pathlet", 3)]:
            tag = f"{level}{q}" if level == "pathlet" else level
            for m in ("advertised_shortest", "max_advertised_margin"):
                for s in ROBUSTNESS_WORLDS:
                    tasks.append(make_task(
                        f"s5|{rname}|sum|{tag}|{m}", m, s, link,
                        period=40.0, trigger_mode="drift_symmetric",
                        level=level, q=q, **kw,
                    ))
    for mode in ("timer_only", "drift_drop_only", "drift_symmetric"):
        for per in (10.0, 320.0):
            for s in ROBUSTNESS_WORLDS:
                tasks.append(make_task(
                    f"s5|horizon2x|trig|{mode}|p{int(per)}|shortest",
                    "advertised_shortest", s, link,
                    period=per, trigger_mode=mode, level="mesh",
                    n_requests=3600, warmup_requests=400,
                ))
    for level, q in [("mesh", 1), ("mesh_eligible", 1),
                     ("mesh_widest", 1), ("pathlet", 3)]:
        tag = f"{level}{q}" if level == "pathlet" else level
        for s in ROBUSTNESS_WORLDS:
            tasks.append(make_task(
                f"s5|horizon2x|sum|{tag}|shortest",
                "advertised_shortest", s, link,
                period=40.0, trigger_mode="drift_symmetric",
                level=level, q=q, n_requests=3600, warmup_requests=400,
            ))

    grouped = run_batch(tasks, workers, "study5")
    save_json("study5_robustness.json", {
        "worlds": ROBUSTNESS_WORLDS,
        "results": grouped,
    })


def run_study6() -> None:
    from scripts import diag_signal_interdomain as dsi
    from gtnq.interdomain.reward import RewardSpec

    out = {}
    configs = [
        ("one_try_g95_mesh", dict(gamma=0.95, trainer_consistent=False, trigger_mode="drift_symmetric")),
        ("fallback_g90_mesh", dict(gamma=0.90, trainer_consistent=True, trigger_mode="drift_symmetric")),
        ("one_try_g95_drop", dict(gamma=0.95, trainer_consistent=False, trigger_mode="drift_drop_only")),
        ("fallback_g90_drop", dict(gamma=0.90, trainer_consistent=True, trigger_mode="drift_drop_only")),
    ]
    for name, kw in configs:
        spec = RewardSpec(gamma=kw["gamma"])
        rows = []
        for s in ROBUSTNESS_WORLDS:
            rows.extend(dsi.run_seed(
                s, period=40.0, n_requests=800, spec=spec,
                commit_latency=2.0, period_spread=0.3,
                trigger_mode=kw["trigger_mode"],
                simple_routes=True,
                trainer_consistent=kw["trainer_consistent"],
                warmup_requests=200,
            ))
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
        disc = [r for r, d in zip(multi, differ_mask) if d]
        q2_cond = float(np.mean([r["argmax_is_first"] for r in disc])) if disc else float("nan")
        out[name] = {
            "decisions_total": len(rows),
            "decisions_multi": len(multi),
            "n_discriminating": len(disc),
            "share_differ": float(np.mean(differ_mask)),
            "q1_within_range": q1_within,
            "q1_across_std": q1_across,
            "q2_argmax_first": q2,
            "q2_cond_argmax_first": q2_cond,
            "q3_signal_pct": 100.0 * q3,
            "gamma": spec.gamma,
            "trainer_consistent": kw["trainer_consistent"],
            "trigger_mode": kw["trigger_mode"],
        }
        print(f"  [study6] {name}: multi={len(multi)} q1={q1_within:.4f} q3={100*q3:.3f}%", flush=True)
    save_json("study6_reward_diag.json", {"worlds": ROBUSTNESS_WORLDS, "results": out})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="pilot",
                    choices=["pilot", "study1", "study2", "study3", "study4", "study5", "study6", "all"])
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()

    if args.study == "pilot":
        run_pilot(args.workers)
    elif args.study == "study1":
        run_study1(args.workers)
    elif args.study == "study2":
        run_study2(args.workers)
    elif args.study == "study3":
        run_study3(args.workers)
    elif args.study == "study4":
        run_study4(args.workers)
    elif args.study == "study5":
        run_study5(args.workers)
    elif args.study == "study6":
        run_study6()
    elif args.study == "all":
        run_study1(args.workers)
        run_study2(args.workers)
        run_study3(args.workers)
        run_study4(args.workers)
        run_study5(args.workers)
        run_study6()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
