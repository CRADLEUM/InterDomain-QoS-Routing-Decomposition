from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import run_paperb_rev2 as rv
from gtnq.interdomain import baselines as bl
from gtnq.interdomain.experiment import RunConfig, run_method
from gtnq.interdomain.install import FAILURE_KINDS
from gtnq.interdomain.ledger import AdvertisementPolicy

ROOT = rv.ROOT
PRIMARY_WORLDS = list(range(70000, 70020))
_RV_MAKE_TASK = rv.make_task

OPTIONS = {
    "out": None,
    "search": "baseline",
    "installer": "per_domain_promise",
    "arrival_rate": 1.0,
    "drift_delay": None,
    "drift_loss": None,
    "worlds": None,
    "arms": None,
    "robustness_worlds": None,
    "overwrite_ok": False,
}

POLICY_DEFAULTS = {"drift_delay": None, "drift_loss": None,
                   "band_edges": (0.5, 0.75, 0.9, 1.0), "beta": 20.0}
RUN_DEFAULTS = {"bandwidth_dominance": False, "installer": "per_domain_promise",
                "fresh_view": False, "max_domains": 6}


def make_task(key, method, seed, link_cfg, *, arrival_rate=None, installer=None,
              bandwidth_dominance=None, fresh_view=False, max_domains=6,
              drift_delay=None, drift_loss=None, band_edges=None, beta=20.0,
              **kw):
    task = _RV_MAKE_TASK(key, method, seed, link_cfg, **kw)
    if bandwidth_dominance is None:
        bandwidth_dominance = OPTIONS["search"] == "aware"
    task["policy"].update({
        "drift_delay": OPTIONS["drift_delay"] if drift_delay is None else drift_delay,
        "drift_loss": OPTIONS["drift_loss"] if drift_loss is None else drift_loss,
        "band_edges": tuple(band_edges) if band_edges else POLICY_DEFAULTS["band_edges"],
        "beta": float(beta),
    })
    task["run_cfg"].update({
        "arrival_rate": float(OPTIONS["arrival_rate"] if arrival_rate is None
                              else arrival_rate),
        "bandwidth_dominance": bool(bandwidth_dominance),
        "installer": installer or OPTIONS["installer"],
        "fresh_view": bool(fresh_view),
        "max_domains": int(max_domains),
    })
    return task


def serialize(r) -> dict:
    rec = rv.serialize_result(r)
    for kind in FAILURE_KINDS:
        rec[f"first_fail_{kind}"] = int(r.first_fail_kinds.get(kind, 0))
        rec[f"all_fail_{kind}"] = int(r.all_fail_kinds.get(kind, 0))
    rec["fresh_view_advertise_s"] = r.fresh_view_time_s
    top = max(r.cand_len_hist, default=-1)
    rec["cand_len_hist"] = [int(r.cand_len_hist.get(n, 0)) for n in range(top + 1)]
    return rec


def _worker(task: dict):
    p = task["policy"]
    pol = AdvertisementPolicy(
        period=p["period"], trigger=p["trigger"], trigger_mode=p["trigger_mode"],
        commit_latency=p["commit_latency"], level=p["level"], q=p.get("q", 3),
        stagger=p.get("stagger", True), period_spread=p.get("period_spread", 0.3),
        drift_delay=p.get("drift_delay"), drift_loss=p.get("drift_loss"),
        band_edges=tuple(p.get("band_edges", POLICY_DEFAULTS["band_edges"])),
        beta=p.get("beta", POLICY_DEFAULTS["beta"]),
    )
    rc = task["run_cfg"]
    cfg = RunConfig(
        spec=task["spec"], graph_cfg=task["link_cfg"], policy=pol,
        n_requests=rc["n_requests"], warmup_requests=rc["warmup_requests"],
        k=rc["k"], k_oracle=rc.get("k_oracle", 64), max_attempts=rc["max_attempts"],
        arrival_rate=rc.get("arrival_rate", 1.0),
        mean_duration=rc.get("mean_duration", 60.0),
        bandwidth=rc.get("bandwidth", 20.0), d_max=rc.get("d_max", 300.0),
        demand_choices=tuple(rc["demand_choices"]) if rc.get("demand_choices") else None,
        demand_range=tuple(rc["demand_range"]) if rc.get("demand_range") else None,
        min_transit=rc.get("min_transit", 0),
        simple_routes=rc.get("simple_routes", True),
        decouple_oracle=rc.get("decouple_oracle", True),
        no_ledger=rc.get("no_ledger", False),
        bandwidth_dominance=rc.get("bandwidth_dominance", False),
        installer=rc.get("installer", "per_domain_promise"),
        fresh_view=rc.get("fresh_view", False),
        max_domains=rc.get("max_domains", 6),
    )
    r = run_method(task["method"], bl.CHOOSERS.get(task["method"]), cfg,
                   task["seed"], collect=task.get("collect", False))
    rec = serialize(r)
    if task.get("collect"):
        arr = np.array([0.0 if adm else 1.0 for _, _, adm in r.per_request])
        rec["window200_blocking"] = [float(arr[i:i + 200].mean())
                                     for i in range(0, len(arr), 200)]
    return task["key"], task["seed"], rec


def _filter(tasks):
    if OPTIONS["arms"]:
        pat = re.compile(OPTIONS["arms"])
        tasks = [t for t in tasks if pat.search(t["key"])]
    if OPTIONS["worlds"]:
        seeds = sorted({t["seed"] for t in tasks})[: OPTIONS["worlds"]]
        tasks = [t for t in tasks if t["seed"] in seeds]
    return tasks


def run_batch(tasks, workers, label):
    tasks = _filter(tasks)
    if not tasks:
        raise SystemExit(f"[{label}] no tasks left after --arms/--worlds filters")
    t0 = time.perf_counter()
    print(f"[{label}] {len(tasks)} trajectories on {workers} workers", flush=True)
    grouped: dict[str, list[dict]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            key, _seed, rec = fut.result()
            grouped.setdefault(key, []).append(rec)
            if i % max(1, len(tasks) // 10) == 0 or i == len(tasks):
                print(f"  [{label}] {i}/{len(tasks)} ({time.perf_counter() - t0:.0f}s)",
                      flush=True)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["seed"])
    seeds = sorted({t["seed"] for t in tasks})
    for key, rows in grouped.items():
        if [r["seed"] for r in rows] != seeds and not key.startswith("pilot"):
            raise RuntimeError(f"{key}: worlds {[r['seed'] for r in rows]} != {seeds}")
    print(f"[{label}] finished in {time.perf_counter() - t0:.0f}s", flush=True)
    return grouped


def source_fingerprints() -> dict[str, str]:
    files = sorted(
        [os.path.join("gtnq", "interdomain", f)
         for f in os.listdir(os.path.join(ROOT, "gtnq", "interdomain")) if f.endswith(".py")]
        + [os.path.join("gtnq", f) for f in ("graph.py", "oracle.py", "qos.py")]
        + [os.path.join("scripts", "run_paperb_rev2.py"),
           os.path.join("scripts", "run_paperb_rev4.py"),
           os.path.join("configs", "base.yaml")])
    out = {}
    for rel in files:
        with open(os.path.join(ROOT, rel), "rb") as fh:
            out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _out_path(name: str) -> str:
    if not OPTIONS["out"]:
        raise SystemExit("--out is required")
    out = os.path.abspath(os.path.expanduser(OPTIONS["out"]))
    if os.path.commonpath([out, os.path.join(ROOT, "runs", "paperb_rev2")]) == \
            os.path.join(ROOT, "runs", "paperb_rev2"):
        raise SystemExit("refusing to write into runs/paperb_rev2/ (delivered evidence)")
    return os.path.join(out, name)


def save_json(name: str, payload: dict) -> str:
    path = _out_path(name)
    if os.path.exists(path) and not OPTIONS["overwrite_ok"]:
        raise FileExistsError(f"{path} exists; choose a new --out")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if OPTIONS["worlds"]:
        payload["worlds"] = sorted({r["seed"] for rows in payload["results"].values()
                                    for r in rows if isinstance(r, dict)})
    payload["meta"] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "argv": sys.argv,
        "options": {k: v for k, v in OPTIONS.items() if k != "overwrite_ok"},
        "sha256": source_fingerprints(),
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=1, allow_nan=True)
    os.replace(tmp, path)
    print(f"wrote {path}", flush=True)
    return path


def legacy(n: int, workers: int) -> None:
    saved = {k: getattr(rv, k) for k in ("make_task", "run_batch", "save_json",
                                         "ROBUSTNESS_WORLDS")}
    rv.make_task = make_task
    rv.run_batch = run_batch
    rv.save_json = lambda name, payload: save_json(
        f"{name[:-5]}_{OPTIONS['search']}.json", payload)
    if OPTIONS["robustness_worlds"]:
        rv.ROBUSTNESS_WORLDS = PRIMARY_WORLDS[: OPTIONS["robustness_worlds"]]
    try:
        getattr(rv, f"run_study{n}")(workers)
    finally:
        for k, v in saved.items():
            setattr(rv, k, v)


SUMMARY_TAGS = {"node": ("node", 1), "star": ("star", 1), "mesh": ("mesh", 1),
                "mesh_eligible": ("mesh_eligible", 1), "mesh_widest": ("mesh_widest", 1),
                "pathlet2": ("pathlet", 2), "pathlet3": ("pathlet", 3),
                "pathlet5": ("pathlet", 5), "fastwide": ("fastwide", 1)}
CORE = ("mesh", "mesh_eligible", "mesh_widest", "pathlet3", "fastwide")
RANKERS2 = ("advertised_shortest", "max_advertised_margin")
METHODS6 = ("advertised_shortest", "max_advertised_margin", "age_aware_rule",
            "age_discounted_widest", "fewest_domains", "random_candidate")
STRESS = [
    ("mixed_discrete", dict(demand_choices=(10.0, 20.0, 40.0))),
    ("mixed_continuous", dict(demand_range=(10.0, 40.0))),
    ("light_load", dict(mean_duration=30.0)),
    ("heavy_load", dict(mean_duration=100.0)),
    ("tight_delay", dict(d_max=100.0)),
    ("ba_interior", dict(spec=rv.BA_SPEC)),
    ("usnet_interior", dict(spec=rv.USNET_SPEC)),
    ("horizon2x", dict(n_requests=3600, warmup_requests=400)),
]


def _sum(tag):
    level, q = SUMMARY_TAGS[tag]
    return dict(level=level, q=q)


def _save(name, worlds, tasks, workers, label):
    save_json(f"{name}_{OPTIONS['search']}.json",
              {"worlds": worlds, "n_requests": None, "results": run_batch(tasks, workers, label)})


def study_fastwide(workers):
    link = rv.load_link_cfg()
    tasks = []
    for m in METHODS6:
        for s in PRIMARY_WORLDS:
            tasks.append(make_task(f"s2|drift_symmetric|fastwide|{m}", m, s, link,
                                   period=40.0, trigger_mode="drift_symmetric",
                                   max_attempts=3, **_sum("fastwide")))
    for m in ("advertised_shortest", "max_advertised_margin", "age_aware_rule"):
        for s in PRIMARY_WORLDS:
            tasks.append(make_task(f"s2|timer_only|fastwide|{m}", m, s, link,
                                   period=40.0, trigger_mode="timer_only",
                                   max_attempts=3, **_sum("fastwide")))
    for rname, kw in STRESS:
        for m in RANKERS2:
            for s in PRIMARY_WORLDS:
                tasks.append(make_task(f"s5|{rname}|sum|fastwide|{m}", m, s, link,
                                       period=40.0, trigger_mode="drift_symmetric",
                                       **_sum("fastwide"), **kw))
    _save("fastwide", PRIMARY_WORLDS, tasks, workers, "fastwide")


def study_triggers(workers):
    link = rv.load_link_cfg()
    mixed = dict(demand_choices=(10.0, 20.0, 40.0))
    tasks = []
    for tag in ("mesh_eligible", "pathlet3"):
        for m in RANKERS2:
            for mode in ("timer_only", "drift_symmetric", "band", "drift_drop_only"):
                for per in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0):
                    for s in PRIMARY_WORLDS:
                        tasks.append(make_task(
                            f"c1|{tag}|{mode}|p{int(per)}|t0.25|{m}", m, s, link,
                            period=per, trigger_mode=mode, **_sum(tag), **mixed))
            for mode in ("drift_symmetric", "drift_drop_only"):
                for th in (0.10, 0.50, 0.75):
                    for s in PRIMARY_WORLDS:
                        tasks.append(make_task(
                            f"c1|{tag}|{mode}|p320|t{th:.2f}|{m}", m, s, link,
                            period=320.0, trigger=th, trigger_mode=mode,
                            **_sum(tag), **mixed))
    _save("c1_triggers", PRIMARY_WORLDS, tasks, workers, "c1")


def study_installer(workers):
    link = rv.load_link_cfg()
    tasks = []
    for tag in ("mesh", "node", "star", "mesh_widest", "pathlet3", "fastwide"):
        for mode in ("per_domain_promise", "advertised_path", "end_to_end"):
            for m in RANKERS2:
                for s in PRIMARY_WORLDS:
                    tasks.append(make_task(f"c2|{tag}|{mode}|{m}", m, s, link,
                                           period=40.0, trigger_mode="drift_symmetric",
                                           installer=mode, **_sum(tag)))
    _save("c2_installer", PRIMARY_WORLDS, tasks, workers, "c2")


def study_fresh_reference(workers):
    link = rv.load_link_cfg()
    tasks = []
    for tag in ("node", "star", "mesh", "mesh_eligible", "mesh_widest",
                "pathlet2", "pathlet3", "pathlet5", "fastwide"):
        for m in RANKERS2:
            for s in PRIMARY_WORLDS:
                tasks.append(make_task(f"c5|fresh_view|{tag}|{m}", m, s, link,
                                       period=40.0, trigger_mode="drift_symmetric",
                                       fresh_view=True, **_sum(tag)))
    _save("c5_fresh_reference", PRIMARY_WORLDS, tasks, workers, "c5")


def study_provisioned(workers):
    if OPTIONS["arrival_rate"] not in (1.0, PROVISIONED_RATE):
        raise SystemExit(f"study c6load uses the pre-registered rate {PROVISIONED_RATE}")
    link = rv.load_link_cfg()
    tasks = []
    for tag in CORE:
        for m in RANKERS2:
            for s in PRIMARY_WORLDS:
                tasks.append(make_task(f"c6|provisioned|{tag}|{m}", m, s, link,
                                       period=40.0, trigger_mode="drift_symmetric",
                                       arrival_rate=PROVISIONED_RATE, **_sum(tag)))
    _save("c6_provisioned", PRIMARY_WORLDS, tasks, workers, "c6load")


def calibrate_load(workers, rates, topology=None):
    link = rv.load_link_cfg()
    extra = {}
    tag = "net12" if topology is None else topology
    if topology is not None:
        extra = dict(spec=topology_spec(topology), max_domains=TOPOLOGIES[topology])
    tasks = []
    for rate in rates:
        for s in rv.PILOT_WORLDS:
            tasks.append(make_task(f"cal|{tag}|rate{rate:g}|mesh|advertised_shortest",
                                   "advertised_shortest", s, link, period=40.0,
                                   trigger_mode="drift_symmetric", arrival_rate=rate,
                                   level="mesh", q=1, **extra))
    grouped = run_batch(tasks, workers, f"calibrate-{tag}")
    for key in sorted(grouped, key=lambda k: float(k.split("|")[2][4:])):
        b = np.mean([r["blocking"] for r in grouped[key]])
        print(f"{key}: MESH blocking {100 * b:.2f}% over pilot worlds", flush=True)
    save_json(f"c6_calibration_{tag}.json", {"worlds": rv.PILOT_WORLDS, "results": grouped})


def topology_spec(name: str) -> dict:
    base = dict(rv.BASE_SPEC)
    if name in ("net12", "net24", "net48"):
        n = int(name[3:])
        base.update(domains=n, extra_links=(2 * n) // 3, name=f"rev4_{name}")
    elif name == "usnet24":
        base.update(domains=24, peering="named", peering_name="usnet",
                    name="rev4_usnet24")
    else:
        raise KeyError(name)
    return base


TOPOLOGIES = {"net12": 6, "net24": 8, "net48": 10, "usnet24": 8}


TOPOLOGY_RATES = {"net12": 1.0, "net24": 1.4, "usnet24": 1.4, "net48": 1.95}

PROVISIONED_RATE = 0.40


def topology_rate(name: str) -> float:
    return TOPOLOGY_RATES[name]


def study_topologies(workers):
    link = rv.load_link_cfg()
    tasks = []
    for topo, cap in TOPOLOGIES.items():
        for tag in CORE:
            for m in RANKERS2:
                for s in PRIMARY_WORLDS:
                    tasks.append(make_task(f"c6|{topo}|{tag}|{m}", m, s, link,
                                           period=40.0, trigger_mode="drift_symmetric",
                                           spec=topology_spec(topo), max_domains=cap,
                                           arrival_rate=topology_rate(topo),
                                           **_sum(tag)))
    _save("c6_topologies", PRIMARY_WORLDS, tasks, workers, "c6topo")


STUDIES = {
    "study1": lambda w: legacy(1, w), "study2": lambda w: legacy(2, w),
    "study3": lambda w: legacy(3, w), "study4": lambda w: legacy(4, w),
    "study5": lambda w: legacy(5, w), "pilot": lambda w: rv_pilot(w),
    "fastwide": study_fastwide, "c1": study_triggers, "c2": study_installer,
    "c5": study_fresh_reference, "c6load": study_provisioned,
    "c6topo": study_topologies,
}


def rv_pilot(workers):
    saved = {k: getattr(rv, k) for k in ("make_task", "run_batch", "save_json")}
    rv.make_task, rv.run_batch = make_task, run_batch
    rv.save_json = lambda name, payload: save_json(name, payload)
    try:
        rv.run_pilot(workers)
    finally:
        for k, v in saved.items():
            setattr(rv, k, v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True, choices=[*STUDIES, "calibrate"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--search", choices=["baseline", "aware"], required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--worlds", type=int, default=None)
    ap.add_argument("--arms", default=None, help="regex on task keys")
    ap.add_argument("--robustness-worlds", type=int, default=None)
    ap.add_argument("--installer", default="per_domain_promise",
                    choices=["per_domain_promise", "advertised_path", "end_to_end"])
    ap.add_argument("--arrival-rate", type=float, default=1.0)
    ap.add_argument("--drift-delay", type=float, default=None)
    ap.add_argument("--drift-loss", type=float, default=None)
    ap.add_argument("--rates", default="0.05,0.075,0.1,0.125,0.15,0.2,0.3,0.5",
                    help="arrival rates for --study calibrate")
    ap.add_argument("--topology", choices=list(TOPOLOGIES), default=None,
                    help="internetwork for --study calibrate (default: primary)")
    a = ap.parse_args()
    OPTIONS.update(out=a.out, search=a.search, installer=a.installer,
                   arrival_rate=a.arrival_rate, drift_delay=a.drift_delay,
                   drift_loss=a.drift_loss, worlds=a.worlds, arms=a.arms,
                   robustness_worlds=a.robustness_worlds)
    _out_path("x")
    if a.study == "calibrate":
        calibrate_load(a.workers, [float(x) for x in a.rates.split(",")], a.topology)
    else:
        STUDIES[a.study](a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
