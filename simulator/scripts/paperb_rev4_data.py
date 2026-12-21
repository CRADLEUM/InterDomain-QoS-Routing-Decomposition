from __future__ import annotations

import itertools
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REV4 = ROOT / "runs" / "paperb_rev4"
REV2 = ROOT / "runs" / "paperb_rev2"
PLAN = REV4 / "PLAN.md"
WORLDS = list(range(70000, 70020))
BOOT_DRAWS = 200_000
BOOT_SEED = 20261220
SHORT, MARGIN, AGE = "advertised_shortest", "max_advertised_margin", "age_aware_rule"
RANKERS = [SHORT, MARGIN, AGE, "age_discounted_widest", "fewest_domains", "random_candidate"]
SUMMARIES = ["node", "star", "mesh", "mesh_eligible", "mesh_widest",
             "pathlet2", "pathlet3", "pathlet5", "fastwide"]
CORE = ["mesh", "mesh_eligible", "mesh_widest", "pathlet3", "fastwide"]
STRESS = ["mixed_discrete", "mixed_continuous", "light_load", "heavy_load",
          "tight_delay", "ba_interior", "usnet_interior", "horizon2x"]
PERIODS = [10, 20, 40, 80, 160, 320]
LAGS = [0, 2, 5, 10, 25, 50, 100]
MEAN_HOLDING = 60.0
FAILURE_KINDS = ["delay_promise", "bandwidth", "link_bandwidth", "loss",
                 "e2e_delay", "endpoint", "other"]

FILES = {
    "s1": "a10_study1_aware/study1_triggers_aware.json",
    "s2": "a01_study2_aware/study2_summaries_aware.json",
    "fw": "a02_fastwide_aware/fastwide_aware.json",
    "s3": "a04_study3_aware/study3_budgets_aware.json",
    "s4": "a10_study4_aware/study4_ledger_aware.json",
    "s5": "a03_study5_aware/study5_robustness_aware.json",
    "c1": "a05_c1_triggers/c1_triggers_aware.json",
    "c2": "a06_c2_installer/c2_installer_aware.json",
    "c5": "a07_c5_fresh/c5_fresh_reference_aware.json",
    "c6load": "a08_c6_load/c6_provisioned_aware.json",
    "c6topo": "a09_c6_topologies/c6_topologies_aware.json",
    "s5base": "a11_study5_baseline/study5_robustness_baseline.json",
    "fwbase": "a12_fastwide_baseline/fastwide_baseline.json",
    "s2dd": "a13_study2_driftdelay/study2_summaries_aware.json",
    "fwdd": "a13_fastwide_driftdelay/fastwide_aware.json",
}
EXPECTED_OPTIONS = {
    "s5base": ("baseline", None), "fwbase": ("baseline", None),
    "s2dd": ("aware", 0.25), "fwdd": ("aware", 0.25),
}


def plan_hashes() -> dict[str, str]:
    return dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$",
                           PLAN.read_text(), re.M))


def source_hashes() -> dict[str, str]:
    out = plan_hashes()
    edits = REV4 / "SOURCE_EDITS.tsv"
    if edits.exists():
        for line in edits.read_text().splitlines()[1:]:
            path, original, released = line.split("\t")
            assert out[path] == original != released
            out[path] = released
    return out


def validate(r: dict) -> bool:
    return (
        r["declined_voluntary"] == r["post_install_violations"] == 0
        and r["offered"] == r["blocked"] + r["admitted"] == r["feasible"] + r["infeasible"]
        and r["feasible"] == r["admitted"] + r["feasible_no_candidate"] + r["feasible_exhausted"]
        and r["infeasible"] == r["infeasible_no_candidate"] + r["infeasible_exhausted"]
        and r["blocked"] == r["no_candidate"] + r["setup_exhausted"]
        and r["attempted"] == r["admitted"] + r["setup_exhausted"]
        and r["setup_failures"] == r["crankback_installs"] + r["setup_exhausted"]
        and r["pub_bytes"] == 32 * (r["pub_updates"] + r["pub_entries"])
        and r["blocking"] == r["blocked"] / r["offered"]
        and sum(r[f"first_fail_{k}"] for k in FAILURE_KINDS) == r["setup_failures"]
    )


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    path = REV4 / FILES[name]
    data = json.loads(path.read_text())
    want = plan_hashes()
    got = data["meta"]["sha256"]
    bad = [f for f in want if got.get(f) != want[f]]
    if bad:
        raise SystemExit(f"{path}: source hashes differ from PLAN.md: {bad}")
    opts = data["meta"]["options"]
    search, delay = EXPECTED_OPTIONS.get(name, ("aware", None))
    if opts["search"] != search or opts.get("drift_delay") != delay:
        raise SystemExit(f"{path}: options {opts} do not match {search}/{delay}")
    for key, rows in data["results"].items():
        if [r["seed"] for r in rows] != WORLDS:
            raise SystemExit(f"{path} {key}: worlds are not 70000 to 70019 in order")
        for r in rows:
            horizon = 3200 if "|horizon2x|" in key else 1600
            if r["offered"] != horizon or not validate(r):
                raise SystemExit(f"{path} {key} world {r['seed']}: inconsistent record")
    return data["results"]


@lru_cache(maxsize=None)
def load_rev2(name: str) -> dict:
    path, = REV2.glob(f"{name}_*.json")
    return json.loads(path.read_text())["results"]


def cell(name: str, key: str) -> list[dict]:
    res = load(name)
    if key not in res:
        raise KeyError(f"{key} not in {FILES[name]}")
    return res[key]


def s2key(tag, rank=SHORT, trig="drift_symmetric"):
    return f"s2|{trig}|{tag}|{rank}"


def s2rows(tag, rank=SHORT, trig="drift_symmetric", search="aware", delay=False):
    if search == "baseline":
        if tag == "fastwide":
            return cell("fwbase", s2key(tag, rank, trig))
        return load_rev2("study2")[s2key(tag, rank, trig)]
    if delay:
        return cell("fwdd" if tag == "fastwide" else "s2dd", s2key(tag, rank, trig))
    return cell("fw" if tag == "fastwide" else "s2", s2key(tag, rank, trig))


def s5rows(regime, tag, rank=SHORT, search="aware"):
    if tag == "fastwide":
        return cell("fw" if search == "aware" else "fwbase", f"s5|{regime}|sum|fastwide|{rank}")
    if regime == "horizon2x":
        if rank != SHORT:
            raise KeyError("horizon2x has the shortest ranker only")
        key = f"s5|horizon2x|sum|{tag}|shortest"
    else:
        key = f"s5|{regime}|sum|{tag}|{rank}"
    return cell("s5" if search == "aware" else "s5base", key)


def vec(rows, field="blocking") -> np.ndarray:
    return np.array([float(r[field]) for r in rows])


def kib(rows) -> np.ndarray:
    return vec(rows, "pub_bytes") / 1024.0


def mean(rows, field="blocking") -> float:
    if field == "pub_bytes":
        return float(kib(rows).mean())
    return float(math.fsum(float(r[field]) for r in rows) / len(rows))


def pct(rows, field="blocking") -> float:
    return 100.0 * mean(rows, field)


def bca(*samples, statistic):
    if all(np.ptp(s) == 0 for s in samples):
        v = float(statistic(*samples, axis=-1))
        return v, v
    res = stats.bootstrap(samples, statistic, paired=True, vectorized=True,
                          n_resamples=BOOT_DRAWS, method="BCa", confidence_level=0.95,
                          rng=np.random.default_rng(BOOT_SEED))
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


@lru_cache(maxsize=4)
def _low_signs(lo: int) -> np.ndarray:
    return np.array(list(itertools.product((1.0, -1.0), repeat=lo)))


def sign_flip_p(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    n = len(d)
    obs = abs(d.mean())
    lo = min(n, 16)
    low_part = _low_signs(lo) @ d[:lo]
    hits = total = 0
    for high in itertools.product((1.0, -1.0), repeat=n - lo):
        s = low_part + (np.array(high) @ d[lo:] if n > lo else 0.0)
        hits += int(np.count_nonzero(np.abs(s / n) >= obs - 1e-12))
        total += len(s)
    return hits / total


def contrast(a, b, scale=100.0) -> dict:
    d = scale * (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    lo, hi = bca(d, statistic=lambda x, axis=-1: np.mean(x, axis=axis))
    return {"est": float(d.mean()), "lo": lo, "hi": hi, "p": sign_flip_p(d),
            "neg": int((d < 0).sum()), "pos": int((d > 0).sum()), "n": len(d)}


def recovery_ratio(mesh, elig, pth) -> dict:
    m, e, p = (vec(x, "blocked") for x in (mesh, elig, pth))

    def stat(m, e, p, axis=-1):
        return (m.sum(axis) - e.sum(axis)) / (m.sum(axis) - p.sum(axis))

    lo, hi = bca(m, e, p, statistic=stat)
    return {"est": 100 * float(stat(m, e, p)), "lo": 100 * lo, "hi": 100 * hi,
            "mesh": int(m.sum()), "elig": int(e.sum()), "pth": int(p.sum())}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = running
    return out


def mser5(series: np.ndarray) -> int:
    x = np.asarray(series, dtype=float)
    k = len(x) // 5
    z = x[: 5 * k].reshape(k, 5).mean(axis=1)
    best, arg = math.inf, 0
    for d in range(0, k // 2 + 1):
        tail = z[d:]
        v = float(((tail - tail.mean()) ** 2).sum()) / (k - d) ** 2
        if v < best - 1e-15:
            best, arg = v, d
    return arg
