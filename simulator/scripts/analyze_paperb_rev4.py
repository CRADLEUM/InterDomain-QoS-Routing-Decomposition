from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_paperb_rev4 as rev4

PLAN = ROOT / "runs" / "paperb_rev4" / "PLAN.md"
REV2 = ROOT / "runs" / "paperb_rev2"
BOOT_DRAWS = 200_000
BOOT_SEED = 20261220
SHORT, MARGIN = "advertised_shortest", "max_advertised_margin"
STRESS = [name for name, _ in rev4.STRESS]
LABEL = {"node": "NODE", "star": "STAR", "mesh": "MESH", "mesh_eligible": "ELIG",
         "mesh_widest": "WIDE", "pathlet2": "PTH2", "pathlet3": "PTH3",
         "pathlet5": "PTH5", "fastwide": "FASTWIDE"}


def plan_hashes() -> dict[str, str]:
    return dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$",
                           PLAN.read_text(), re.M))


class Runs:

    def __init__(self, base: Path):
        self.base = base
        self.files: dict[str, dict] = {}
        want = plan_hashes()
        edits = PLAN.with_name("SOURCE_EDITS.tsv")
        now = dict(line.split("\t")[::2] for line in edits.read_text().splitlines()[1:]) if edits.exists() else {}
        for path in sorted(base.glob("*/*.json")):
            data = json.loads(path.read_text())
            got = data["meta"]["sha256"]
            bad = [f for f in want if got.get(f) not in (want[f], now.get(f, want[f]))]
            if bad:
                raise SystemExit(f"{path}: source hashes differ from PLAN.md: {bad}")
            self.files[f"{path.parent.name}/{path.name}"] = data
        print(f"Loaded {len(self.files)} result files from {base}; "
              f"every file's sha256 table matches PLAN.md.")

    def rows(self, key: str, search: str = "aware"):
        hits = [d for name, d in self.files.items()
                if d["meta"]["options"]["search"] == search and key in d["results"]]
        if not hits:
            return None
        if len(hits) > 1:
            raise SystemExit(f"{key} ({search}) appears in {len(hits)} files")
        rows = hits[0]["results"][key]
        if [r["seed"] for r in rows] != list(range(70000, 70000 + len(rows))):
            raise SystemExit(f"{key}: unexpected worlds {[r['seed'] for r in rows]}")
        return rows


def rev2_rows(file: str, key: str):
    return json.loads((REV2 / file).read_text())["results"][key]


def vec(rows, field="blocking"):
    return np.array([float(r[field]) for r in rows])


def kib(rows):
    return np.array([r["pub_bytes"] / 1024.0 for r in rows])


def bca(*samples, statistic):
    if all(np.ptp(s) == 0 for s in samples):
        v = float(statistic(*samples, axis=-1))
        return v, v
    res = stats.bootstrap(samples, statistic, paired=True, vectorized=True,
                          n_resamples=BOOT_DRAWS, method="BCa", confidence_level=0.95,
                          rng=np.random.default_rng(BOOT_SEED))
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def sign_flip_p(d: np.ndarray) -> float:
    n = len(d)
    obs = abs(d.mean())
    hits = 0
    total = 0
    lo = min(n, 16)
    low_signs = np.array(list(itertools.product((1.0, -1.0), repeat=lo)))
    low_part = low_signs @ d[:lo]
    for high in itertools.product((1.0, -1.0), repeat=n - lo):
        s = low_part + (np.array(high) @ d[lo:] if n > lo else 0.0)
        hits += int(np.count_nonzero(np.abs(s / n) >= obs - 1e-12))
        total += len(s)
    return hits / total


def contrast(a, b, scale=100.0):
    d = scale * (np.asarray(a) - np.asarray(b))
    lo, hi = bca(d, statistic=lambda x, axis=-1: np.mean(x, axis=axis))
    return {"est": float(d.mean()), "lo": lo, "hi": hi, "p": sign_flip_p(d),
            "worlds_neg": int((d < 0).sum()), "worlds_pos": int((d > 0).sum()), "n": len(d)}


def recovery_ratio(mesh, elig, pth):
    m, e, p = (vec(x, "blocked") for x in (mesh, elig, pth))

    def stat(m, e, p, axis=-1):
        return (m.sum(axis) - e.sum(axis)) / (m.sum(axis) - p.sum(axis))

    lo, hi = bca(m, e, p, statistic=stat)
    return {"est": float(stat(m, e, p)), "lo": lo, "hi": hi,
            "counts": (int(m.sum()), int(e.sum()), int(p.sum()))}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = running
    return out


def fmt(c, unit="pp"):
    return (f"{c['est']:+.2f} {unit} [{c['lo']:+.2f}, {c['hi']:+.2f}], "
            f"sign-flip p = {c['p']:.3g} ({c['worlds_neg']} worlds lower, "
            f"{c['worlds_pos']} higher, of {c['n']})")


def s2(tag, rank=SHORT, trig="drift_symmetric"):
    return f"s2|{trig}|{tag}|{rank}"


def s5(regime, tag, rank=SHORT):
    if regime == "horizon2x" and tag != "fastwide":
        return f"s5|horizon2x|sum|{tag}|shortest" if rank == SHORT else None
    return f"s5|{regime}|sum|{tag}|{rank}"


def headline(R: Runs) -> None:
    print("\n=== Self-check: delivered (baseline search) recovery ratio ===")
    base = {t: rev2_rows("study2_summaries.json", s2(t)) for t in
            ("mesh", "mesh_eligible", "pathlet3")}
    rb = recovery_ratio(base["mesh"], base["mesh_eligible"], base["pathlet3"])
    print(f"Baseline search, delivered logs: R = {100 * rb['est']:.1f}% "
          f"[{100 * rb['lo']:.1f}, {100 * rb['hi']:.1f}], blocked MESH/ELIG/PTH3 = "
          f"{rb['counts']}")
    if round(100 * rb["est"], 1) != 96.2:
        raise SystemExit("self-check failed: the delivered ratio is 96.2%")

    print("\n=== Study 2 setting, aware search, advertised-shortest, 20 worlds ===")
    tags = ["node", "star", "mesh", "mesh_eligible", "mesh_widest", "pathlet2",
            "pathlet3", "pathlet5", "fastwide"]
    rows = {t: R.rows(s2(t)) for t in tags}
    if any(rows[t] is None for t in ("mesh", "mesh_eligible", "mesh_widest", "pathlet3",
                                     "fastwide")):
        print("PENDING: arms 1 and 2 are not complete.")
        return
    for t in tags:
        if rows[t] is None:
            continue
        b = vec(rows[t])
        print(f"  {LABEL[t]:9s} blocking {100 * b.mean():6.2f}%   "
              f"KiB/world {kib(rows[t]).mean():8.1f}   "
              f"cond. first fail {100 * vec(rows[t], 'setup_failure_rate').mean():5.2f}%")

    r = recovery_ratio(rows["mesh"], rows["mesh_eligible"], rows["pathlet3"])
    print(f"\nR (aware) = {100 * r['est']:.1f}% [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]; "
          f"blocked MESH/ELIG/PTH3 = {r['counts']}  (baseline: {100 * rb['est']:.1f}%)")

    H = {}
    H["H1 PTH3 - MESH"] = contrast(vec(rows["pathlet3"]), vec(rows["mesh"]))
    H["H2 ELIG - MESH"] = contrast(vec(rows["mesh_eligible"]), vec(rows["mesh"]))
    H["H3 FASTWIDE - PTH3"] = contrast(vec(rows["fastwide"]), vec(rows["pathlet3"]))
    H["H4 FASTWIDE - WIDE"] = contrast(vec(rows["fastwide"]), vec(rows["mesh_widest"]))
    H["H5 FASTWIDE - PTH3 (KiB)"] = contrast(kib(rows["fastwide"]), kib(rows["pathlet3"]), 1.0)
    for reg, hid in (("mixed_discrete", "H6"), ("mixed_continuous", "H7")):
        fw, p3 = R.rows(s5(reg, "fastwide")), R.rows(s5(reg, "pathlet3"))
        if fw is not None and p3 is not None:
            H[f"{hid} FASTWIDE - PTH3, {reg}"] = contrast(vec(fw), vec(p3))
    print("\nConfirmatory family (H1 to H7):")
    adj = holm({k: v["p"] for k, v in H.items()}) if len(H) == 7 else None
    for k, c in H.items():
        unit = "KiB" if "KiB" in k else "pp"
        extra = f", Holm p = {adj[k]:.3g}" if adj else ""
        print(f"  {k:34s} {fmt(c, unit)}{extra}")
    if adj is None:
        print(f"  Holm adjustment PENDING: {7 - len(H)} of 7 contrasts need arm 3 (Study 5).")
    ratio = kib(rows["fastwide"]).mean() / kib(rows["pathlet3"]).mean()
    print(f"  KiB ratio FASTWIDE/PTH3 = {ratio:.3f}; WIDE/PTH3 = "
          f"{kib(rows['mesh_widest']).mean() / kib(rows['pathlet3']).mean():.3f}")

    print("\n=== B2 rule: delay-promise share of first-attempt failures (aware, shortest) ===")
    worst = 0.0
    for t in tags:
        if rows[t] is None:
            continue
        ff = sum(x["setup_failures"] for x in rows[t])
        dp = sum(x["first_fail_delay_promise"] for x in rows[t])
        kinds = {k: sum(x[f"first_fail_{k}"] for x in rows[t])
                 for k in rev4.FAILURE_KINDS}
        share = dp / ff if ff else 0.0
        worst = max(worst, share)
        print(f"  {LABEL[t]:9s} {100 * share:5.1f}% of {ff} first failures; {kinds}")
    print(f"  Largest share {100 * worst:.1f}%: "
          + ("ABOVE 10%, run arm 13 (--drift-delay 0.25)." if worst > 0.10
             else "not above 10%; arm 13 is not needed."))

    print("\n=== Stop rule (PLAN.md Section 7) ===")
    flags = []
    if r["est"] < 0.80:
        flags.append(f"R = {100 * r['est']:.1f}% is below 80%")
    h1 = H["H1 PTH3 - MESH"]
    if not (h1["est"] < 0 and h1["hi"] < 0):
        flags.append("H1 is not negative with an interval below zero")
    flips = wide_vs_pth3_flips(R)
    if flips is None:
        print("  WIDE vs PTH3 winner check PENDING (needs arm 3).")
    elif flips >= 2:
        flags.append(f"WIDE vs PTH3 winner flips in {flips} of 8 stress settings")
    print("  STOP AND REPORT: " + "; ".join(flags) if flags
          else "  No stop condition met (so far).")


def wide_vs_pth3_flips(R: Runs):
    old_all = json.loads((REV2 / "study5_robustness.json").read_text())["results"]
    flips, rows_out = 0, []
    for reg in STRESS:
        kw, kp = s5(reg, "mesh_widest"), s5(reg, "pathlet3")
        new_w, new_p = R.rows(kw), R.rows(kp)
        if new_w is None or new_p is None:
            return None
        old = vec(old_all[kw]).mean() - vec(old_all[kp]).mean()
        new = vec(new_w).mean() - vec(new_p).mean()
        flip = (old < 0) != (new < 0)
        flips += flip
        rows_out.append(f"  {reg:17s} WIDE - PTH3: delivered (baseline, 10 worlds) "
                        f"{100 * old:+.2f} pp; aware, 20 worlds {100 * new:+.2f} pp"
                        + ("  FLIP" if flip else ""))
    print("\n".join(rows_out))
    return flips


SECTIONS = {"headline": headline}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.expanduser("~/paperb-runs/rev4"))
    ap.add_argument("--section", choices=list(SECTIONS), action="append")
    a = ap.parse_args()
    R = Runs(Path(a.runs))
    for name in a.section or list(SECTIONS):
        SECTIONS[name](R)


if __name__ == "__main__":
    main()
