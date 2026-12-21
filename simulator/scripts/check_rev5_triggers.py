import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperb_rev4_data as d

E, Q, W = "mesh_eligible", "pathlet3", "mesh_widest"


def c1(summary, rule, period):
    return d.cell("c1", f"c1|{summary}|{rule}|p{period}|t0.25|{d.SHORT}")


def counts(rows):
    if [r["seed"] for r in rows] != d.WORLDS or {r["offered"] for r in rows} != {1600}:
        raise ValueError("World order or number of offers changed")
    return d.vec(rows, "blocked")


def change(summary, rule):
    return counts(c1(summary, rule, 320)) - counts(c1(summary, rule, 10))


def stale(summary):
    fresh = d.cell("c5", f"c5|fresh_view|{summary}|{d.SHORT}")
    return counts(d.s2rows(summary)) - counts(fresh)


def interval(values, signed=False, kib=False):
    diffs = np.asarray(values) if kib else np.asarray(values) / 16.0
    lo, hi = d.bca(diffs, statistic=np.mean)
    if kib:
        return f"${diffs.mean():.1f}$~KiB $[{lo:.1f}, {hi:.1f}]$"
    mean = f"{diffs.mean():+.2f}" if signed else f"{diffs.mean():.2f}"
    return f"${mean}$~pp $[{lo:.2f}, {hi:.2f}]$"


def rate(rows, field="blocking", digits=2):
    return f"${d.pct(rows, field):.{digits}f}\\%$"


def claims():
    results, ledger = "06-results", "06b-ledger"
    for mode in ("timer_only", "drift_symmetric", "band", "drift_drop_only"):
        vols = [d.mean(c1(E, mode, p), "pub_bytes") for p in d.PERIODS]
        if not np.all(np.diff(vols) < 0):
            raise ValueError(f"Unexpected direction of publication cost for {mode}")
    yield results, "the changes are " + interval(change(Q, "drift_symmetric")) + \
        " and " + interval(change(Q, "band"), signed=True)
    attenuation = [interval(change(t, "timer_only") - change(t, "band")) for t in (E, Q)]
    yield results, "reduced the increase in blocking by " + attenuation[0] + \
        r" on \elig{} and " + attenuation[1] + r" on \pathlet{3}"
    windows = [c1(Q, "drift_symmetric", p) for p in (10, 320)]
    t0, t1 = [d.mean(w, "pub_period_updates") for w in windows]
    e0, e1 = [d.mean(w, "pub_trigger_updates") for w in windows]
    before = f"{e0:,.0f}".replace(",", "{,}")
    after = f"{e1:,.2f}".replace(",", "{,}")
    yield results, (f"fell from ${t0:.2f}$ to ${t1:.2f}$, while event updates "
                    f"rose from ${before}$ to ${after}$")
    drift, band = (c1(Q, mode, 40) for mode in ("drift_symmetric", "band"))
    yield results, r"On \pathlet{3} the saving is " + interval(d.kib(drift) - d.kib(band), kib=True) + \
        " and the blocking difference is " + interval(counts(band) - counts(drift))
    fault = [d.cell("s1", f"s1|drift_drop_only|p{p}|r3|{d.SHORT}") for p in (10, 320)]
    for field, phrase in [("setup_failure_rate", "faulty trigger $F_c$ falls from "),
                          ("no_candidate_share", "without a candidate rises from "),
                          ("setup_exhausted_share", "decline in exhausted setups from ")]:
        yield results, phrase + " to ".join(rate(r, field) for r in fault)
    end = [d.cell("c2", f"c2|{t}|end_to_end|{d.SHORT}") for t in (W, Q)]
    yield results, "block fewer offers (" + " and ".join(rate(x) for x in end) + ", respectively)"
    yield results, r"excess blocking of \elig{} over \pathlet{3} is " + interval(stale(E) - stale(Q))
    yield results, r"corresponding change for \wide{} is " + interval(stale(W) - stale(Q))
    zero, two = (d.cell("s4", f"s4|ledger|{E}|Lc{lag}|{d.AGE}") for lag in (0, 2))
    yield ledger, "up from " + rate(two, "dom_eta_mean_post", 1) + " at $L_c=2$"
    yield ledger, "$F_c$ reaches " + rate(two, "setup_failure_rate") + " and blocking rises from " + \
        rate(zero) + " to " + rate(two) + ", a change of " + interval(counts(two) - counts(zero))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--data-only", action="store_true")
    options.add_argument("--sections", type=Path)
    args = parser.parse_args()
    sections = args.sections or d.ROOT.parent / "Elsevier-CompElecEng" / "sections"
    compare = (args.sections is not None or sections.is_dir()) and not args.data_only
    failed = []
    for n, (source, snippet) in enumerate(claims(), 1):
        print(source, snippet)
        if compare and snippet not in " ".join((sections / (source + ".tex")).read_text().split()):
            failed.append(snippet)
    if failed:
        raise SystemExit(f"Unmatched claims: {failed}")
    print(f"Recomputed {n} Rev5 statements on the original 20 paired worlds." +
          (" All matched manuscript text." if compare else " Data-only mode."))


if __name__ == "__main__":
    main()
