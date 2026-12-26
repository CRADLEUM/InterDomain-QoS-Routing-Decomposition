from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperb_rev4_data as D

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ROOT / "Elsevier-CompElecEng" / "sections"
PILOT = D.ROOT / "runs" / "paperb_rev4" / "pilot"
CONVERGENCE = D.ROOT / "runs" / "paperb_rev2" / "pilot_convergence.json"
S, M, A = D.SHORT, D.MARGIN, D.AGE
OK, BAD = [], []


def text(name: str) -> str:
    return " ".join((SECTIONS / f"{name}.tex").read_text().split())


TEXT = {n: text(n) for n in ["01-introduction", "03-system-model", "04-method",
                             "05-evaluation-setup", "06-results", "06b-ledger",
                             "07-discussion", "08-conclusion", "06c-validation-a", "06d-validation-b"]}
MAIN = ROOT / "Elsevier-CompElecEng" / "Elsevier-CompElecEng_InterDomain-QoS-Routing-Decomposition.tex"
_m = MAIN.read_text()
TEXT["abstract"] = " ".join(_m[_m.index(r"\begin{abstract}"):_m.index(r"\end{abstract}")].split())
TEXT["letter"] = " ".join((ROOT / "Elsevier-CompElecEng" / "cover_letter_Computers_Electrical_Engineering.tex").read_text().split())
TEXT["highlights"] = " ".join((ROOT / "Elsevier-CompElecEng" / "highlights.txt").read_text().split())


def need(sec: str, snippet: str) -> None:
    s = " ".join(snippet.split())
    (OK if s in TEXT[sec] else BAD).append((sec, s))


def fact(label: str, cond: bool) -> None:
    (OK if cond else BAD).append(("fact", label))


def f2(x: float) -> str:
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def P(x: float) -> str:
    return f"${f2(x)}\\%$"


def iv(c: dict) -> str:
    return f"$[{f2(c['lo'])}, {f2(c['hi'])}]$"


def mag(c: dict) -> str:
    return f"${f2(c['est'])}$~pp {iv(c)}"


def sgn(c: dict) -> str:
    return f"${c['est']:+.2f}$~pp {iv(c)}"


def n_(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}".replace(",", "{,}")


def con(a, b, field="blocking") -> dict:
    return D.contrast(D.vec(a, field), D.vec(b, field))


def kib_con(a, b) -> dict:
    return D.contrast(D.kib(a), D.kib(b), 1.0)


def same(a, b, fields=("blocked", "setup_failures", "attempted", "admitted")) -> bool:
    return all(x[f] == y[f] for x, y in zip(a, b) for f in fields)


def kibm(rows) -> float:
    return float(D.kib(rows).mean())


def setup():
    sec = "05-evaluation-setup"
    total = sum(len(D.load(f)) * len(D.WORLDS) for f in D.FILES)
    need(sec, f"The main simulation grid contains ${n_(total)}$ trajectory records.")
    viol = sum(r["post_install_violations"] for f in D.FILES
               for rows in D.load(f).values() for r in rows)
    fact("no scored admission violated a bound", viol == 0)
    need(sec, f"This gives ${n_(1600 * len(D.WORLDS))}$ offers per setting.")

    conv = json.loads(CONVERGENCE.read_text())["results"]
    series = {k: [r["window200_blocking"] for r in v]
              for k, v in conv.items() if "window200_blocking" in v[0]}

    def mser(z):
        z = np.asarray(z, float)
        k = len(z)
        best, arg = np.inf, 0
        for d in range(0, k // 2 + 1):
            t = z[d:]
            v = float(((t - t.mean()) ** 2).sum()) / (k - d) ** 2
            if v < best - 1e-15:
                best, arg = v, d
        return arg

    on_mean = [200 * mser(np.mean(v, axis=0)) for v in series.values()]
    per_world = [200 * mser(w) for v in series.values() for w in v]
    fact("MSER on the mean selects 200 arrivals everywhere", set(on_mean) == {200})
    need(sec, f"it selects 200 arrivals in all {['zero','one','two','three','four','five','six','seven','eight','nine'][len(on_mean)]} pilot configurations")
    need(sec, f"it selects more than 400 arrivals in {sum(x > 400 for x in per_world)} of {len(per_world)} series")

    def cal(fname, key):
        c = json.loads((PILOT / f"c6_calibration_{fname}.json").read_text())
        rows = c["results"][key]
        assert [r["seed"] for r in rows] == list(range(60000, 60005))
        return D.pct(rows)

    need(sec, f"The rate $\\Lambda=0.40$ gives ${f2(cal('net12_provisioned_refine', 'cal|rate0.4|mesh|advertised_shortest'))}\\%$ on the pilot worlds.")
    need(sec, f"$24.96\\%$ on the pilot worlds")
    fact("12-domain pilot reference", f2(cal("net12", "cal|net12|rate1|mesh|advertised_shortest")) == "24.96")
    a = cal("net24", "cal|net24|rate1.4|mesh|advertised_shortest")
    b = cal("net48_refine", "cal|net48|rate1.95|mesh|advertised_shortest")
    c = cal("usnet24", "cal|usnet24|rate1.4|mesh|advertised_shortest")
    need(sec, f"give ${f2(a)}\\%$, ${f2(b)}\\%$ and ${f2(c)}\\%$ for 24, 48 and USNET domains")
    return cal


def triggers():
    sec = "06-results"
    s1 = lambda trig, p, rank=S: D.cell("s1", f"s1|{trig}|p{p}|r3|{rank}")
    need(sec, f"raises $F_c$ by {mag(con(s1('timer_only', 320), s1('timer_only', 10), 'setup_failure_rate'))}")
    need(sec, f"and blocking by {mag(con(s1('timer_only', 320), s1('timer_only', 10)))}")
    need(sec, f"lowers $F_c$ by {mag(con(s1('drift_drop_only', 10), s1('drift_drop_only', 320), 'setup_failure_rate'))}")
    c1 = con(s1("drift_drop_only", 320), s1("drift_drop_only", 10))
    need(sec, f"while it raises blocking by {mag(c1)}")
    c0 = con(s1("timer_only", 320), s1("timer_only", 10))
    fact("both blocking changes in all 20 worlds", c0["pos"] == 20 and c1["pos"] == 20)
    fnc = [sum(r["feasible_no_candidate"] for r in s1("drift_drop_only", p)) for p in (10, 320)]
    need(sec, f"rise from ${n_(fnc[0])}$ to ${n_(fnc[1])}$")

    sym = {p: s1("drift_symmetric", p) for p in D.PERIODS}
    fact("symmetric drift: identical counts at all six periods",
         all(same(sym[p], sym[10]) for p in D.PERIODS))
    need(sec, f"Blocking stays at {P(D.pct(sym[10]))} and $F_c$ at {P(D.pct(sym[10], 'setup_failure_rate'))}")
    need(sec, f"falls from ${n_(kibm(sym[10]), 1)}$ to ${n_(kibm(sym[320]), 1)}$~KiB")
    for rank in [S, M, "fewest_domains", "random_candidate"]:
        fact(f"symmetric drift invariant under {rank}",
             all(same(s1("drift_symmetric", p, rank), s1("drift_symmetric", 10, rank)) for p in D.PERIODS))
    for rank in [A, "age_discounted_widest"]:
        fact(f"{rank} varies with the period",
             not all(same(s1("drift_symmetric", p, rank), s1("drift_symmetric", 10, rank)) for p in D.PERIODS))
    ages = [D.pct(s1("drift_symmetric", p, A)) for p in D.PERIODS]
    need(sec, f"age-aware from {P(min(ages))} to {P(max(ages))}")

    c = lambda tag, trig, p, t="0.25", rank=S: D.cell("c1", f"c1|{tag}|{trig}|p{p}|t{t}|{rank}")
    E, Q = "mesh_eligible", "pathlet3"
    need(sec, f"blocking rises by {mag(con(c(E, 'timer_only', 320), c(E, 'timer_only', 10)))} on \\elig{{}}")
    need(sec, f"{mag(con(c(Q, 'timer_only', 320), c(Q, 'timer_only', 10)))} on \\pathlet{{3}}")
    need(sec, f"the change is {sgn(con(c(E, 'drift_symmetric', 320), c(E, 'drift_symmetric', 10)))} on \\elig{{}}")
    need(sec, f"under the band trigger it is {sgn(con(c(E, 'band', 320), c(E, 'band', 10)))}")
    need(sec, f"Its blocking differs by {sgn(con(c(E, 'band', 40), c(E, 'drift_symmetric', 40)))} on \\elig{{}}")
    k = kib_con(c(E, "drift_symmetric", 40), c(E, "band", 40))
    need(sec, f"it publishes ${k['est']:.1f}$~KiB $[{k['lo']:.1f}, {k['hi']:.1f}]$ less")
    need(sec, f"On \\pathlet{{3}} the saving is ${kib_con(c(Q, 'drift_symmetric', 40), c(Q, 'band', 40))['est']:.1f}$~KiB")
    hi = c(E, "drift_symmetric", 320, "0.75")
    lo = c(E, "drift_symmetric", 320)
    need(sec, f"cuts the volume of \\elig{{}} from {kibm(lo):.0f} to {kibm(hi):.0f}~KiB")
    need(sec, f"changes blocking by {sgn(con(hi, lo))}")
    need(sec, f"it blocks {P(D.pct(c(E, 'drift_drop_only', 320)))} of offers on \\elig{{}}, against {P(D.pct(lo))} under symmetric drift")

    rise = lambda tag, trig: con(c(tag, trig, 320), c(tag, trig, 10))["est"]
    timer = [rise(t, "timer_only") for t in (E, Q)]
    event = [rise(t, k) for t in (E, Q) for k in ("drift_symmetric", "band")]
    need("01-introduction", f"a period of 320 instead of 10 time units raised blocking by ${min(timer):.2f}$ to ${max(timer):.2f}$~pp")
    need("01-introduction", f"With them the change was at most ${max(map(abs, event)):.2f}$~pp")
    at = [(t, p) for t in (E, Q) for p in D.PERIODS]
    fact("event triggers use more bytes than the timer at every period",
         all(min(kibm(c(t, k, p)) for k in ("drift_symmetric", "band")) > kibm(c(t, "timer_only", p)) for t, p in at))
    fact("the timer matters far less under event triggers", max(map(abs, event)) < 0.1 * min(timer))
    for where in ("abstract", "highlights"):
        need(where, "Event-triggered updates make timers matter less but cost more traffic")
    fact("the band uses fewer bytes than drift at every period, with blocking within 0.2 pp",
         all(kibm(c(t, "band", p)) < kibm(c(t, "drift_symmetric", p))
             and abs(D.pct(c(t, "band", p)) - D.pct(c(t, "drift_symmetric", p))) < 0.2 for t, p in at))
    fact("faulty trigger: a longer period lowers F_c and raises blocking on both summaries",
         all(D.pct(c(t, "drift_drop_only", 320), "setup_failure_rate") < D.pct(c(t, "drift_drop_only", 10), "setup_failure_rate")
             and rise(t, "drift_drop_only") > 0 for t in (E, Q)))


def summaries():
    sec = "06-results"
    m, e, w, q = (D.s2rows(t) for t in ["mesh", "mesh_eligible", "mesh_widest", "pathlet3"])
    blocked = lambda rows: sum(r["blocked"] for r in rows)
    need(sec, f"\\mesh{{}} blocks ${n_(blocked(m))}$, \\elig{{}} blocks ${n_(blocked(e))}$ and \\pathlet{{3}} blocks ${n_(blocked(q))}$")
    h1, h2 = con(m, q), con(m, e)
    need(sec, f"\\pathlet{{3}} reduces blocking by {mag(h1)} and \\elig{{}} by {mag(h2)}")
    fact("H1 and H2 hold in all 20 worlds", h1["pos"] == 20 and h2["pos"] == 20)
    H = {"H1": D.contrast(D.vec(q), D.vec(m)), "H2": D.contrast(D.vec(e), D.vec(m)),
         "H3": D.contrast(D.vec(D.s2rows("fastwide")), D.vec(q)),
         "H4": D.contrast(D.vec(D.s2rows("fastwide")), D.vec(w)),
         "H5": D.contrast(D.kib(D.s2rows("fastwide")), D.kib(q), 1.0)}
    for reg, h in [("mixed_discrete", "H6"), ("mixed_continuous", "H7")]:
        H[h] = D.contrast(D.vec(D.s5rows(reg, "fastwide")), D.vec(D.s5rows(reg, "pathlet3")))
    holm = D.holm({k: v["p"] for k, v in H.items()})
    need(sec, f"($p_{{\\mathrm{{Holm}}}}={holm['H1']:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$)")
    fact("H1 and H2 share the Holm value", f"{holm['H1']:.2g}" == f"{holm['H2']:.2g}")
    r = D.recovery_ratio(m, e, q)
    need(sec, f"recovers ${r['est']:.1f}\\%$ $[{r['lo']:.1f}, {r['hi']:.1f}]$ of the gain of three pathlets")
    rb = D.recovery_ratio(*(D.s2rows(t, search="baseline") for t in ["mesh", "mesh_eligible", "pathlet3"]))
    need(sec, f"Under the baseline search this share was ${rb['est']:.1f}\\%$")
    need(sec, f"\\pathlet{{3}} blocks {mag(con(e, q))} fewer offers than \\elig{{}}")
    dr = [D.s2rows(t, trig="drift_drop_only") for t in ["mesh", "mesh_eligible", "pathlet3"]]
    need(sec, f"the three summaries block {P(D.pct(dr[0]))}, {P(D.pct(dr[1]))} and {P(D.pct(dr[2]))}")
    need(sec, f"and \\elig{{}} recovers ${D.recovery_ratio(*dr)['est']:.1f}\\%$ of the gain")
    need(sec, f"Under symmetric drift the same summaries block {P(D.pct(m))}, {P(D.pct(e))} and {P(D.pct(q))}")

    need(sec, f"\\wide{{}} blocks {P(D.pct(w))} of offers and \\pathlet{{3}} {P(D.pct(q))}")
    need(sec, f"Their paired difference is {sgn(con(w, q))}")
    wm, qm = D.s2rows("mesh_widest", M), D.s2rows("pathlet3", M)
    cm = con(qm, wm)
    need(sec, f"\\wide{{}} is ahead by {mag(cm)} ($p={cm['p']:.2g}$)")
    need(sec, f"\\wide{{}} publishes ${kibm(w):.1f}$~KiB, ${100 * kibm(w) / kibm(q):.1f}\\%$ of the ${n_(kibm(q), 1)}$~KiB of \\pathlet{{3}}")
    wt, qt = D.s2rows("mesh_widest", trig="timer_only"), D.s2rows("pathlet3", trig="timer_only")
    pubs = {round(D.mean(D.s2rows(t, trig="timer_only"), "pub_updates")) for t in
            ["mesh", "mesh_eligible", "mesh_widest", "pathlet2", "pathlet3", "pathlet5", "fastwide"]}
    need(sec, f"With timer-only updates both publish {pubs.pop()} times")
    fact("equal publication count across per-pair summaries", not pubs)
    need(sec, f"The volumes are then ${kibm(wt):.1f}$ and ${kibm(qt):.1f}$~KiB, a ratio of ${kibm(qt) / kibm(wt):.2f}$")
    need(sec, f"\\wide{{}} blocks {P(D.pct(wt))} against {P(D.pct(qt))}")
    need(sec, f"With max-margin ranking, \\wide{{}} blocks {P(D.pct(wm))}")
    need(sec, f"The fresh-state oracle, which ignores route restrictions, blocks {P(D.pct(D.cell('s1', 's1|oracle|fresh_oracle')))}")

    share = {t: 100 * sum(r["first_fail_delay_promise"] for r in D.s2rows(t))
             / sum(r["setup_failures"] for r in D.s2rows(t)) for t in D.SUMMARIES}
    many = [share[t] for t in ["mesh", "mesh_eligible", "pathlet2", "pathlet3", "pathlet5", "fastwide"]]
    need(sec, f"${min(many):.1f}\\%$ to ${max(many):.1f}\\%$ of first failures have this cause")
    need(sec, f"The share is ${share['node']:.1f}\\%$ and ${share['star']:.1f}\\%$ for \\nodeagg{{}} and \\staragg{{}}, and ${share['mesh_widest']:.1f}\\%$ for \\wide{{}}")
    dd = max(abs(D.pct(D.s2rows(t, delay=True)) - D.pct(D.s2rows(t))) for t in D.SUMMARIES)
    need(sec, f"No summary's blocking changed by more than ${dd:.2f}$~pp")

    det = [S, M, A, "age_discounted_widest", "fewest_domains"]
    spread = {t: max(D.pct(D.s2rows(t, k)) for k in det) - min(D.pct(D.s2rows(t, k)) for k in det)
              for t in D.SUMMARIES}
    pp_ = max(spread[t] for t in ["mesh", "mesh_eligible", "mesh_widest", "pathlet2", "pathlet3", "pathlet5", "fastwide"])
    need(sec, f"mean blocking varies by at most ${pp_:.2f}$~pp for each per-pair summary")
    n = D.s2rows("node")
    need(sec, f"The spread reaches ${spread['node']:.2f}$~pp on \\nodeagg{{}}, where {P(D.pct(n, 'setup_exhausted_share'))} of offers exhaust their attempts")
    return holm


def budgets():
    sec = "06-results"
    s3 = lambda tag, Mx, R, rank=S: D.cell("s3", f"s3|{tag}|M{Mx}|R{R}|{rank}")
    four = ["node", "star", "mesh", "mesh_eligible"]
    fact("M64 and M8 agree on four counts in every world under shortest",
         all(same(s3(t, 8, R), s3(t, 64, R)) for t in four for R in (1, 3)))
    hist = {}
    for r in s3("node", 64, 3):
        for k, v in (r["cand_len_hist"].items() if isinstance(r["cand_len_hist"], dict)
                     else enumerate(r["cand_len_hist"])):
            hist[int(k)] = hist.get(int(k), 0) + v
    tot = sum(hist.values())
    need(sec, f"At $M=64$, ${100 * sum(v for k, v in hist.items() if k > 8) / tot:.1f}\\%$ of \\nodeagg{{}} offers have more than eight candidates")
    need(sec, f"\\nodeagg{{}} moves from {P(D.pct(s3('node', 8, 3, M)))} to {P(D.pct(s3('node', 64, 3, M)))}")
    need(sec, f"and \\elig{{}} from {P(D.pct(s3('mesh_eligible', 8, 3, M)))} to {P(D.pct(s3('mesh_eligible', 64, 3, M)))}")
    r13 = {t: con(s3(t, 8, 1), s3(t, 8, 3)) for t in four}
    need(sec, f"blocking by {mag(r13['node'])} on \\nodeagg{{}}, {mag(r13['star'])} on \\staragg{{}}, {mag(r13['mesh_eligible'])} on \\elig{{}} and {mag(r13['mesh'])} on \\mesh{{}}")
    d = {(t, k): D.pct(s3(t, 64, 3, k)) - D.pct(s3(t, 64, 64, k)) for t in four for k in (S, M)}
    need(sec, f"blocking on \\nodeagg{{}} and \\staragg{{}} by ${d['node', S]:.2f}$ and ${d['star', S]:.2f}$~pp under advertised-shortest, and by ${d['node', M]:.2f}$ and ${d['star', M]:.2f}$~pp under max-margin")
    need(sec, f"On \\mesh{{}} it raises blocking by ${-d['mesh', S]:.2f}$~pp")


def robust(cal):
    sec = "06-results"
    q = lambda reg, t="pathlet3", search="aware": D.s5rows(reg, t, search=search)
    need(sec, f"\\pathlet{{3}} then blocks {mag(con(q('mixed_discrete', 'mesh_eligible'), q('mixed_discrete')))} fewer offers than \\elig{{}}")
    need(sec, f"and {mag(con(q('mixed_continuous', 'mesh_eligible'), q('mixed_continuous')))} fewer under continuous demand")
    fact("continuous demand: MESH and ELIG identical",
         same(q("mixed_continuous", "mesh"), q("mixed_continuous", "mesh_eligible"))
         and D.load("s5")["s5|mixed_continuous|sum|mesh|advertised_shortest"] is not None)
    need(sec, f"both block {P(D.pct(q('mixed_continuous', 'mesh')))}")

    cs = {reg: con(q(reg, "mesh_widest"), q(reg)) for reg in D.STRESS}
    holm = D.holm({k: v["p"] for k, v in cs.items()})
    t = cs["tight_delay"]
    need(sec, f"\\pathlet{{3}} blocks {mag(t)} fewer offers than \\wide{{}} in all 20 worlds")
    fact("tight delay: all 20 worlds", t["pos"] == 20)
    need(sec, f"It blocks {P(D.pct(q('tight_delay', 'mesh_eligible')))}, against {P(D.pct(q('tight_delay')))} for \\pathlet{{3}}, using {kibm(q('tight_delay', 'mesh_eligible')):.0f} instead of ${n_(kibm(q('tight_delay')))}$~KiB")
    ba = con(q("ba_interior"), q("ba_interior", "mesh_widest"))
    need(sec, f"With Barab\\'asi--Albert interiors \\wide{{}} is ahead by {mag(ba)}")
    fact("only tight delay and BA survive Holm",
         {k for k, v in holm.items() if v < 0.05} == {"tight_delay", "ba_interior"})
    need(sec, f"\\wide{{}} is also ahead under continuous demand ({mag(con(q('mixed_continuous'), q('mixed_continuous', 'mesh_widest')))})")
    need(sec, f"and \\pathlet{{3}} is ahead with USNET interiors ({mag(cs['usnet_interior'])})")
    fact("other four settings include zero",
         all(cs[k]["lo"] <= 0 <= cs[k]["hi"] for k in ["mixed_discrete", "light_load", "heavy_load", "horizon2x"]))
    fact("WIDE publishes the fewest bytes in every setting",
         all(kibm(q(reg, "mesh_widest")) == min(kibm(q(reg, x)) for x in D.CORE) for reg in D.STRESS))
    ratio = [kibm(q(reg)) / kibm(q(reg, "mesh_widest")) for reg in D.STRESS]
    need(sec, f"\\pathlet{{3}} uses ${min(ratio):.1f}$ to ${max(ratio):.1f}$ times as much")
    hz = max(abs(D.pct(q("horizon2x", x)) - D.pct(D.s2rows(x))) for x in D.CORE)
    need(sec, f"Doubling the scored horizon changes mean blocking by at most ${hz:.2f}$~pp for the five summaries")

    pv = lambda tag: D.cell("c6load", f"c6|provisioned|{tag}|{S}")
    need(sec, f"\\mesh{{}} blocks {P(D.pct(pv('mesh')))} of offers on the primary worlds, against ${f2(cal('net12_provisioned_refine', 'cal|rate0.4|mesh|advertised_shortest'))}\\%$ on the pilot worlds")
    others = [D.pct(pv(x)) for x in D.CORE if x != "mesh"]
    need(sec, f"The other four summaries block between {P(min(others))} and {P(max(others))}")
    need(sec, f"\\pathlet{{3}} still reduces blocking relative to \\mesh{{}} by {mag(con(pv('mesh'), pv('pathlet3')))}")
    need(sec, f"\\wide{{}} and \\pathlet{{3}} differ by {sgn(con(pv('mesh_widest'), pv('pathlet3')))}")
    need("07-discussion", f"\\elig{{}}, \\wide{{}}, \\pathlet{{3}} and \\fastwide{{}} blocked between {P(min(others))} and {P(max(others))} of offers")
    need("07-discussion", f"\\wide{{}} and \\pathlet{{3}} differed by ${f2(abs(con(pv('mesh_widest'), pv('pathlet3'))['est']))}$~pp")

    tp = lambda topo, tag: D.cell("c6topo", f"c6|{topo}|{tag}|{S}")
    gains = [D.pct(tp(x, "mesh")) - D.pct(tp(x, "pathlet3")) for x in ("net24", "net48", "usnet24")]
    need(sec, f"\\pathlet{{3}} reduces blocking by ${min(gains):.1f}$ to ${max(gains):.1f}$~pp relative to \\mesh{{}}")
    code = (D.ROOT / "scripts" / "run_paperb_rev4.py").read_text()
    fact("the scale runs keep the default delay bound of 300 ms",
         "d_max" not in code[code.index("def study_topologies("):code.index("STUDIES = {")]
         and 'rc.get("d_max", 300.0)' in code)
    rr = [D.recovery_ratio(tp(x, "mesh"), tp(x, "mesh_eligible"), tp(x, "pathlet3"))["est"]
          for x in ("net24", "net48", "usnet24")]
    need(sec, f"\\elig{{}} recovers ${rr[0]:.1f}\\%$, ${rr[1]:.1f}\\%$ and ${rr[2]:.1f}\\%$ of that gain")
    wq = {x: con(tp(x, "mesh_widest"), tp(x, "pathlet3")) for x in ("net24", "usnet24", "net48")}
    need(sec, f"It is {sgn(wq['net24'])} with 24 domains, {sgn(wq['usnet24'])} on USNET and {sgn(wq['net48'])} with 48 domains, where \\pathlet{{3}} is ahead in {wq['net48']['pos']} of 20 worlds")
    fact("net12 topology run equals Study 2",
         all(same(tp("net12", x), D.s2rows(x)) for x in D.CORE))


def search():
    sec = "06-results"
    b = lambda t, reg=None: D.s2rows(t, search="baseline") if reg is None else D.s5rows(reg, t, search="baseline")
    a = lambda t, reg=None: D.s2rows(t) if reg is None else D.s5rows(reg, t)
    need(sec, f"\\wide{{}} blocks {mag(con(b('pathlet3'), b('mesh_widest')))} fewer offers than \\pathlet{{3}} in the primary setting")
    base = {r: con(b("mesh_widest", r), b("pathlet3", r)) for r in D.STRESS}
    fact("baseline: five of eight settings favor WIDE", sum(c["hi"] < 0 for c in base.values()) == 5)
    need(sec, f"lowers \\pathlet{{3}} blocking by {mag(con(b('pathlet3'), a('pathlet3')))} in the primary setting")
    dl = [D.pct(b("pathlet3", r)) - D.pct(a("pathlet3", r)) for r in D.STRESS]
    need(sec, f"and by ${min(dl):.2f}$ to ${max(dl):.2f}$~pp in the stress settings")
    fact("MESH, ELIG and WIDE: four equal primary counts under the two searches",
         all(same(a(t), b(t)) for t in ["mesh", "mesh_eligible", "mesh_widest"]))
    aw = {r: con(a("mesh_widest", r), a("pathlet3", r)) for r in D.STRESS}
    fact("aware: only tight delay and USNET favor PTH3",
         {r for r, c in aw.items() if c["lo"] > 0} == {"tight_delay", "usnet_interior"})
    fact("aware: two settings favor WIDE",
         {r for r, c in aw.items() if c["hi"] < 0} == {"mixed_continuous", "ba_interior"})

    em = lambda rows: D.mean(rows, "enum_ms_per_offer")
    need(sec, f"mean search time per offer is ${em(a('mesh_widest')):.2f}$\\,ms on \\wide{{}}, "
              f"${em(a('fastwide')):.2f}$\\,ms on \\fastwide{{}} and ${em(a('pathlet3')):.2f}$\\,ms on \\pathlet{{3}}, "
              f"compared with ${em(b('pathlet3')):.2f}$\\,ms on \\pathlet{{3}} under the baseline search")
    fact("all deterministic rankers add at most 0.04 ms per decision (<0.01 ms shortest)",
         all(D.mean(D.s2rows(t, k), "rank_ms_per_decision") < 0.04
             for t in D.SUMMARIES for k in [S, M, A, "age_discounted_widest", "fewest_domains"])
         and all(D.mean(D.s2rows(t, S), "rank_ms_per_decision") < 0.01 for t in D.SUMMARIES))
    tp = lambda topo, tag: D.cell("c6topo", f"c6|{topo}|{tag}|{S}")
    need(sec, f"from ${em(tp('net12', 'mesh_widest')):.2f}$\\,ms (\\wide{{}}) and ${em(tp('net12', 'pathlet3')):.2f}$\\,ms (\\pathlet{{3}}) on 12 domains "
              f"to ${em(tp('net24', 'mesh_widest')):.2f}$ and ${em(tp('net24', 'pathlet3')):.2f}$\\,ms on 24 domains, "
              f"${em(tp('usnet24', 'mesh_widest')):.2f}$ and ${em(tp('usnet24', 'pathlet3')):.2f}$\\,ms on 24-domain USNET, "
              f"and ${em(tp('net48', 'mesh_widest')):.2f}$ against ${em(tp('net48', 'pathlet3')):.2f}$\\,ms on 48 domains")
    fw48_ms = em(tp("net48", "fastwide"))
    p348_ms = em(tp("net48", "pathlet3"))
    fw48_byte_save = 100 * (1 - kibm(tp("net48", "fastwide")) / kibm(tp("net48", "pathlet3")))
    need(sec, f"\\fastwide{{}} runs in ${fw48_ms:.2f}$\\,ms (${100 * (1 - fw48_ms / p348_ms):.1f}\\%$ faster than \\pathlet{{3}}) "
              f"alongside its ${fw48_byte_save:.1f}\\%$ byte reduction")


def controls():
    sec = "06-results"
    c2 = lambda tag, inst: D.s2rows(tag) if inst == "per_domain_promise" else D.cell("c2", f"c2|{tag}|{inst}|{S}")
    need(sec, f"\\nodeagg{{}} and \\staragg{{}} block {P(D.pct(c2('node', 'per_domain_promise')))} and {P(D.pct(c2('star', 'per_domain_promise')))} of offers")
    fact("C2 per-domain promise equals Study 2",
         all(same(D.cell("c2", f"c2|{t}|per_domain_promise|{S}"), D.s2rows(t))
             for t in ["node", "star", "mesh", "mesh_widest", "pathlet3", "fastwide"]))
    need(sec, f"they block {P(D.pct(c2('node', 'advertised_path')))} and {P(D.pct(c2('star', 'advertised_path')))}")
    need(sec, f"\\nodeagg{{}} blocks {P(D.pct(c2('node', 'end_to_end')))}, which is {mag(con(c2('mesh', 'end_to_end'), c2('node', 'end_to_end')))} less")
    need(sec, f"Their difference is {sgn(con(c2('mesh_widest', 'advertised_path'), c2('pathlet3', 'advertised_path')))} with the publisher-pinned path and {sgn(con(c2('mesh_widest', 'end_to_end'), c2('pathlet3', 'end_to_end')))} end to end")
    fr = lambda t: D.cell("c5", f"c5|fresh_view|{t}|{S}")
    st = {t: con(D.s2rows(t), fr(t)) for t in ["mesh_eligible", "fastwide", "pathlet3", "mesh_widest", "node", "star"]}
    need(sec, f"Staleness then costs \\elig{{}} {mag(st['mesh_eligible'])}, \\fastwide{{}} ${f2(st['fastwide']['est'])}$~pp, \\pathlet{{3}} {mag(st['pathlet3'])} and \\wide{{}} {mag(st['mesh_widest'])}")
    fresh = [D.pct(fr(t)) for t in ["mesh_eligible", "pathlet3", "fastwide"]]
    fact("fresh ELIG, PTH3 and FW all about 15.1", all(f"{x:.1f}" == "15.1" for x in fresh))
    orc = D.pct(D.cell("s1", "s1|oracle|fresh_oracle"))
    gap = max(abs(x - orc) for x in fresh)
    need(sec, f"lie within ${gap:.2f}$~pp of the fresh-state oracle")
    fact("fresh view barely moves NODE and STAR", abs(st["node"]["est"]) < 0.25 and abs(st["star"]["est"]) < 0.25)


def fastwide(holm):
    sec = "06-results"
    fw, q, w = D.s2rows("fastwide"), D.s2rows("pathlet3"), D.s2rows("mesh_widest")
    need(sec, f"In the primary setting it blocks {P(D.pct(fw))} of offers, {mag(con(fw, q))} more than \\pathlet{{3}} ($p_{{\\mathrm{{Holm}}}}={holm['H3']:.2g}$)")
    need(sec, f"Its difference from \\wide{{}} is {sgn(con(fw, w))} ($p_{{\\mathrm{{Holm}}}}={holm['H4']:.2f}$)")
    m6 = con(D.s5rows("mixed_discrete", "fastwide"), D.s5rows("mixed_discrete", "pathlet3"))
    m7 = con(D.s5rows("mixed_continuous", "fastwide"), D.s5rows("mixed_continuous", "pathlet3"))
    need(sec, f"The differences are {sgn(m6)} and {sgn(m7)}")
    need(sec, f"($p_{{\\mathrm{{Holm}}}}={holm['H6']:.2f}$ and ${holm['H7']:.2f}$)")
    need(sec, f"It uses ${100 * (1 - kibm(fw) / kibm(q)):.1f}\\%$ fewer bytes than \\pathlet{{3}}")
    tp = lambda tag: D.cell("c6topo", f"c6|net48|{tag}|{S}")
    need(sec, f"at {sgn(con(tp('fastwide'), tp('pathlet3')))} with ${100 * kibm(tp('fastwide')) / kibm(tp('pathlet3')):.1f}\\%$ of its bytes")


def ledger():
    sec = "06b-ledger"
    L = lambda t, lag, rank=A, kind="ledger": D.cell("s4", f"s4|{kind}|{t}|Lc{lag}|{rank}")
    E = "mesh_eligible"
    obs = {sum(r["dom_obs_all"] for r in L(t, lag, k)) for t in ["mesh", E] for lag in D.LAGS for k in (S, M, A)}
    need(sec, f"the 20 worlds give ${n_(obs.pop())}$ domain observations")
    fact("same observation count in every setting", not obs)
    fact("no Study 4 arrival read a bootstrap record",
         all(r["dom_bootstrap_frac"] == 0 for k in D.load("s4") for r in D.cell("s4", k)))
    fact("every observation is post-bootstrap",
         all(r["dom_obs_all"] == r["dom_obs_post"] for k in D.load("s4") for r in D.cell("s4", k)))
    need(sec, f"which is ${100 * 2 / D.MEAN_HOLDING:.1f}\\%$ of the mean holding time")
    fact("Fabric 0.542 s over a 15-minute stream is below 1e-3", 0.542 / 900 < 1e-3 < 2 / D.MEAN_HOLDING)
    need(sec, f"varies $L_c$ from 0 to ${100 / D.MEAN_HOLDING:.2f}\\bar h$")
    ca = [D.mean(L(E, lag), "dom_commit_age_post") for lag in D.LAGS if lag > 0]
    need(sec, f"the commit-dated age on \\elig{{}} stays between ${min(ca):.2f}$ and ${max(ca):.2f}$")
    need(sec, f"while the source age rises from ${D.mean(L(E, 2), 'dom_source_age_post'):.2f}$ to ${D.mean(L(E, 100), 'dom_source_age_post'):.2f}$")
    need(sec, f"At $L_c=100$, ${100 * D.mean(L(E, 100), 'dom_eta_mean_post'):.1f}\\%$ of a record's age")
    need(sec, f"On \\mesh{{}} the share is ${100 * D.mean(L('mesh', 100), 'dom_eta_mean_post'):.1f}\\%$ and the source age reaches ${D.mean(L('mesh', 100), 'dom_source_age_post'):.2f}$")
    fc = con(L(E, 100), L(E, 0), "setup_failure_rate")
    bl = con(L(E, 100), L(E, 0))
    need(sec, f"raises $F_c$ from {P(D.pct(L(E, 0), 'setup_failure_rate'))} to {P(D.pct(L(E, 100), 'setup_failure_rate'))}, by {mag(fc)}, and blocking by {mag(bl)}")
    fact("both rise in all 20 worlds", fc["pos"] == 20 and bl["pos"] == 20)
    f2c = con(L(E, 2), L(E, 0), "setup_failure_rate")
    need(sec, f"adds {mag(f2c)} to $F_c$, which is ${100 * f2c['est'] / fc['est']:.1f}\\%$ of the full increase")
    fact("more than a third of the rise in F_c comes at the default delay", f2c["est"] / fc["est"] > 1 / 3)
    eta = [100 * D.mean(L(E, lag), "dom_eta_mean_post") for lag in (2, 100)]
    need("01-introduction", f"omitted on average ${eta[0]:.1f}\\%$ of the record's age at the default delay and ${eta[1]:.1f}\\%$ at the longest delay we studied")
    need("06-results", f"omit on average ${eta[0]:.1f}\\%$ of the record's age at $L_c=2$ and ${eta[1]:.1f}\\%$ at $L_c=100$")
    fact("the wait is over a third of the age at the default delay and over half at longer delays",
         eta[0] > 100 / 3 and all(D.mean(L(E, lag), "dom_eta_mean_post") > 0.5 for lag in D.LAGS if lag > 2))
    need("07-discussion", "In Study~4 this wait made up more than a third of a record's age at the default delay, and more than half at every longer delay")
    need(sec, f"On \\mesh{{}} the full sweep raises $F_c$ by {mag(con(L('mesh', 100), L('mesh', 0), 'setup_failure_rate'))} and blocking by {mag(con(L('mesh', 100), L('mesh', 0)))}")
    fact("immediate visibility equals zero delay in every world",
         all(same(L(t, lag, k, "no_ledger"), L(t, 0, k)) for t in ["mesh", E] for lag in (2, 25) for k in (S, M, A)))
    need(sec, f"lowers age-aware blocking from {P(D.pct(L(E, 25)))} to {P(D.pct(L(E, 25, A, 'no_ledger')))} and $F_c$ from {P(D.pct(L(E, 25), 'setup_failure_rate'))} to {P(D.pct(L(E, 25, A, 'no_ledger'), 'setup_failure_rate'))}")


def front():
    w, q, e, m = (D.s2rows(t) for t in ["mesh_widest", "pathlet3", "mesh_eligible", "mesh"])
    share = f"${100 * kibm(w) / kibm(q):.1f}\\%$"
    tight = con(D.s5rows("tight_delay", "mesh_widest"), D.s5rows("tight_delay", "pathlet3"))
    need("07-discussion",f"In the original 20 worlds it used {share}")
    fact("one wide entry is about an eighth of PTH3 bytes", 0.11 <= kibm(w) / kibm(q) <= 0.14)
    need("07-discussion",f"reduced blocking by ${f2(tight['est'])}$~pp")
    need("01-introduction", f"12 domains and ${n_(1600)}$ scored requests")
    p2, fw = D.s2rows("pathlet2"), D.s2rows("fastwide")
    one, third = con(m, w)["est"], con(p2, q)["est"]
    more = f"for ${100 * (kibm(q) / kibm(p2) - 1):.1f}\\%$ more bytes"
    need("01-introduction", f"the widest crossing blocked ${one:.2f}$ percentage points (pp) fewer offers than the fastest one")
    need("01-introduction", f"reduced blocking by ${third:.2f}$~pp {more}")
    need("01-introduction", f"the widest crossing alone blocked {P(D.pct(w))} of the offers, against {P(D.pct(q))} for up to three pathlets. It used {share} of their bytes")
    need("01-introduction", f"it blocked ${con(fw, q)['est']:.2f}$~pp more offers than up to three pathlets, with ${100 * (1 - kibm(fw) / kibm(q)):.1f}\\%$ fewer bytes")
    need("06-results", f"the widest crossing blocks ${one:.2f}$~pp fewer offers than the fastest one")
    need("06-results", f"about as many offers as up to three pathlets, with {share} of the bytes. A third pathlet saves ${third:.2f}$~pp {more}")
    need("08-conclusion", f"the widest crossing blocked ${one:.2f}$~pp fewer offers than the fastest one")
    fact("a cap of five changes blocking by less than 0.05 pp", abs(con(q, D.s2rows("pathlet5"))["est"]) < 0.05)
    fact("the two aggregates publish fewer bytes than the widest entry",
         all(kibm(D.s2rows(t)) < kibm(w) for t in ("node", "star")))

    te, tq = D.s5rows("tight_delay", "mesh_eligible"), D.s5rows("tight_delay", "pathlet3")
    need("07-discussion", f"\\elig{{}} came within ${f2(con(te, tq)['est'])}$~pp of \\pathlet{{3}} at ${100 * kibm(te) / kibm(tq):.0f}\\%$ of its bytes")
    n48 = lambda t: D.cell("c6topo", f"c6|net48|{t}|{S}")
    fact("48 domains: FW within the PTH3 interval and cheaper",
         con(n48("fastwide"), n48("pathlet3"))["lo"] < 0 < con(n48("fastwide"), n48("pathlet3"))["hi"]
         and kibm(n48("fastwide")) < kibm(n48("pathlet3")))

    need("06-results",f"recovers ${D.recovery_ratio(m,e,q)['est']:.1f}\\%$")
    big = con(n48("mesh_widest"), n48("pathlet3"))
    need("06-results", f"With 48 domains and the same bound, up to three pathlets blocked ${f2(big['est'])}$~pp fewer offers than the widest crossing")
    need("07-discussion", f"With 48 domains and the same bound of 300\\,ms, a fast and a wide pathlet blocked ${f2(con(n48('mesh_widest'), n48('fastwide'))['est'])}$~pp fewer offers than the widest one alone")
    need("07-discussion",f"led \\wide{{}} by ${f2(big['est'])}$~pp")
    base = [con(D.s5rows(r, "mesh_widest", search="baseline"), D.s5rows(r, "pathlet3", search="baseline")) for r in D.STRESS]
    prim = con(D.s2rows("mesh_widest", search="baseline"), D.s2rows("pathlet3", search="baseline"))
    fact("baseline: WIDE ahead in the primary setting", prim["hi"] < 0)
    need("06-results", "Five of eight marginal stress intervals also favor \\wide{}")
    fact("count of baseline settings with marginal intervals below zero", sum(c["hi"] < 0 for c in base) == 5)
    probs=D.holm({k:v['p'] for k,v in zip(D.STRESS,base)})
    fact("2D: four negative adjusted comparisons",sum(c['est']<0 and probs[k]<.05 for k,c in zip(D.STRESS,base))==4)
    need("06-results",f"All of them except heavy load (adjusted $p={probs['heavy_load']:.3f}$) remain significant after Holm adjustment")


def retry_results():
    import check_paperb_rq3 as replay
    x, table = replay.calculate()
    fact("RQ3 JSON and world file agree with raw records",
         x == replay.read(replay.BASE / 'replay_summary.json')
         and table == (replay.BASE / 'replay_worlds.csv').read_text())
    sec = '06-results'
    a, b = x['P3_3D_R3'], x['P3_2D_R3']
    w, u, v = x['WIDE_3D_R1'], x['P3_3D_R1'], x['P3_2D_R1']
    def gap(key, sign=1):
        g = x[key]
        lo, hi = sorted(sign * h for h in g['BCa95'])
        return mag({'est':sign*g['mean_pp'], 'lo':lo, 'hi':hi})
    wide='WIDE_3D_minus_P3_3D'
    search='P3_3D_minus_P3_2D'
    need('05-evaluation-setup',f"we ran {len(x['full_runner_matches_10_fields'])} additional trajectories")
    need(sec,f"blocks ${n_(b['blocked'])}$ with 2D and ${n_(a['blocked'])}$ with 3D")
    need(sec,f"without a candidate fall from ${n_(b['no_candidate'])}$ to ${n_(a['no_candidate'])}$")
    need(sec,f"First attempts fail on ${n_(b['setup_failures'])}$ and ${n_(a['setup_failures'])}$ offers")
    need(sec,f"successful retries rise from ${n_(b['crankback_installs'])}$ to ${n_(a['crankback_installs'])}$")
    need(sec,f"exhausted setups fall from ${n_(b['setup_exhausted'])}$ to {a['setup_exhausted']}, accounting for {b['setup_exhausted']-a['setup_exhausted']} of the {b['blocked']-a['blocked']} fewer blocked offers")
    ranges=[-f for f in x['P3_3D_minus_2D_R3_by_ranker_pp'].values()]
    need(sec,f"with 3D ranges from ${min(ranges):.2f}$ to ${max(ranges):.2f}$~pp across the six rankers")
    q=x['one_entry']
    need(sec,f"blocked counts differ in {q['stress_differences']['blocked']} of the {q['stress_cells']} paired summary--setting--world comparisons and total attempts differ in {q['stress_differences']['attempts_total']}")
    need(sec,f"\\wide{{}} blocks {P(w['block_pct'])} of offers and \\pathlet{{3}} blocks {P(u['block_pct'])}")
    need(sec,f"advantage of \\wide{{}} averages {gap(wide+'_R1',-1)} and holds in all {x[wide+'_R1']['below_zero']} worlds")
    need(sec,f"advantage falls to {gap(wide+'_R3',-1)}")
    need(sec,f"The paired reduction is {gap(wide+'_R3_minus_R1')}")
    need(sec,f"Allowing retries reduces blocking by ${-x['P3_3D_R3_minus_R1']['mean_pp']:.2f}$~pp for \\pathlet{{3}} and ${-x['WIDE_3D_R3_minus_R1']['mean_pp']:.2f}$~pp for \\wide{{}}")
    need(sec,f"\\pathlet{{3}} blocks {P(v['block_pct'])} under 2D and {P(u['block_pct'])} under 3D")
    need(sec,f"from {gap(search+'_R1',-1)} at $R=1$ to ${-x[search+'_R3']['mean_pp']:.2f}$~pp at $R=3$")
    need(sec,f"The paired increase is {gap(search+'_R3_minus_R1',-1)}")
    z = x['shadow']
    fact("same view, all offers agree on nonemptiness and first-attempt outcome",
         z['empty_diff']==z['r1_2Donly']==z['r1_3Donly']==0 and z['first_diff']==2)
    need(sec,f"first three positions on ${n_(z['top3_diff'])}$ offers")
    win, loss = z['r3_3Donly'], z['r3_2Donly']
    same = z['3Donly_same_border_sequence_as_own_first']
    ratio,lo,hi=x['3D_same_border_sequence_fraction_percent']
    need(sec,f"3D admits {win} offers that 2D misses")
    fact("nine admissions unique to 2D",loss==9)
    need(sec,f"In all {win+loss} cases the losing search first fails")
    need(sec,f"In {same} of the {win} admissions unique to 3D (${ratio:.1f}\\%$, $[{lo:.1f}\\%, {hi:.1f}\\%]$)")
    need(sec,f"The net gain of {win-loss} admissions")
    nd = x['NODE_R3']
    need(sec,f"on these ${n_(nd['over8'])}$ states")
    fact("NODE: five top-three changes across four worlds and no first-choice change",
         (nd['diff3'],nd['worlds_changed'],nd['diff1'])==(5,4,0))
    need('07-discussion',f"made ${n_(x['WIDE_3D_R3']['attempts_total'])}$ reservation attempts against ${n_(a['attempts_total'])}$")
    need('07-discussion',f"Blocking was {P(w['block_pct'])} vs.\\ {P(u['block_pct'])}")
    need('07-discussion',f"Blocking was {P(x['WIDE_3D_R3']['block_pct'])} vs.\\ {P(a['block_pct'])}")
    need('08-conclusion',f"{same} of {win} successes unique to bandwidth-aware search")
    need('letter',f"Of {win} requests admitted only by bandwidth-aware search, {same} succeeded")
    fact("more than nine in ten gains of the bandwidth-aware search came from a retry", same / win > 0.9)
    need('highlights', "Bandwidth-aware search also helps mainly there")
    need('01-introduction',f"the two searches admitted the same offers on the first attempt. Of the {win} offers that only the bandwidth-aware search admitted, {same} succeeded on a retry through the same border routers")
    need(sec,f"Of the {win} admissions unique to the bandwidth-aware search, {same} came from a retry through the same border routers")
    need('07-discussion', f"the {same} successful same-border retries in Section")
    need('07-discussion', f"by ${D.pct(D.s5rows('tight_delay','mesh_widest'))-D.pct(D.s5rows('tight_delay','pathlet3')):.2f}$~pp vs.\\ \\wide{{}} and ${D.pct(D.s5rows('tight_delay','mesh_eligible'))-D.pct(D.s5rows('tight_delay','pathlet3')):.2f}$~pp vs.\\ \\elig{{}}")
    big = lambda tag: D.cell('c6topo',f'c6|net48|{tag}|{S}')
    need('07-discussion', f"by ${D.pct(big('mesh_widest'))-D.pct(big('pathlet3')):.2f}$~pp. \\fastwide{{}} used ${100*kibm(big('fastwide'))/kibm(big('pathlet3')):.1f}\\%$")
    age = lambda lag: D.cell('s4',f's4|ledger|mesh_eligible|Lc{lag}|{A}')
    need('07-discussion',f"First-attempt failure rose from {P(D.pct(age(0),'setup_failure_rate'))} to {P(D.pct(age(2),'setup_failure_rate'))} and blocking from {P(D.pct(age(0)))} to {P(D.pct(age(2)))}")


def main() -> int:
    if not __debug__:
        raise SystemExit("Enable Python assertions for the replay checks.")
    cal = setup()
    triggers()
    holm = summaries()
    budgets()
    robust(cal)
    search()
    controls()
    fastwide(holm)
    ledger()
    front()
    retry_results()
    for where, s in BAD:
        print(f"MISSING [{where}] {s}")
    print(f"{len(OK)} claims verified, {len(BAD)} failed.")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
