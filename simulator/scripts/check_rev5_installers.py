import argparse
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import paperb_rev4_data as D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/paperb_rev5/installers/single_attempt.json"
ONE = ROOT / "runs/paperb_rev4/rq3_replay/one"
PAPER = ROOT.parent / "Elsevier-CompElecEng" / "sections"
INSTALLERS = ("per_domain_promise", "advertised_path", "end_to_end")
W, P = "mesh_widest", "pathlet3"


def reject(token):
    raise ValueError(token)


def same(new, old):
    if isinstance(old, float) and not math.isfinite(old):
        old = None
    if isinstance(new, dict):
        return all(same(v, old[k]) for k, v in new.items())
    if isinstance(new, list):
        return len(new) == len(old) and all(same(a, b) for a, b in zip(new, old))
    if isinstance(new, float) or isinstance(old, float):
        return new is not None and old is not None and math.isclose(new, old, rel_tol=1e-9, abs_tol=1e-12)
    return new == old


def load():
    res = json.loads(DATA.read_text(), parse_constant=reject)["results"]
    want = {f"{i}|Lc2.0|R{r}|{t}" for i in INSTALLERS[1:] for r in (1, 3) for t in (W, P)}
    assert set(res) == want
    cells = {}
    for i in INSTALLERS[1:]:
        for r in (1, 3):
            for t in (W, P):
                rows = res[f"{i}|Lc2.0|R{r}|{t}"]
                assert list(rows) == [str(s) for s in D.WORLDS]
                rows = [rows[str(s)] for s in D.WORLDS]
                for s, x in zip(D.WORLDS, rows):
                    assert x["seed"] == s and x["offered"] == 1600 and D.validate(x)
                    assert x["method"] == D.SHORT and x["mean_attempts"] <= r
                    assert (r == 3 or x["crankback_installs"] == 0)
                cells[i, r, t] = rows
    matched = 0
    for i in INSTALLERS[1:]:
        for t in (W, P):
            for new, old in zip(cells[i, 3, t], D.cell("c2", f"c2|{t}|{i}|{D.SHORT}")):
                assert same(new, old), (i, t, new["seed"])
                matched += 1
    assert matched == 80
    for t in (W, P):
        cells[INSTALLERS[0], 3, t] = D.s2rows(t)
        rows = [json.loads((ONE / f"{t}_3D_{s}.json").read_text()) for s in D.WORLDS]
        assert all(x["seed"] == s and x["offered"] == 1600 and x["crankback_installs"] == 0
                   for s, x in zip(D.WORLDS, rows))
        cells[INSTALLERS[0], 1, t] = rows
    return cells


def analyse(cells):
    out = {}
    for i in INSTALLERS:
        b = {(r, t): D.vec(cells[i, r, t]) for r in (1, 3) for t in (W, P)}
        g1, g3 = b[1, P] - b[1, W], b[3, P] - b[3, W]
        zero = np.zeros(len(g1))
        out[i] = dict(
            pct={k: 100 * float(v.mean()) for k, v in b.items()},
            g1=D.contrast(b[1, P], b[1, W]), g3=D.contrast(b[3, P], b[3, W]),
            I=D.contrast(g1, g3),
            retry={t: D.contrast(b[1, t], b[3, t]) for t in (W, P)},
            fc={(r, t): 100 * float(np.mean([x["setup_failures"] / x["attempted"] for x in cells[i, r, t]]))
                for r in (1, 3) for t in (W, P)},
            promise={(r, t): sum(x["first_fail_delay_promise"] for x in cells[i, r, t])
                     for r in (1, 3) for t in (W, P)},
            late={t: sum(x["crankback_installs"] for x in cells[i, 3, t]) for t in (W, P)})
    return out


def f2(x):
    return f"{x:.2f}"


def rng(c, signed=False):
    sign = "+" if signed and c["est"] >= 0 else ""
    return f"${sign}{f2(c['est'])}$~pp $[{f2(c['lo'])}, {f2(c['hi'])}]$"


def report(res):
    print("installer            R1 WIDE  R1 P3  R3 WIDE  R3 P3   g1 [95% BCa]            g3                      g1-g3                 +/0/-")
    for i, r in res.items():
        def show(c):
            return f"{c['est']:+.2f} [{c['lo']:+.2f},{c['hi']:+.2f}]"
        c = r["I"]
        print(f"{i:20s} {r['pct'][1,W]:6.2f} {r['pct'][1,P]:6.2f} {r['pct'][3,W]:7.2f} {r['pct'][3,P]:6.2f}   "
              f"{show(r['g1']):22s}  {show(r['g3']):22s}  {show(c):22s}  {c['pos']}/{c['n']-c['pos']-c['neg']}/{c['neg']}")
    for i, r in res.items():
        print(f"{i:20s} retry reduction WIDE {r['retry'][W]['est']:.2f} P3 {r['retry'][P]['est']:.2f} pp;"
              f" Fc R1 {r['fc'][1,W]:.2f}/{r['fc'][1,P]:.2f}  R3 {r['fc'][3,W]:.2f}/{r['fc'][3,P]:.2f};"
              f" first failures on a delay promise R1 {r['promise'][1,W]}/{r['promise'][1,P]};"
              f" admitted after a retry {r['late'][W]}/{r['late'][P]}")


def claims(res):
    base = PAPER.parent
    files = {"r": "sections/06-results.tex", "d": "sections/07-discussion.tex",
             "c": "sections/08-conclusion.tex", "i": "sections/01-introduction.tex",
             "abstract": "Elsevier-CompElecEng_InterDomain-QoS-Routing-Decomposition.tex",
             "letter": "cover_letter_Computers_Electrical_Engineering.tex"}
    text = {k: " ".join((base / v).read_text().split()) for k, v in files.items()}
    done = []

    def need(k, token):
        if token not in text[k]:
            raise ValueError(f"missing in {files[k]}: {token}")
        done.append(token)

    def pct(x):
        return f"${f2(x)}\\%$"

    def pp(c):
        return f"${f2(c['est'])}$~pp"

    dflt, pin, e2e = (res[i] for i in INSTALLERS)
    need("r", f"\\pathlet{{3}} blocked {pct(pin['pct'][1, P])} of offers against {pct(pin['pct'][1, W])} for \\wide{{}} "
              f"with the publisher-pinned path, and {pct(e2e['pct'][1, P])} against {pct(e2e['pct'][1, W])} end to end")
    need("r", f"was {rng(pin['I'])} with the publisher-pinned path, close to the {pp(dflt['I'])} of the default installer")
    need("r", f"Under the end-to-end check it was {rng(e2e['I'])}, and $g_1$ was {rng(e2e['g1'])}")
    need("r", f"reduced blocking by {pp(e2e['retry'][P])} for \\pathlet{{3}} and {pp(e2e['retry'][W])} for \\wide{{}}")
    need("r", "reproduced all 80 Study~7 records")
    need("d", f"the retry effect was {rng(e2e['I'])}, against {pp(pin['I'])} with the publisher-pinned path and "
              f"{pp(dflt['I'])} under the per-domain promise")
    for i in (dflt, pin):
        assert i["g1"]["lo"] > 0
    assert e2e["g1"]["hi"] < 0 and e2e["I"]["est"] < 0
    assert e2e["I"]["lo"] < 0 < e2e["I"]["hi"]
    need("c", f"the retry effect was {pp(e2e['I'])} in exploratory runs, with an interval that includes zero")
    need("i", "In exploratory runs under an end-to-end delay check, it was absent")
    need("abstract", "An end-to-end delay check removed this effect")
    need("letter", f"end-to-end delay check it was ${f2(e2e['I']['est'])}$ points")
    return len(done)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", action="store_true")
    args = ap.parse_args()
    res = analyse(load())
    report(res)
    n = 0
    if args.paper:
        n = claims(res)
    print(f"Verified 160 installer trajectories, 80 reproduced Study 7 records and {n} statements.")


if __name__ == "__main__":
    main()
