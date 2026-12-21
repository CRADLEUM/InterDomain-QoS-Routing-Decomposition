import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import paperb_rev4_data as D
from check_rev5_installers import f2, reject, rng, same

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/paperb_rev5/rankers/single_attempt.json"
ONE = ROOT / "runs/paperb_rev4/rq3_replay/one"
PAPER = ROOT.parent / "Elsevier-CompElecEng"
RANKERS = (D.SHORT, D.MARGIN)
W, P = "mesh_widest", "pathlet3"


def load():
    res = json.loads(DATA.read_text(), parse_constant=reject)["results"]
    assert set(res) == {f"{D.MARGIN}|Lc2.0|R{r}|{t}" for r in (1, 3) for t in (W, P)}
    cells = {}
    for r in (1, 3):
        for t in (W, P):
            rows = res[f"{D.MARGIN}|Lc2.0|R{r}|{t}"]
            assert list(rows) == [str(s) for s in D.WORLDS]
            rows = [rows[str(s)] for s in D.WORLDS]
            for s, x in zip(D.WORLDS, rows):
                assert x["seed"] == s and x["offered"] == 1600 and D.validate(x)
                assert x["method"] == D.MARGIN and x["mean_attempts"] <= r
                assert (r == 3 or x["crankback_installs"] == 0)
            cells[D.MARGIN, r, t] = rows
    matched = 0
    for t in (W, P):
        for new, old in zip(cells[D.MARGIN, 3, t], D.s2rows(t, rank=D.MARGIN)):
            assert same(new, old), (t, new["seed"])
            matched += 1
    assert matched == 40
    for t in (W, P):
        cells[D.SHORT, 3, t] = D.s2rows(t)
        rows = [json.loads((ONE / f"{t}_3D_{s}.json").read_text()) for s in D.WORLDS]
        assert all(x["seed"] == s and x["offered"] == 1600 and x["crankback_installs"] == 0
                   and x["method"] == D.SHORT for s, x in zip(D.WORLDS, rows))
        cells[D.SHORT, 1, t] = rows
    return cells


def analyse(cells):
    out, b = {}, {}
    for k in RANKERS:
        b[k] = {(r, t): D.vec(cells[k, r, t]) for r in (1, 3) for t in (W, P)}
        g1, g3 = b[k][1, P] - b[k][1, W], b[k][3, P] - b[k][3, W]
        out[k] = dict(
            pct={c: 100 * float(v.mean()) for c, v in b[k].items()},
            g1=D.contrast(b[k][1, P], b[k][1, W]), g3=D.contrast(b[k][3, P], b[k][3, W]),
            I=D.contrast(g1, g3), effect=g1 - g3,
            retry={t: D.contrast(b[k][1, t], b[k][3, t]) for t in (W, P)},
            fc={(r, t): 100 * float(np.mean([x["setup_failures"] / x["attempted"] for x in cells[k, r, t]]))
                for r in (1, 3) for t in (W, P)})
    s, m = out[D.SHORT], out[D.MARGIN]
    out["cross"] = dict(
        effect=D.contrast(s["effect"], m["effect"]),
        wide=D.contrast(b[D.SHORT][3, W], b[D.MARGIN][1, W]),
        p3=D.contrast(b[D.MARGIN][1, P], b[D.SHORT][3, P]))
    return out


def report(res):
    def show(c):
        return f"{c['est']:+.2f} [{c['lo']:+.2f},{c['hi']:+.2f}]"
    print("ranker                 R1 WIDE  R1 P3  R3 WIDE  R3 P3   g1 [95% BCa]            g3                      g1-g3                 +/0/-")
    for k in RANKERS:
        r, c = res[k], res[k]["I"]
        print(f"{k:22s} {r['pct'][1,W]:6.2f} {r['pct'][1,P]:6.2f} {r['pct'][3,W]:7.2f} {r['pct'][3,P]:6.2f}   "
              f"{show(r['g1']):22s}  {show(r['g3']):22s}  {show(c):22s}  {c['pos']}/{c['n']-c['pos']-c['neg']}/{c['neg']}")
        print(f"{'':22s} retry reduction WIDE {show(r['retry'][W])} P3 {show(r['retry'][P])};"
              f" Fc R1 {r['fc'][1,W]:.2f}/{r['fc'][1,P]:.2f}  R3 {r['fc'][3,W]:.2f}/{r['fc'][3,P]:.2f}")
    x = res["cross"]
    print(f"retry effect, advertised-shortest minus max-margin: {show(x['effect'])}  {x['effect']['pos']} of {x['effect']['n']} worlds positive")
    print(f"WIDE, shortest with three attempts minus max-margin with one: {show(x['wide'])}")
    print(f"P3, max-margin with one attempt minus shortest with three: {show(x['p3'])}")


def claims(res):
    files = {"s": "sections/05-evaluation-setup.tex", "r": "sections/06-results.tex",
             "d": "sections/07-discussion.tex", "c": "sections/08-conclusion.tex",
             "i": "sections/01-introduction.tex",
             "abstract": "Elsevier-CompElecEng_InterDomain-QoS-Routing-Decomposition.tex",
             "letter": "cover_letter_Computers_Electrical_Engineering.tex"}
    text = {k: " ".join((PAPER / v).read_text().split()) for k, v in files.items()}
    done = []

    def need(k, token):
        if token not in text[k]:
            raise ValueError(f"missing in {files[k]}: {token}")
        done.append(token)

    def pct(x):
        return f"${f2(x)}\\%$"

    def pp(c):
        return f"${f2(c['est'])}$~pp"

    s, m, x = res[D.SHORT], res[D.MARGIN], res["cross"]
    need("s", "We added 40 further trajectories with $R=1$ and max-margin ranking")
    need("r", f"\\pathlet{{3}} blocked {pct(m['pct'][1, P])} of offers against {pct(m['pct'][1, W])} for \\wide{{}}, "
              f"so $g_1$ was {rng(m['g1'])}, against {pp(s['g1'])} with advertised-shortest ranking")
    need("r", f"The retry effect was {rng(m['I'])}, against {pp(s['I'])}")
    need("r", f"The paired difference between the two rankers was {rng(x['effect'])}")
    need("r", f"\\wide{{}} blocked {rng(x['wide'])} fewer offers than with three attempts and advertised-shortest ranking")
    need("r", f"For \\pathlet{{3}} the order was reversed, by {rng(x['p3'])}")
    need("r", "reproduced all 40 Study~2 records")
    assert m["g1"]["lo"] > 0 and m["I"]["lo"] > 0 and x["effect"]["lo"] > 0
    assert x["wide"]["lo"] > 0 and x["p3"]["lo"] > 0
    both = f"{pp(m['I'])} against {pp(s['I'])}"
    need("d", f"the one-attempt penalty on the original worlds was {pp(m['g1'])} against {pp(s['g1'])}, "
              f"and the retry effect was {both}")
    need("d", f"the retry effect was {pp(m['I'])} under max-margin ranking against {pp(s['I'])}")
    need("i", f"It was also smaller under max-margin ranking ({both} on the original worlds)")
    need("c", f"It was also smaller under max-margin ranking, {pp(m['I'])} against {pp(s['I'])}")
    need("abstract", "end-to-end delay check and smaller under max-margin ranking")
    need("letter", "It was also smaller under max-margin ranking")
    return len(done)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", action="store_true")
    args = ap.parse_args()
    res = analyse(load())
    report(res)
    n = claims(res) if args.paper else 0
    print(f"Verified 80 ranking trajectories, 40 reproduced Study 2 records and {n} statements.")


if __name__ == "__main__":
    main()
