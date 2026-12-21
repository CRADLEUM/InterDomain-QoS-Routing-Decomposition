import argparse
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import paperb_rev4_data as D

M, E, W, P2, P, P5, F = ("mesh", "mesh_eligible", "mesh_widest",
                         "pathlet2", "pathlet3", "pathlet5", "fastwide")


def cell(tag, reg="primary"):
    if reg == "primary":
        return D.s2rows(tag)
    if reg == "timer":
        return D.s2rows(tag, trig="timer_only")
    if reg == "net48":
        return D.cell("c6topo", f"c6|net48|{tag}|{D.SHORT}")
    return D.s5rows(reg, tag)


def series(tag, reg="primary", field="blocking"):
    return D.vec(cell(tag, reg), field)


def kib(tag, reg="primary"):
    return D.kib(cell(tag, reg))


def block(left, right, reg="primary"):
    return D.contrast(series(left, reg), series(right, reg))


def diff(left, right):
    return D.contrast(left, right, scale=1.0)


def f3(c):
    return tuple(c[k] for k in ("est", "lo", "hi"))


def fmt(values, digs=2):
    return tuple(f"{v:.{digs}f}" for v in values)


def ratio(a, b):
    def stat(x, y, axis=-1):
        return x.sum(axis=axis) / y.sum(axis=axis)
    with np.errstate(divide="raise", invalid="raise"):
        return (stat(a, b), *D.bca(a, b, statistic=stat))


def check(paper):
    count = 0

    def verify(label, actual, expected, snippet=None):
        nonlocal count
        if actual != expected:
            raise ValueError(f"{label}: expected {expected}, found {actual}")
        if paper is not None and snippet is not None and snippet not in paper:
            raise ValueError(f"{label}: missing in Results: {snippet}")
        count += 1

    def pp(label, c, expected, signed=False):
        m, l, h = fmt(f3(c))
        sign = "+" if signed and c["est"] >= 0 else ""
        verify(label, (m,l,h), expected, f"$" + sign + f"{m}$~pp $[{l}, {h}]$")

    tests = {
        "H1": block(P, M), "H2": block(E, M),
        "H3": block(F, P), "H4": block(F, W), "H5": diff(kib(F), kib(P)),
        "H6": block(F, P, "mixed_discrete"),
        "H7": block(F, P, "mixed_continuous"),
    }
    hp = D.holm({key: row["p"] for key, row in tests.items()})
    expected = {
        "H1": ("-10.62", "-14.15", "-7.69", "1.3e-05"),
        "H2": ("-8.99", "-11.77", "-6.68", "1.3e-05"),
        "H3": ("0.44", "0.21", "0.68", "0.0097"),
        "H4": ("0.46", "-0.15", "0.94", "0.24"),
        "H5": ("-1019.05", "-1115.56", "-921.82", "1.3e-05"),
        "H6": ("-0.14", "-0.50", "0.23", "0.49"),
        "H7": ("-0.65", "-1.29", "-0.15", "0.12"),
    }
    print("Test   signed estimate    BCa low     BCa high    sign-flip p     Holm p")
    for key, c in tests.items():
        print(f"{key} {c['est']:17.6f} {c['lo']:12.6f} {c['hi']:12.6f} "
              f"{c['p']:14.8f} {hp[key]:12.8f}")
        verify(key, (*fmt(f3(c)), f"{hp[key]:.2g}"), expected[key], key)
    verify("H5 KiB saving", fmt(-np.array(f3(tests['H5']))[[0,2,1]]),
           ("1019.05", "921.82", "1115.56"),
           r"$1{,}019.05$~KiB $[921.82, 1{,}115.56]$ per world (H5, $p_{\mathrm{Holm}}=1.3\times10^{-5}$)")

    gap = block(W,P)
    verify("nominal p", f"{gap['p']:.3f}", "0.958", "nominal $p=0.958$")
    d = (series(W, field="blocked") - series(P, field="blocked")) / 16
    print("World, WIDE-1 minus PATHLET(3) blocking in pp")
    for seed, delta in zip(D.WORLDS,d):
        print(f"{seed}, {delta:+.4f}")
    verify("world counts", (gap["neg"],gap["pos"],int(sum(abs(d)>1))), (14,6,9),
           "in 14 worlds and more in six. Nine absolute differences exceed 1~pp.")
    loo = (d.sum()-d)/(len(d)-1)
    verify("leave one out", fmt((loo.min(),loo.max())), ("-0.18","0.07"),
           "from $-0.18$ to $+0.07$~pp")
    verify("one-entry choice", fmt([block(E,W)["est"], block(M,W)["est"]]),
           ("1.65","10.64"), r"$1.65$~pp relative to \elig{} and $10.64$~pp relative to \mesh{}")
    verify("WIDE-1 blocked", int(series(W,field="blocked").sum()), 5034, r"\wide{} blocks $5{,}034$ offers")
    for reg, target, snippet in [
        ("primary",(281,-287,-6), "$281$ more offers lack a candidate but $287$ fewer exhaust setup"),
        ("tight_delay",(3180,-172,3008), "$3{,}180$ more offers without a candidate and exhausts setup on $172$ fewer. The $3{,}008$ additional blocks")]:
        delta = tuple(int((series(W,reg,k)-series(P,reg,k)).sum())
                      for k in ("no_candidate","setup_exhausted","blocked"))
        verify(reg+" stages",delta,target,snippet)

    pp("P2 - P3",block(P2,P),("0.71","0.36","1.15"))
    pp("P3 - P5",block(P,P5),("0.01","-0.11","0.15"))
    for a,b,want in [(P2,P,"37.4"),(P,P5,"18.1")]:
        verify(b+" byte increase", f"{100*(kib(b).sum()/kib(a).sum()-1):.1f}",
               want, "$"+want+r"\%$ more")
    entries = [series(t,field="pub_entries").sum() /
               (12 * series(t,field="pub_updates").sum()) for t in (P2,P,P5)]
    verify("entries per pair",fmt(entries),("1.71","2.15","2.42"),"$1.71$, $2.15$ and $2.42$")
    pp("FASTWIDE - P2",block(F,P2),("-0.27","-0.67","0.09"))
    verify("FASTWIDE vs P2 KiB",fmt(f3(diff(kib(P2),kib(F))),1),
           ("208.9","171.2","248.5"),"$208.9$~KiB $[171.2, 248.5]$")
    pubs = series(W,"timer","pub_updates")
    verify("timer matched in every world",all(np.array_equal(pubs,series(t,"timer","pub_updates"))
           for t in (M,E,F,P2,P,P5)),True,"mean $491.45$")
    verify("timer counts", (pubs.mean(),pubs.min(),pubs.max()),(491.45,448,535),
           "range $448$--$535$")
    timer = (series(W,"timer","blocked")-series(P,"timer","blocked"))/16
    pp("drift minus timer gap",diff(d,timer),("1.46","0.72","2.23"))
    pp("mixed discrete gap",block(W,P,"mixed_discrete"),("0.04","-0.40","0.58"),True)
    pp("ELIG-1 - P3 at 100 ms",block(E,P,"tight_delay"),("0.71","0.47","1.01"))
    pp("WIDE-1 - FASTWIDE at 48 domains",block(W,F,"net48"),("2.78","2.13","3.55"))
    stress_p = D.holm({reg:D.sign_flip_p(series(W,reg)-series(P,reg)) for reg in D.STRESS})
    verify("stress adjusted p", fmt([stress_p["mixed_continuous"],stress_p["usnet_interior"]],3),
           ("0.188","0.166"), "adjusted $p=0.188$ and $0.166$")
    verify("stress family", sorted(k for k,p in stress_p.items() if p<0.05),
           ["ba_interior","tight_delay"])
    for reg,tag,n,want in [
        ("tight_delay",E,2781,("3.87","3.35","4.45")),
        ("tight_delay",P,3008,("12.99","11.31","14.66")),
        ("net48",F,890,("69.08","54.05","89.98")),
        ("net48",P,822,("116.01","87.36","154.81")),
    ]:
        more = series(tag,reg,"admitted")-series(W,reg,"admitted")
        verify(reg+" offers "+tag,int(more.sum()),n,"$"+f"{n:,}".replace(",","{,}")+"$")
        cost = ratio(kib(tag,reg)-kib(W,reg),more)
        m,l,h = fmt(cost)
        verify(reg+" KiB per extra admission "+tag,(m,l,h),want,f"$" + m + f"$~KiB $[{l}, {h}]$")
    print(f"Verified {count} original-world checks on RQ1 and RQ2 "
          f"({'with manuscript' if paper is not None else 'logs only'}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper",action="store_true",help="also check paired manuscript prose")
    args = parser.parse_args()
    paper = None
    if args.paper:
        sec = D.ROOT.parent/"Elsevier-CompElecEng"/"sections"/"06-results.tex"
        paper = " ".join(sec.read_text(encoding="utf-8").split()).split(r"\subsection{RQ3")[0]
    check(paper)
