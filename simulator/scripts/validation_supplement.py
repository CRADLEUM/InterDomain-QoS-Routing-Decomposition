import argparse
import csv
import itertools
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "runs" / "paperb_rev5" / "analysis"
TARGET = BASE / "validation_supplement.tex"
NAMES = {"wide": "WIDE-1", "elig": "ELIG-1", "p2": "P2", "fastwide": "FASTWIDE", "p3": "P3"}
CONFIGS = list(itertools.product(("uniform", "mixed"), ("600", "1800"), ("100", "150", "200", "300")))
CLASSES = ("10", "20", "40")


def read(name, keys, expected):
    with (BASE / (name + ".csv")).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(result) or set(result) != set(expected):
        raise ValueError(f"Unexpected condition keys or row count in {name}")
    return result


def load():
    a = read("A_cells", ["M", "search", "R", "summary"],
             itertools.product(("8", "64"), ("3D", "2D"), ("1", "3"), ("wide", "p3")))
    ca = read("A_contrasts", ["M", "contrast"],
              itertools.product(("8", "64"), ("g1", "g3", "g1-g3", "s1", "s3", "s3-s1")))
    ma = read("A_M64_minus_M8", ["summary", "search", "R"],
              itertools.product(("wide", "p3"), ("3D", "2D"), ("1", "3")))
    dims = ["demand", "budget_kib", "delay"]
    b = read("B_cells", dims + ["summary"], ((*d, t) for d in CONFIGS for t in NAMES))
    cb = read("B_contrasts", dims + ["comparator"], ((*d, t) for d in CONFIGS for t in ("wide", "elig")))
    by = read("B_classes", dims + ["summary", "bw"],
              ((*d, t, k) for d in CONFIGS for t in NAMES
               for k in (CLASSES if d[0] == "mixed" else ("20",))))
    for dic, worlds in ((a, 40), (b, 20), (by, 20)):
        for key, r in dic.items():
            if (int(r["worlds"]) != worlds or
                    (dic is not by and int(r["offered"]) != 1600 * worlds) or
                    int(r["blocked"]) != int(r["no_candidate"]) + int(r["setup_exhausted"]) or
                    int(r["offered"]) != int(r["blocked"]) + int(r["admitted"]) or
                    not math.isclose(float(r["blocking_pct"]), float(r["no_candidate_pct"]) +
                                     float(r["exhausted_pct"]), abs_tol=1e-10)):
                raise ValueError(f"Inconsistent outcomes in {key}")
    for key, r in b.items():
        classes = CLASSES if key[0] == "mixed" else ("20",)
        if float(r["mean_KiB"]) > int(key[1]):
            raise ValueError(f"Publication budget exceeded for {key}")
        for k in ("offered", "admitted", "blocked", "no_candidate", "setup_exhausted",
                  "attempts_total", "requested_bt", "denied_bt"):
            if not math.isclose(sum(float(by[(*key, bw)][k]) for bw in classes), float(r[k]),
                                rel_tol=1e-10):
                raise ValueError(f"Class totals disagree in {key} for {k}")
    adj = 0.0
    for i, (key, r) in enumerate(sorted(cb.items(), key=lambda z: float(z[1]["p"]))):
        diff = float(b[key]["blocking_pct"]) - float(b[(*key[:3], "p3")]["blocking_pct"])
        adj = max(adj, min(1.0, (len(cb) - i) * float(r["p"])))
        if (not math.isclose(diff, float(r["mean_pp"]), abs_tol=1e-10)
                or not math.isclose(adj, float(r["p_holm"]), abs_tol=1e-10)):
            raise ValueError(f"B contrast or Holm correction failed for {key}")
    for dic, n in ((ca, 40), (ma, 40), (cb, 20)):
        for key, r in dic.items():
            if sum(int(r[f]) for f in ("positive", "negative", "zero")) != n:
                raise ValueError(f"Sign count mismatch for {key}")
    return a, ca, ma, b, cb, by


def fmt(x, n=2):
    return f"{float(x):,.{n}f}"


def counts(r):
    return (r["positive"], r["zero"], r["negative"])


def row(*cols):
    return " & ".join(str(x) for x in cols) + r" \\"


def table(align, head, size=9, leading=11.6, tabsep=2.25):
    return (rf"\begingroup\fontsize{{{size}}}{{{leading}}}\selectfont"
            rf"\setlength{{\tabcolsep}}{{{tabsep}pt}}"
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + align +
            r"@{}}\toprule " + head + r"\midrule")


END = r"\bottomrule\end{tabular*}\par\endgroup"
PRE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=17mm,top=20mm,bottom=19mm,headheight=20pt,headsep=17pt,footskip=24pt]{geometry}
\usepackage{newtxtext,newtxmath,booktabs,fancyhdr,xcolor,microtype}
\usepackage[hidelinks,bookmarksnumbered]{hyperref}
\hypersetup{pdftitle={When Do More Pathlets Help? Search, Retries and Stale State in QoS Routing for Multi-Domain SDN},pdfsubject={Supplementary tables for Experiments A, B and C},pdfauthor={}}
\pdfstringdefDisableCommands{\def\enspace{ }}
\definecolor{ink}{HTML}{193B50}
\definecolor{muted}{HTML}{435965}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\setlength{\aboverulesep}{2pt}
\setlength{\belowrulesep}{2pt}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\color{muted}\footnotesize\scshape When Do More Pathlets Help?}
\fancyhead[R]{\color{muted}\footnotesize Numerical supplement}
\fancyfoot[L]{\color{muted}\footnotesize QoS routing for multi-domain SDN}
\fancyfoot[R]{\color{ink}\footnotesize S\thepage}
\renewcommand{\headrulewidth}{0.35pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{ink}\leaders\hrule height\headrulewidth\hfill}}
\newcommand{\heading}[2]{\pdfbookmark[1]{#1. #2}{#1}\par{\color{ink}\fontsize{15}{17}\selectfont\bfseries #1.\enspace #2\par}\vspace{5pt}}
\newcommand{\subhead}[1]{\par\vspace{7pt}{\color{ink}\fontsize{11}{13}\selectfont\bfseries #1\par}\vspace{3pt}}
\newcommand{\note}[1]{\par\vspace{5pt}{\fontsize{9.25}{11.4}\selectfont #1\par}}
\newcommand{\divider}{\specialrule{0.3pt}{2pt}{2pt}}
\newcommand{\tightdivider}{\specialrule{0.25pt}{1.5pt}{1.5pt}}
\newcommand{\topline}[1]{{\color{ink}\bfseries #1}}
\begin{document}
{\fontsize{15}{17}\selectfont\color{ink}\bfseries When Do More Pathlets Help?\\
Search, Retries and Stale State in QoS Routing for Multi-Domain SDN\par}
\vspace{5pt}
\pdfbookmark[1]{S1. Search and reservation attempts}{S1}
\subhead{S1. Experiment A \enspace Search and reservation attempts}
All 16 configurations use the same 40 new worlds, with 400 warm-up and 1,600 scored offers per world.
Each offer requests 20 units with a 300\,ms delay bound. Search compares delay and loss (2D) or also
retains width (3D). $M$ limits the candidate list and $R$ limits attempts. P3 denotes \textsc{pathlet}(3).
\vspace{5pt}\par
"""


def bounds(r):
    if r["constant"] == "True":
        return r"\emph{constant}"
    return f"$[{fmt(r['low'],3)},\\ {fmt(r['high'],3)}]$"


def page_a(a, ca, ma):
    items = [PRE, table("rlrlrrrrrrrr",row("$M$", "Search", "$R$", "Summary", "Block (\\%)",
               "Blocked", "No cand.", "Exhausted", "Attempts", "Per offer", "$F_c$ (\\%)", "KiB"),
               size=8.9, leading=9.9)]
    for i, ((m, j, r, tag), rec) in enumerate(a.items()):
        if i and i % 4 == 0:
            items.append(r"\tightdivider")
        items.append(row(m,j,r,NAMES[tag],fmt(rec["blocking_pct"]),
                         *(fmt(rec[k],0) for k in ("blocked","no_candidate","setup_exhausted","attempts_total")),
                         fmt(rec["attempts_per_offer"],3),fmt(rec["first_fail_pct"]),fmt(rec["mean_KiB"],1)))
    items += [END, r"""\note{Counts cover 64,000 offers per row. Blocking combines offers with no advertised candidate
(No cand.) and offers with all available attempts exhausted. Attempts include retries. $F_c$ is the percentage of
first attempts that fail among offers reaching setup. Rates, attempts per offer and publication KiB are means across worlds.}
\subhead{Paired differences in blocking}
At $R=r$, $g_r$ is P3 minus WIDE-1 blocking with 3D search and $s_r$ is 2D minus 3D blocking with P3.
The contrasts $g_1-g_3$ and $s_3-s_1$ measure the effect of retries on those gaps in percentage points (pp).
\par\vspace{5pt}""",
              table("rlrrrrrrrr",row("$M$","Contrast","Mean","95\\% BCa interval","Min.","Max.",
                     "$+$","$0$","$-$","$p$"),size=9, leading=9.9)]
    labels = {"g1":"g_1", "g3":"g_3", "g1-g3":"g_1-g_3", "s1":"s_1", "s3":"s_3", "s3-s1":"s_3-s_1"}
    for i, ((m, key), r) in enumerate(ca.items()):
        if i == 6:
            items.append(r"\tightdivider")
        value = "$" + fmt(r["mean_pp"],3) + "$"
        items.append(row(m, "$"+labels[key]+"$", value,bounds(r),
                         "$"+fmt(r["min_pp"],3)+"$", "$"+fmt(r["max_pp"],3)+"$",
                         *counts(r), fmt(r["p"],6) if r["p"] else "n/a"))
    items += [END, r"""\note{Signs count worlds. At $M=8$ we tested $g_1-g_3$, then $s_3-s_1$ after the first test passed at 0.05.
Each two-sided sign-flip test uses 199,999 random assignments plus the observed one. For descriptive contrasts we give no
$p$-value (n/a).}
\subhead{Effect of increasing the candidate limit from 8 to 64}
""", table("llrrrrrrrr",row("Summary","Search","$R$","Mean (pp)","95\\% BCa interval",
                  "Min.","Max.","$+$","$0$","$-$"),size=9, leading=9.9)]
    for i, ((t,j,limit),r) in enumerate(ma.items()):
        if i==4:
            items.append(r"\tightdivider")
        items.append(row(NAMES[t],j,limit,"$"+fmt(r["mean_pp"],3)+"$",bounds(r),
                         "$"+fmt(r["min_pp"],3)+"$","$"+fmt(r["max_pp"],3)+"$",*counts(r)))
    items += [END,r"""\note{Positive means indicate more blocking at $M=64$. All marginal 95\% intervals use 200,000 paired world resamples
with bias correction and acceleration (BCa). Constant differences have no bootstrap variation.}"""]
    return "\n".join(items)


def page_b(b, demand):
    key = "S2" if demand == "uniform" else "S3"
    title = "Uniform demand" if demand == "uniform" else "Mixed demand"
    mix = ("Every offer requests 20 bandwidth units." if demand == "uniform" else
           "Offers request 10, 20 or 40 units with probabilities 0.4, 0.4 and 0.2. Expected demand is 20 units.")
    items = [r"\newpage", rf"\heading{{{key}}}{{Experiment B \enspace {title}}}", mix,
             r"""The 20 new worlds each contribute 1,600 scored offers after 400 warm-up arrivals. All policies
use 3D search with $M=8$ and $R=3$. $D$ is the delay bound in milliseconds. The cap limits
publication payload in KiB per world. WIDE-1 reports the widest crossing and ELIG-1 the fastest
one with positive capacity. P2 and P3 advertise up to two and three pathlets. FASTWIDE combines
a fast crossing for 20 units with the widest crossing when distinct.
\par\vspace{8pt}""",
             table("rrlrrrrrrrrr",row("Cap","$D$","Summary","Block","None","Exh.","Denied",
                                       "Tries","$F_c$","KiB","Updates","Deferred"),
                   size=9.15, leading=12.0)]
    i = 0
    for (d, t, h, tag), r in b.items():
        if d != demand:
            continue
        if i and i % 5 == 0:
            items.append(r"\midrule" if i==20 else r"\divider")
        items.append(row(fmt(t,0) if i%20==0 else "", h if i%5==0 else "", NAMES[tag],
                         *(fmt(r[k]) for k in ("blocking_pct", "no_candidate_pct", "exhausted_pct", "denied_pct")),
                         fmt(r["attempts_per_offer"],3), fmt(r["first_fail_pct"]),fmt(r["mean_KiB"],1),
                         fmt(r["mean_updates"],1),
                         fmt(float(r["mean_skipped_timer"])+float(r["mean_skipped_drift"]),1)))
        i += 1
    items += [END,r"""
\subhead{Reading the columns}
\textbf{Block}, \textbf{None} and \textbf{Exh.} are percentages of all offers. Blocking equals the share
with no candidate plus the share exhausting setup, up to rounding. \textbf{Denied} is the percentage of requested
bandwidth-time lost to blocking, weighting each request by its bandwidth times requested duration.
\textbf{Tries} counts reservation attempts per offer. $F_c$ is conditional first-attempt failure in percent.
\note{\textbf{KiB} gives realized publication payload. \textbf{Updates} counts paid publications.
\textbf{Deferred} counts unpaid timer and drift checks, including repeated checks of the same outstanding update.
All entries are world means. A common cap allows different realized payloads.}"""]
    return "\n".join(items)


def page_classes(by):
    totals = [int(by[("mixed","600","100","wide",c)]["offered"]) for c in CLASSES]
    for key,r in by.items():
        if key[0] == "mixed" and int(r["offered"]) != totals[CLASSES.index(key[-1])]:
            raise ValueError(f"Offered class totals differ by policy or setting at {key}")
    items = [r"""\newpage
\heading{S4}{Experiment B \enspace Outcomes by requested bandwidth}
Each row reports three demand classes within the same mixed traffic stream. Across the 20 worlds,
the 10-, 20- and 40-unit classes contain """,
             f"{totals[0]:,}, {totals[1]:,} and {totals[2]:,} offers, respectively.",
             r"""The same class assignments apply at every delay bound and publication cap. Cap is in KiB and $D$ in milliseconds.
Rates are calculated within each world and class before averaging over worlds.
\par\vspace{8pt}""",
             table("rrl"+"r"*15, row("", "", "", *(r"\multicolumn{5}{c}{"+c+" units}" for c in CLASSES))
                   + r"\cmidrule(lr){4-8}\cmidrule(lr){9-13}\cmidrule(lr){14-18}"
                   + row("Cap","$D$","Summary", *(["$B$","$N$","$E$","$L$","$A$"]*3)),
                   size=8.55, leading=12, tabsep=1.4)]
    i=0
    for d, t, h in CONFIGS:
        if d!="mixed":
            continue
        for tag in NAMES:
            if i and i%5==0:
                items.append(r"\midrule" if i==20 else r"\divider")
            cells=[]
            for c in CLASSES:
                r = by[(d,t,h,tag,c)]
                cells.extend(fmt(r[k]) for k in ("blocking_pct","no_candidate_pct","exhausted_pct",
                                                 "denied_pct","attempts_per_offer"))
            items.append(row(fmt(t,0) if i%20==0 else "", h if i%5==0 else "", NAMES[tag], *cells))
            i+=1
    items += [END, r"""
\subhead{Class-specific denominators}
$B$ is the percentage of class offers blocked, $N$ the percentage without a candidate and $E$ the
percentage exhausting setup. Thus $B=N+E$ before rounding. $L$ is the percentage of requested
bandwidth-time denied within the class. Because the requested bandwidth is fixed within a class, $L$
weights requests by holding time. $A$ is the mean number of reservation attempts per offer, including
offers that never reach setup.
\note{Class sizes vary by world. The aggregate results in S3 use each world's actual traffic composition.
Uniform traffic has one class and its full results appear in S2. Publication costs apply to a policy's
entire stream and cannot be attributed to individual classes from these data.}"""]
    return "\n".join(items)


def pvalue(x):
    p=float(x)
    if p < 0.001:
        mantissa, e = f"{p:.2e}".split("e")
        return rf"{mantissa}\times10^{{{int(e)}}}"
    return f"{p:.5f}"


def page_tests(cb):
    items = [r"""\newpage
\heading{S5}{Experiment B \enspace Paired comparisons with P3}
Each row compares the listed one-entry summary with P3 at the same publication ceiling and delay
bound. The mean is comparator blocking minus P3 blocking in percentage points. A positive difference
favors P3. The sign columns count how many of the 20 paired worlds have positive, zero or negative
differences. Cap is in KiB and $D$ in milliseconds.
\par\vspace{9pt}""",
             table("lrrlrrrrrrr",row("Demand","Cap","$D$","Comparator","Mean","95\\% BCa interval",
                        "$+$","$0$","$-$","Raw $p$","Holm $p$"),size=9.2,leading=14)]
    for i, ((d,t,h,tag),r) in enumerate(cb.items()):
        if i and i%2==0:
            items.append(r"\midrule" if i%8==0 else r"\addlinespace[2.5pt]")
        corrected=pvalue(r["p_holm"])
        if float(r["p_holm"]) < .05:
            corrected=r"\boldmath$"+corrected+"$"
        else:
            corrected="$"+corrected+"$"
        items.append(row(d.capitalize() if i%8==0 else "", fmt(t,0) if i%8==0 else "",
                         h if i%2==0 else "", NAMES[tag], "$"+fmt(r["mean_pp"],3)+"$",bounds(r),
                         *counts(r), "$"+pvalue(r["p"])+"$", corrected))
    items += [END, r"""
\subhead{Inference across settings}
The two-sided sign-flip test enumerates all $2^{20}$ sign assignments to paired world differences,
including ties in the tail. It assumes symmetry under the null. Holm adjustment covers all 32 comparisons
as one family. \textbf{Bold} marks adjusted $p<0.05$. The marginal BCa intervals describe individual
comparisons, so an interval excluding zero need not imply significance after adjustment.
\note{A sign change across two tested delay bounds locates a change in the observed ranking.
The four sampled delay bounds do not identify a continuous threshold. P2 and FASTWIDE comparisons
in S2--S4 are descriptive.}
"""]
    return "\n".join(items)


DELAYS = ("0", "0.5", "2", "10")
C_TESTS = ("I(2)-I(0)", "I(0.5)-I(0)", "I(10)-I(2)")


def load_c():
    c = read("C_cells", ["commit_delay", "R", "summary"],
             itertools.product(DELAYS, ("1", "3"), ("wide", "p3")))
    cc = read("C_contrasts", ["contrast", "commit_delay"],
              [(n, d) for d in DELAYS for n in ("g1", "g3", "I")] + [(n, "") for n in C_TESTS])
    for key, r in c.items():
        if (int(r["worlds"]) != 40 or int(r["offered"]) != 64000 or
                int(r["blocked"]) != int(r["no_candidate"]) + int(r["setup_exhausted"]) or
                int(r["offered"]) != int(r["blocked"]) + int(r["admitted"])):
            raise ValueError(f"Inconsistent outcomes in {key}")
    return c, cc


def page_c(c, cc):
    items = [r"""\newpage
\heading{S6}{Experiment C \enspace Commit delay and the retry effect}
All 16 configurations use the same 40 new worlds, disjoint from those of Experiments A and B, with 400
warm-up and 1,600 scored offers per world. Each offer requests 20 units with a 300\,ms delay bound.
Search is 3D with $M=8$. A record submitted at time $s$ is used at arrivals $\tau\ge s+L_c$.
\par\vspace{7pt}""",
             table("rrlrrrrrrrr", row("$L_c$", "$R$", "Summary", "Block (\\%)", "Blocked", "No cand.",
                   "Exhausted", "Attempts", "Per offer", "$F_c$ (\\%)", "KiB"), size=8.9, leading=10.4)]
    for i, ((d, r, tag), rec) in enumerate(c.items()):
        if i and i % 4 == 0:
            items.append(r"\tightdivider")
        items.append(row(d, r, NAMES[tag], fmt(rec["blocking_pct"]),
                         *(fmt(rec[k], 0) for k in ("blocked", "no_candidate", "setup_exhausted", "attempts_total")),
                         fmt(rec["attempts_per_offer"], 3), fmt(rec["first_fail_pct"]), fmt(rec["mean_KiB"], 1)))
    items += [END, r"""\note{Counts cover 64,000 offers per row. Columns are defined as in S1. Rates, attempts per offer
and publication KiB are means across worlds.}
\subhead{Paired differences in blocking}
At commit delay $L_c$ and $R=r$, $g_r$ is P3 minus WIDE-1 blocking and $I=g_1-g_3$, in percentage points (pp).
\par\vspace{5pt}""",
              table("lrrrrrrrrrl", row("Contrast", "$L_c$", "Mean", "95\\% BCa interval", "Min.", "Max.",
                    "$+$", "$0$", "$-$", "$p$", "Role"), size=9, leading=10.4)]
    labels = {"g1": "$g_1$", "g3": "$g_3$", "I": "$I$", "I(2)-I(0)": "$I(2)-I(0)$",
              "I(0.5)-I(0)": "$I(0.5)-I(0)$", "I(10)-I(2)": "$I(10)-I(2)$"}
    for i, ((name, d), r) in enumerate(cc.items()):
        if i and i % 3 == 0:
            items.append(r"\tightdivider")
        items.append(row(labels[name], d if d else "n/a", "$" + fmt(r["mean_pp"], 3) + "$", bounds(r),
                         "$" + fmt(r["min_pp"], 3) + "$", "$" + fmt(r["max_pp"], 3) + "$",
                         *counts(r), fmt(r["p"], 6) if r["p"] else "n/a", r["role"].capitalize()))
    items += [END, r"""\note{Signs count worlds. The protocol tests $I(2)-I(0)$ first and $I(0.5)-I(0)$ only if the first
test passes at 0.05. Each two-sided sign-flip test uses 199,999 random assignments plus the observed one.
All other rows are descriptive and have no $p$-value (n/a). Intervals are marginal, with 200,000 paired world resamples. The four sampled
commit delays do not identify a continuous or monotone response.}
\end{document}
"""]
    return "\n".join(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check existing TeX without modifying it.")
    args = parser.parse_args()
    a, ca, ma, b, cb, by = load()
    c, cc = load_c()
    output = "\n".join((page_a(a,ca,ma),page_b(b,"uniform"),page_b(b,"mixed"),
                        page_classes(by),page_tests(cb),page_c(c,cc)))
    if not args.check:
        TARGET.write_text(output, encoding="utf-8")
    if TARGET.read_text(encoding="utf-8") != output:
        raise SystemExit("Supplement differs from the eight analysis CSV files.")
    print("Verified the validation supplement against eight CSVs: 16 A cells, 20 A contrasts, "
          "80 B cells, 120 mixed-class rows, 32 B contrasts, 16 C cells and 15 C contrasts.")


if __name__ == "__main__":
    main()
