from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import paperb_rev4_data as D

FIG_SRC = D.REV4 / "analysis" / "figs"
PAPER_FIGS = D.ROOT.parent / "Elsevier-CompElecEng" / "figures"
S, M = D.SHORT, D.MARGIN

PREAMBLE = r"""\documentclass[border=4pt]{standalone}
\pdftrailerid{}\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
"""
END = r"""\end{groupplot}
\end{tikzpicture}
\end{document}
"""
STYLE = r"""  grid=major, grid style={dashed, gray!30},
  tick label style={font=\footnotesize},
  label style={font=\small},
  title style={font=\small\bfseries},
  legend style={font=\scriptsize, fill=white, fill opacity=0.92, draw=gray!50, text opacity=1},
"""
ERR = r"error bars/.cd, y dir=both, y explicit, error bar style={solid}"


def mean_bca(x: np.ndarray) -> tuple[float, float, float]:
    lo, hi = D.bca(x, statistic=lambda v, axis=-1: np.mean(v, axis=axis))
    return float(x.mean()), lo, hi


def ci_point(x, m, lo, hi) -> str:
    if not lo - 1e-9 <= m <= hi + 1e-9:
        raise ValueError("interval excludes the plotted mean")
    return f"({x},{m:.4f}) += (0,{max(hi - m, 0):.4f}) -= (0,{max(m - lo, 0):.4f})"


def join(points) -> str:
    return "\n    ".join(points)


C1_STYLE = {
    "timer_only": ("Timer only", "blue!75!black", "square*"),
    "drift_symmetric": ("Symmetric drift", "teal!75!black", "*"),
    "band": ("Utilization band", "violet!80!black", "diamond*"),
    "drift_drop_only": ("No zero recovery", "red!75!black", "triangle*"),
}


def fig_triggers() -> str:
    def fc_points(mode):
        pts = []
        for p in D.PERIODS:
            x = 100 * D.vec(D.cell("s1", f"s1|{mode}|p{p}|r3|{S}"), "setup_failure_rate")
            pts.append(ci_point(p, *mean_bca(x)))
        return join(pts)

    def frontier(mode, tag="mesh_eligible"):
        per = []
        for p in D.PERIODS:
            r = D.cell("c1", f"c1|{tag}|{mode}|p{p}|t0.25|{S}")
            per.append(f"({D.mean(r, 'pub_bytes'):.1f},{D.pct(r):.3f})")
        thr = []
        if mode in ("drift_symmetric", "drift_drop_only"):
            for t in ["0.10", "0.50", "0.75"]:
                r = D.cell("c1", f"c1|{tag}|{mode}|p320|t{t}|{S}")
                thr.append(f"({D.mean(r, 'pub_bytes'):.1f},{D.pct(r):.3f})")
        return join(per), join(thr)

    body = PREAMBLE + r"""\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.0cm},
  width=7.9cm, height=5.9cm,
""" + STYLE + "]\n"
    body += r"""\nextgroupplot[
  title={(a) \textsc{mesh}, uniform demand},
  xlabel={Refresh period $T_{\mathrm{adv}}$ (log scale)},
  ylabel={Conditional first-attempt failure $F_c$ (\%)},
  xmode=log, log ticks with fixed point, xtick={10,20,40,80,160,320},
  ymin=0, ymax=35, ytick={0,10,20,30}, legend pos=north west,
]
"""
    for mode in ["timer_only", "drift_symmetric", "drift_drop_only"]:
        label, color, mark = C1_STYLE[mode]
        body += (f"\\addplot+[color={color}, mark={mark}, mark options={{solid,fill={color}}}, thick, {ERR}] "
                 f"coordinates {{\n    {fc_points(mode)}\n}};\n\\addlegendentry{{{label}}}\n")
    body += r"""
\nextgroupplot[
  title={(b) \textsc{elig-1}, mixed demand},
  xlabel={Publication volume (KiB per 1{,}600 offers, log scale)},
  ylabel={Blocking (\%)},
  xmode=log, log ticks with fixed point, xtick={30,100,300,1000},
  ymin=20.5, ymax=26.5, legend pos=south west,
]
"""
    open_mark = {"*": "o", "triangle*": "triangle", "square*": "square", "diamond*": "diamond"}
    for mode in ["timer_only", "drift_symmetric", "band", "drift_drop_only"]:
        label, color, mark = C1_STYLE[mode]
        per, thr = frontier(mode)
        body += (f"\\addplot+[color={color}, mark={mark}, mark options={{solid,fill={color}}}, thick] "
                 f"coordinates {{\n    {per}\n}};\n\\addlegendentry{{{label}}}\n")
        if thr:
            om = open_mark[mark]
            body += (f"\\addplot+[only marks, color={color}, mark={om}, mark options={{solid,fill=white}}, "
                     f"thick, mark size=2.4pt, forget plot] coordinates {{\n    {thr}\n}};\n")
    for mode in C1_STYLE:
        payloads = [D.mean(D.cell("c1", f"c1|mesh_eligible|{mode}|p{p}|t0.25|{S}"),
                           "pub_bytes") for p in D.PERIODS]
        if not all(x > y for x, y in zip(payloads, payloads[1:])):
            raise ValueError("Refresh-period arrow no longer points along every curve")
    body += r"""\draw[->,semithick,black!80] (rel axis cs:0.78,0.92)
  node[right,fill=white,font=\scriptsize] {$T=10$}
  -- (rel axis cs:0.55,0.92) node[left,fill=white,font=\scriptsize] {$T=320$};
"""
    for t_lbl, pos in [("0.75", "above, yshift=2pt"), ("0.50", "below, yshift=-2pt")]:
        r = D.cell("c1", f"c1|mesh_eligible|drift_symmetric|p320|t{t_lbl}|{S}")
        body += (f"\\node[{pos}, font=\\scriptsize, text=teal!65!black] at "
                 f"(axis cs:{D.mean(r, 'pub_bytes'):.1f},{D.pct(r):.3f}) {{$\\theta={t_lbl}$}};\n")
    body += END
    return body


FIG2_TAGS = ["node", "star", "mesh_eligible", "mesh_widest", "pathlet2", "pathlet3", "pathlet5", "fastwide"]
FIG2_LABELS = [r"\textsc{node}", r"\textsc{star}", r"\textsc{elig-1}", r"\textsc{wide-1}",
               r"\textsc{p}(2)", r"\textsc{p}(3)", r"\textsc{p}(5)", r"\textsc{fastwide}"]


def fig_summaries() -> str:
    def diff_points(rank, offset):
        mesh = D.vec(D.s2rows("mesh", rank))
        pts = []
        for i, t in enumerate(FIG2_TAGS):
            d = 100 * (D.vec(D.s2rows(t, rank)) - mesh)
            pts.append(ci_point(f"{i + offset:.2f}", *mean_bca(d)))
        return join(pts)

    def scatter(trig):
        tags = ["mesh", "mesh_eligible", "mesh_widest", "pathlet2", "pathlet3", "pathlet5", "fastwide"]
        return join(f"({D.mean(D.s2rows(t, S, trig), 'pub_bytes'):.1f},{D.pct(D.s2rows(t, S, trig)):.3f})"
                    for t in tags)

    labels = {"mesh": r"\textsc{mesh}", "mesh_eligible": r"\textsc{elig-1}", "mesh_widest": r"\textsc{wide-1}",
              "pathlet2": r"\textsc{p}(2)", "pathlet3": r"\textsc{p}(3)", "pathlet5": r"\textsc{p}(5)",
              "fastwide": r"\textsc{fw}"}
    anchor = {"mesh": "left", "mesh_eligible": "above", "mesh_widest": "below", "pathlet2": "above",
              "pathlet3": "below", "pathlet5": "right", "fastwide": "left"}
    notes = "\n".join(
        f"\\node[{anchor[t]}, font=\\scriptsize, text=teal!65!black] at "
        f"(axis cs:{D.mean(D.s2rows(t), 'pub_bytes'):.1f},{D.pct(D.s2rows(t)):.3f}) {{{labels[t]}}};"
        for t in labels)
    t_notes = "\n".join(
        f"\\node[{pos}, font=\\scriptsize, text=blue!70!black] at "
        f"(axis cs:{D.mean(D.s2rows(t, S, 'timer_only'), 'pub_bytes'):.1f},{D.pct(D.s2rows(t, S, 'timer_only')):.3f}) {{{labels[t]}}};"
        for t, pos in [
            ("mesh", "left, xshift=-2pt"),
            ("mesh_eligible", "left, xshift=-2pt"),
            ("mesh_widest", "left, xshift=-2pt"),
            ("pathlet2", "above, yshift=1pt"),
            ("fastwide", "left, xshift=-2pt"),
            ("pathlet3", "above right, xshift=-3pt"),
            ("pathlet5", "right, xshift=2pt"),
        ])

    body = PREAMBLE + r"""\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.2cm},
  width=7.9cm, height=5.9cm,
""" + STYLE + "]\n"
    body += r"""\nextgroupplot[
  title={(a) Blocking change relative to \textsc{mesh}},
  ylabel={Paired difference (percentage points)},
  xtick={0,1,2,3,4,5,6,7},
  xticklabels={""" + ",".join(FIG2_LABELS) + r"""},
  x tick label style={rotate=30, anchor=east, font=\scriptsize},
  xmin=-0.6, xmax=7.6, ymin=-16, ymax=24, legend pos=north east,
  extra y ticks={0}, extra y tick labels={}, extra y tick style={grid style={solid, black!60}},
]
"""
    body += (f"\\addplot+[only marks, color=blue!75!black, mark=square*, {ERR}] coordinates {{\n    "
             f"{diff_points(S, -0.15)}\n}};\n\\addlegendentry{{Advertised-shortest}}\n")
    body += (f"\\addplot+[only marks, color=orange!80!black, mark=triangle*, mark options={{solid,fill=orange!80!black}}, {ERR}] coordinates {{\n    "
             f"{diff_points(M, 0.15)}\n}};\n\\addlegendentry{{Max-margin}}\n")
    body += r"""
\nextgroupplot[
  title={(b) Publication cost (advertised-shortest)},
  xlabel={Publication volume (KiB per 1{,}600 offers, log scale)},
  ylabel={Blocking (\%)},
  xmode=log, log ticks with fixed point, xtick={100,300,1000,3000},
  xmin=85, xmax=6000, ymin=13, ymax=30,
  legend style={at={(0.98,0.68)}, anchor=north east},
]
"""
    body += (f"\\addplot+[only marks, color=teal!75!black, mark=*, mark options={{solid,fill=teal!75!black}}, mark size=2.1pt] "
             f"coordinates {{\n    {scatter('drift_symmetric')}\n}};\n\\addlegendentry{{Symmetric drift}}\n")
    body += (f"\\addplot+[only marks, color=blue!75!black, mark=square, thick, mark size=1.8pt] "
             f"coordinates {{\n    {scatter('timer_only')}\n}};\n\\addlegendentry{{Timer only}}\n")
    body += notes + "\n" + t_notes + "\n" + END
    return body


def fig_ledger() -> str:
    def pts(rank, field, scale):
        out = []
        for lag in D.LAGS:
            x = scale * D.vec(D.cell("s4", f"s4|ledger|mesh_eligible|Lc{lag}|{rank}"), field)
            out.append(ci_point(1 + lag, *mean_bca(x)))
        return join(out)

    axis = r"""  xlabel={Commit delay $L_c$ (log scale of $1+L_c$)},
  xmode=log, xtick={1,3,6,11,26,51,101}, xticklabels={0,2,5,10,25,50,100},
  xmin=0.8, xmax=130,
"""
    body = PREAMBLE + r"""\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.7cm},
  width=6.0cm, height=5.6cm,
""" + STYLE + "]\n"
    body += r"\nextgroupplot[" + "\n  title={(a) Advertisement age},\n" + axis + \
        "  ylabel={Mean age (time units)},\n  ymin=0, ymax=120, legend pos=north west,\n]\n"
    body += (f"\\addplot+[color=blue!75!black, mark=square*, thick, {ERR}] coordinates {{\n    "
             f"{pts(D.AGE, 'dom_commit_age_post', 1.0)}\n}};\n\\addlegendentry{{Since commit}}\n")
    body += (f"\\addplot+[color=red!75!black, mark=*, mark options={{solid,fill=red!75!black}}, thick, {ERR}] coordinates {{\n    "
             f"{pts(D.AGE, 'dom_source_age_post', 1.0)}\n}};\n\\addlegendentry{{Since measurement}}\n")
    body += r"\nextgroupplot[" + "\n  title={(b) Share of age before commit},\n" + axis + \
        "  ylabel={Dissemination share (\\%)},\n  ymin=0, ymax=100,\n]\n"
    body += (f"\\addplot+[color=teal!75!black, mark=triangle*, mark options={{solid,fill=teal!75!black}}, thick, {ERR}] coordinates {{\n    "
             f"{pts(D.AGE, 'dom_eta_mean_post', 100.0)}\n}};\n")
    body += r"\nextgroupplot[" + "\n  title={(c) First-attempt failure},\n" + axis + \
        "  ylabel={$F_c$ (\\%)},\n  ymin=0, ymax=26,\n" + \
        "  legend style={at={(0.98,0.03)}, anchor=south east, row sep=-1pt, inner sep=2pt},\n]\n"
    for rank, label, color, mark, shift in [(S, "Shortest", "blue!75!black", "square*", "-2.4pt"),
                                            (M, "Max-margin", "orange!80!black", "triangle*", "0pt"),
                                            (D.AGE, "Age-aware", "teal!75!black", "*", "2.4pt")]:
        body += (f"\\addplot+[xshift={shift}, color={color}, mark={mark}, mark options={{solid,fill={color}}}, thick, {ERR}] coordinates {{\n    "
                 f"{pts(rank, 'setup_failure_rate', 100.0)}\n}};\n\\addlegendentry{{{label}}}\n")
    body += END
    return body


def fig_architecture() -> str:
    return r"""\documentclass[border=4pt]{standalone}
\pdftrailerid{}\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc}
\begin{document}
\begin{tikzpicture}[
  font=\footnotesize,
  node distance=14mm and 7mm,
  box/.style={draw=blue!65!black, rounded corners=2.5pt, fill=blue!5, align=center,
              minimum height=15mm, inner sep=3.5pt, text width=26mm},
  ctrl/.style={draw=teal!70!black, rounded corners=2.5pt, fill=teal!6, align=center,
               minimum height=15mm, inner sep=3.5pt, text width=26mm},
  probe/.style={draw=orange!75!black, dashed, rounded corners=2.5pt, fill=orange!7,
                align=center, minimum height=10mm, inner sep=4pt, text width=58mm},
  rq/.style={font=\scriptsize\bfseries, text=blue!70!black, fill=white, inner sep=1.5pt},
  rqc/.style={font=\scriptsize\bfseries, text=teal!70!black, fill=white, inner sep=1.5pt},
  arr/.style={-{Stealth[length=2.2mm]}, thick, draw=black!75},
  darr/.style={-{Stealth[length=2mm]}, thick, dashed, draw=orange!75!black},
]
\node[box] (dom) {\textbf{Domain Interiors}\\Private residual\\links ($D_0,\dots,D_{m-1}$)};
\node[box, right=of dom] (sum) {\textbf{Summary Design}\\9 rules for\\advertising\\crossings};
\node[box, right=of sum] (trig) {\textbf{Update Trigger}\\Timer, drift,\\utilization band};
\node[box, right=of trig] (led) {\textbf{Shared Ledger}\\Commit delay $L_c$\\($c_i = s_i + L_c$)};

\node[ctrl, below=of dom] (inst) {\textbf{Installer}\\3 contracts, cap $R$\\rollback on refusal};
\node[ctrl, below=of sum] (rank) {\textbf{Ranker}\\6 fixed rules\\(margin, age, etc.)};
\node[ctrl, below=of trig] (search) {\textbf{Route Search}\\2D vs.\ 3D $(D,\Phi,B)$\\dominance, cap $M$};
\node[ctrl, below=of led] (view) {\textbf{Border View}\\Transit summaries,\\current endpoints\\and peer links};

\node[probe, below=10mm of $(rank.south)!0.5!(search.south)$] (probe)
  {\textbf{Offline Full-Graph Probe}\\Read-only, outside the controller\\
   Tests physical feasibility before setup};

\draw[arr] (dom) -- (sum);
\draw[arr] (sum) -- (trig);
\draw[arr] (trig) -- (led);
\draw[arr] (led.south) -- node[right, font=\scriptsize] {at $\tau \ge c_i$} (view.north);
\draw[arr] (view) -- (search);
\draw[arr] (search) -- (rank);
\draw[arr] (rank) -- (inst);
\draw[arr] (inst.north) -- node[right, font=\scriptsize, align=left] {reserve /\\expire} (dom.south);

\draw[darr] (dom.west) -- ++(-5mm,0) |- node[pos=0.75, below, font=\scriptsize, text=orange!75!black] {pre-decision true state} (probe.west);
\draw[darr] (inst.south) |- node[pos=0.75, above, font=\scriptsize, text=orange!75!black] {outcome audit} ([yshift=2mm]probe.west);

\node[rq, above=1.5mm of sum] {RQ1, RQ2};
\node[rq, above=1.5mm of trig] {RQ4};
\node[rq, above=1.5mm of led] {RQ5};
\node[rqc, below=1.5mm of search] {RQ3 (dominance, $M$)};
\node[rqc, below=1.5mm of inst.south east, anchor=north west, xshift=-9mm] {RQ3 ($R$) + Controls};

\begin{scope}[on background layer]
  \node[draw=blue!25, fill=blue!2, rounded corners=3pt, fit=(dom)(sum)(trig)(led),
        inner sep=5.5pt, label={[font=\scriptsize\bfseries, text=blue!60!black, anchor=west, fill=white, inner sep=1.5pt, xshift=2mm]north west:Dissemination Plane}] {};
  \node[draw=teal!30, fill=teal!2, rounded corners=3pt, fit=(inst)(rank)(search)(view),
        inner sep=5.5pt, label={[font=\scriptsize\bfseries, text=teal!70!black, anchor=center, fill=white]north:Routing \& Reservation Plane}] {};
\end{scope}
\end{tikzpicture}
\end{document}
"""


FIGURES = {
    "fig_architecture.tex": ("fig_architecture.pdf", fig_architecture),
    "fig_triggers.tex": ("fig_e5_staleness.pdf", fig_triggers),
    "fig_summaries.tex": ("fig_agg_and_ablate.pdf", fig_summaries),
    "fig_ledger.tex": ("fig_ledger_latency.pdf", fig_ledger),
}


def compile_pdf(src: Path, out_pdf: Path) -> None:
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1797724800", "FORCE_SOURCE_DATE": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory", tmp, src.name]
        res = subprocess.run(cmd, cwd=src.parent, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-3000:])
            raise RuntimeError(f"pdflatex failed on {src.name}")
        out_pdf.write_bytes((Path(tmp) / src.with_suffix(".pdf").name).read_bytes())
    print(f"compiled {out_pdf}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="save sources and compile into the paper")
    a = ap.parse_args()
    FIG_SRC.mkdir(parents=True, exist_ok=True)
    for name, (pdf, builder) in FIGURES.items():
        tex = builder()
        if a.write:
            (FIG_SRC / name).write_text(tex)
            compile_pdf(FIG_SRC / name, PAPER_FIGS / pdf)
        else:
            print(f"{name}: {len(tex)} characters (use --write to save and compile)")


if __name__ == "__main__":
    main()
