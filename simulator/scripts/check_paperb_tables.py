from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import paperb_rev4_data as D

PAPER = D.ROOT.parent / "Elsevier-CompElecEng" / "sections"
EXPORT = D.REV4 / "tables"
S, M = D.SHORT, D.MARGIN
NA = "n/a"


def num(v: float, digits: int = 2) -> str:
    s = f"{v:,.{digits}f}"
    return s.replace(",", "{,}")


def signed(v: float, digits: int = 2) -> str:
    s = num(abs(v), digits)
    return f"$+{s}$" if v >= 0 else f"$-{s}$"


def ci(c: dict) -> str:
    return f"{signed(c['est'])} $[{num(c['lo'])}, {num(c['hi'])}]$"


def bold_min(values: list, cells: list[str]) -> list[str]:
    shown = [None if v is None else round(v, 2) for v in values]
    low = min(v for v in shown if v is not None)
    return [c if v is None or v != low else rf"\textbf{{{c}}}" for v, c in zip(shown, cells)]


def pct_cells(rows_list, field="blocking", bold=True):
    vals = [None if r is None else D.pct(r, field) for r in rows_list]
    cells = [NA if v is None else num(v) for v in vals]
    return bold_min(vals, cells) if bold else cells


def t_summaries():
    tags = D.SUMMARIES
    rows = lambda rk=S, trig="drift_symmetric": [D.s2rows(t, rk, trig) for t in tags]
    base = rows()
    yield "Blocking (\\%)", pct_cells(base)
    yield "No candidate", pct_cells(base, "no_candidate_share", bold=False)
    yield "Setup exhausted", pct_cells(base, "setup_exhausted_share", bold=False)
    yield "$F_c$", pct_cells(base, "setup_failure_rate", bold=False)
    yield "Attempts per offer", [num(D.mean(r, "attempts_per_offer"), 3) for r in base]
    yield "Adjacent / other", [
        f"{num(100 * sum(x['adjacent_blocked'] for x in r) / sum(x['adjacent_offered'] for x in r), 1)}/"
        f"{num(100 * sum(x['nonadjacent_blocked'] for x in r) / sum(x['nonadjacent_offered'] for x in r), 1)}"
        for r in base]
    yield "Publications", [num(D.mean(r, "pub_updates"), 0) for r in base]
    yield "Entries", [num(D.mean(r, "pub_entries"), 0) for r in base]
    yield "KiB", [num(D.mean(r, "pub_bytes"), 1) for r in base]
    for rk, label in [(S, "Advertised-shortest"), (M, "Max-margin"), (D.AGE, "Age-aware"),
                      ("age_discounted_widest", "Age-discounted widest"),
                      ("fewest_domains", "Fewest domains"), ("random_candidate", "Random")]:
        yield label, pct_cells(rows(rk))
    timer = [None if t in ("node", "star") else D.s2rows(t, S, "timer_only") for t in tags]
    yield "Timer-only blocking", pct_cells(timer)
    yield "Timer-only KiB", [NA if r is None else num(D.mean(r, "pub_bytes"), 1) for r in timer]


def t_budgets():
    for t in ["node", "star", "mesh", "mesh_eligible"]:
        for rk in [S, M]:
            yield f"{t} {rk}", [
                f"{num(D.pct(D.cell('s3', f's3|{t}|M{m}|R{r}|{rk}')))} "
                f"({num(D.mean(D.cell('s3', f's3|{t}|M{m}|R{r}|{rk}'), 'attempts_per_offer'))})"
                for m, r in [(8, 1), (8, 3), (64, 1), (64, 3), (64, 64)]]


def t_ledger():
    for lag in D.LAGS:
        r = {rk: D.cell("s4", f"s4|ledger|mesh_eligible|Lc{lag}|{rk}") for rk in [S, M, D.AGE]}
        a = r[D.AGE]
        yield str(lag), [num(lag / D.MEAN_HOLDING, 3), num(D.mean(a, "dom_commit_age_post")),
                         num(D.mean(a, "dom_source_age_post")),
                         num(100 * D.mean(a, "dom_eta_mean_post"), 1)] + [
            num(D.pct(r[rk], fld)) for rk in [S, M, D.AGE] for fld in ["blocking", "setup_failure_rate"]]


REGIMES = {"mixed_discrete": "Mixed discrete", "mixed_continuous": "Mixed continuous",
           "light_load": "Light load", "heavy_load": "Heavy load",
           "tight_delay": "Tight delay", "ba_interior": "BA interiors",
           "usnet_interior": "USNET interiors", "horizon2x": "Doubled horizon"}


def t_robust():
    for reg in D.STRESS:
        rows = [D.s5rows(reg, t) for t in D.CORE]
        blk = pct_cells(rows)
        yield REGIMES[reg], [f"{b} ({num(D.mean(r, 'pub_bytes'), 0)})" for b, r in zip(blk, rows)]


def t_search():
    def pair(search, reg=None):
        if reg is None:
            w, p = D.s2rows("mesh_widest", search=search), D.s2rows("pathlet3", search=search)
        else:
            w, p = D.s5rows(reg, "mesh_widest", search=search), D.s5rows(reg, "pathlet3", search=search)
        return w, p

    for reg in [None, *D.STRESS]:
        out = []
        for search in ["baseline", "aware"]:
            w, p = pair(search, reg)
            out += [num(D.pct(p)), ci(D.contrast(D.vec(w), D.vec(p)))]
        yield "Primary" if reg is None else REGIMES[reg], out


C1_MODES = [("timer_only", "Timer only"), ("drift_symmetric", "Symmetric drift"),
            ("band", "Utilisation band"), ("drift_drop_only", "No zero recovery")]


def t_triggers_mixed():
    for mode, label in C1_MODES:
        for p in [10, 40, 320]:
            out = []
            for t in ["mesh_eligible", "pathlet3"]:
                r = D.cell("c1", f"c1|{t}|{mode}|p{p}|t0.25|{S}")
                out += [num(D.pct(r)), num(D.pct(r, "setup_failure_rate")), num(D.mean(r, "pub_bytes"), 0)]
            yield f"{label} {p}", out


CHECK_TAGS = ["node", "star", "mesh", "mesh_eligible", "mesh_widest", "pathlet3", "fastwide"]


def t_checks():
    def row(getter):
        rows = []
        for t in CHECK_TAGS:
            try:
                rows.append(getter(t))
            except KeyError:
                rows.append(None)
        return pct_cells(rows)

    for inst in ["per_domain_promise", "advertised_path", "end_to_end"]:
        yield inst, row(lambda t: D.s2rows(t) if (inst == "per_domain_promise" and t == "mesh_eligible")
                        else D.cell("c2", f"c2|{t}|{inst}|{S}"))
    yield "fresh view", row(lambda t: D.cell("c5", f"c5|fresh_view|{t}|{S}"))
    yield "provisioned", row(lambda t: D.cell("c6load", f"c6|provisioned|{t}|{S}"))
    for topo in ["net24", "usnet24", "net48"]:
        yield topo, row(lambda t: D.cell("c6topo", f"c6|{topo}|{t}|{S}"))


def t_retry_replay():
    records = [json.loads((D.REV4 / 'rq3_replay' / 'shadow' / f'{seed}.json').read_text()) for seed in D.WORLDS]
    assert [r['seed'] for r in records] == D.WORLDS
    for cap in (1, 2, 3):
        data = np.array([[r['counts'][f'r{cap}_{key}'] for key in ('both','3Donly','2Donly','neither')] for r in records])
        assert np.all(data.sum(axis=1) == 1600)
        diff = (data[:,1] - data[:,2]) / 16.
        gain = f"${diff.mean():.2f}$"
        if np.any(diff):
            lo, hi = D.bca(diff, statistic=np.mean)
            gain += f" $[{lo:.2f}, {hi:.2f}]$"
        yield f'limit {cap}', [str(cap), *(num(v, 0) for v in data.sum(axis=0)), gain]


TABLES = {
    "summaries": ("06-results", 1, t_summaries),
    "budgets": ("06-results", 2, t_budgets),
    "retry-replay": ("06-results", 0, t_retry_replay),
    "ledger": ("06b-ledger", 1, t_ledger),
    "robust": ("06-results", 1, t_robust),
    "search": ("06-results", 1, t_search),
    "triggers-mixed": ("06-results", 2, t_triggers_mixed),
    "checks": ("06-results", 1, t_checks),
}


def tabular(name: str, sections: Path) -> str:
    text = (sections / (TABLES[name][0] + ".tex")).read_text()
    if text.count(r"\label{tab:" + name + "}") != 1:
        raise SystemExit(f"tab:{name} must appear exactly once in {TABLES[name][0]}.tex")
    part = text.split(r"\label{tab:" + name + "}", 1)[1]
    return part[part.index(r"\begin{tabular}"):part.index(r"\end{tabular}") + len(r"\end{tabular}")]


def data_rows(body: str) -> list[list[str]]:
    after = body.split(r"\midrule", 1)[1]
    rows = []
    for chunk in after.split(r"\\"):
        chunk = re.sub(r"\\(mid|bottom)rule|\\cmidrule\{[^}]*\}(\([^)]*\))?|\\end\{tabular\}", "", chunk)
        if "&" not in chunk or r"\multicolumn" in chunk:
            continue
        rows.append([c.strip() for c in chunk.split("&")])
    return rows


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def check(name: str, sections: Path | None) -> int:
    _, offset, builder = TABLES[name]
    printed = data_rows(tabular(name, sections) if sections is not None else (EXPORT / f"{name}.tex").read_text())
    expected = list(builder())
    if len(printed) != len(expected):
        raise SystemExit(f"{name}: {len(printed)} printed rows, {len(expected)} expected")
    n = 0
    for i, (got, (label, cells)) in enumerate(zip(printed, expected), 1):
        got = got[offset:]
        if len(got) != len(cells):
            raise SystemExit(f"{name} row {i} ({label}): {len(got)} cells, expected {len(cells)}")
        for j, (g, e) in enumerate(zip(got, cells), 1):
            if squash(g) != squash(e):
                raise SystemExit(f"{name} row {i} ({label}) cell {j}: printed {g!r}, computed {e!r}")
            n += len(re.findall(r"\d+(?:\.\d+)?", e.replace("{,}", "")))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", type=Path, default=PAPER)
    ap.add_argument("--stored", action="store_true", help="compare against archived table sources without a manuscript")
    ap.add_argument("--emit", choices=list(TABLES))
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    if a.stored and a.export:
        ap.error("--stored and --export cannot be combined")
    if a.emit:
        for label, cells in TABLES[a.emit][2]():
            print(f"{label} & " + " & ".join(cells) + r" \\")
        return
    total = 0
    for name in TABLES:
        n = check(name, None if a.stored else a.sections)
        print(f"{name}: {n} numbers verified")
        total += n
        if a.export:
            EXPORT.mkdir(parents=True, exist_ok=True)
            (EXPORT / f"{name}.tex").write_text(tabular(name, a.sections) + "\n")
    print(f"Verified {total} table numbers against runs/paperb_rev4.")


if __name__ == "__main__":
    main()
