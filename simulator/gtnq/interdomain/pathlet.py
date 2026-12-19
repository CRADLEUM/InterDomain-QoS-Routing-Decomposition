from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import oracle as oracle_mod
from ..graph import A_BW_FREE, A_DELAY, A_LOSS

AGGREGATION_LEVELS = ("node", "star", "mesh", "pathlet")


_NO_BOUND = float("inf")


_WIDER_EPS_REL = 1e-6
_WIDER_EPS_ABS = 1e-6


def _strictly_wider_than(bw: float) -> float:

    return bw * (1.0 + _WIDER_EPS_REL) + _WIDER_EPS_ABS


@dataclass(frozen=True)
class Pathlet:


    domain: int
    u: int
    v: int
    delay_ms: float
    bandwidth: float
    loss: float
    seq: int
    level: str = "mesh"
    variant: int = 0

    @property
    def loss_cost(self) -> float:

        return -math.log(max(1e-12, 1.0 - min(self.loss, 1.0 - 1e-12)))


@dataclass
class Advertisement:


    domain: int
    seq: int
    level: str
    pathlets: list[Pathlet]
    exact: dict[tuple[int, int], tuple[float, float, float]] = field(default_factory=dict)
    distortion: dict[str, float] = field(default_factory=dict)

    def for_pair(self, u: int, v: int) -> list[Pathlet]:

        if self.level in ("mesh", "pathlet"):
            return [p for p in self.pathlets if p.u == u and p.v == v]
        if self.level == "node":
            p = self.pathlets[0] if self.pathlets else None
            return [Pathlet(self.domain, u, v, p.delay_ms, p.bandwidth, p.loss,
                            p.seq, "node")] if p else []
        if self.level == "star":
            half_u = next((p for p in self.pathlets if p.u == u), None)
            half_v = next((p for p in self.pathlets if p.u == v), None)
            if half_u is None or half_v is None:
                return []
            return [Pathlet(self.domain, u, v,
                            half_u.delay_ms + half_v.delay_ms,
                            min(half_u.bandwidth, half_v.bandwidth),
                            1.0 - (1.0 - half_u.loss) * (1.0 - half_v.loss),
                            min(half_u.seq, half_v.seq), "star")]
        raise ValueError(f"unknown aggregation level {self.level!r}")


def _measure_pair(graph, adj, u: int, v: int) -> tuple[float, float, float] | None:

    res = oracle_mod.solve(adj, u, v, _NO_BOUND, 0.0, 1.0 - 1e-12)
    if not res.feasible or res.path is None or len(res.path) < 2:
        return None
    rows = graph.rows_for_path(res.path)
    delay = float(graph.edge_attr[rows, A_DELAY].sum())
    bw = float(graph.edge_attr[rows, A_BW_FREE].min())
    keep = 1.0
    for r in rows:
        keep *= (1.0 - float(graph.edge_attr[r, A_LOSS]))
    return delay, bw, 1.0 - keep


def _median_triple(triples) -> tuple[float, float, float]:

    arr = np.asarray(triples, dtype=np.float64)
    return (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])),
            float(np.median(arr[:, 2])))


def advertise(domain, seq: int, level: str | None = None,
              q: int = 3) -> Advertisement:

    level = (level or domain.aggregation).lower()
    if level not in AGGREGATION_LEVELS:
        raise ValueError(f"unknown aggregation level {level!r}; "
                         f"expected one of {AGGREGATION_LEVELS}")

    graph = domain.graph
    adj = graph.adjacency(residual=True)
    exact: dict[tuple[int, int], tuple[float, float, float]] = {}
    for u, v in domain.border_pairs():
        m = _measure_pair(graph, adj, u, v)
        if m is not None:
            exact[(u, v)] = m

    pathlets: list[Pathlet] = []
    if not exact:
        return Advertisement(domain.index, seq, level, pathlets, exact,
                             {"pairs": 0.0})

    if level == "mesh":
        for (u, v), (d, b, l) in exact.items():
            pathlets.append(Pathlet(domain.index, u, v, d, b, l, seq, level))

    elif level == "pathlet":


        for (u, v), (d, b, l) in exact.items():
            pathlets.append(Pathlet(domain.index, u, v, d, b, l, seq, level, 0))
            for k in range(1, max(1, q)):
                alt = _measure_pair_wider(graph, adj, u, v, b)
                if alt is None:
                    break
                d2, b2, l2 = alt
                if b2 <= b:
                    break
                pathlets.append(Pathlet(domain.index, u, v, d2, b2, l2, seq,
                                        level, k))
                b = b2

    elif level == "star":


        for u in domain.border:
            triples = [t for (a, _), t in exact.items() if a == u]
            if not triples:
                continue
            d, b, l = _median_triple(triples)
            half_loss = 1.0 - math.sqrt(max(0.0, 1.0 - l))
            pathlets.append(Pathlet(domain.index, u, -1, d / 2.0, b, half_loss,
                                    seq, level))

    elif level == "node":
        d, b, l = _median_triple(list(exact.values()))
        pathlets.append(Pathlet(domain.index, -1, -1, d, b, l, seq, level))

    adv = Advertisement(domain.index, seq, level, pathlets, exact)
    adv.distortion = _distortion(adv, exact)
    return adv


def _measure_pair_wider(graph, adj, u: int, v: int, min_bw: float):

    res = oracle_mod.solve(adj, u, v, _NO_BOUND,
                           _strictly_wider_than(min_bw), 1.0 - 1e-12)
    if not res.feasible or res.path is None or len(res.path) < 2:
        return None
    rows = graph.rows_for_path(res.path)
    keep = 1.0
    for r in rows:
        keep *= (1.0 - float(graph.edge_attr[r, A_LOSS]))
    return (float(graph.edge_attr[rows, A_DELAY].sum()),
            float(graph.edge_attr[rows, A_BW_FREE].min()), 1.0 - keep)


def _distortion(adv: Advertisement, exact: dict) -> dict[str, float]:

    d_err, b_err, pairs = [], [], 0
    for (u, v), (d, b, _l) in exact.items():
        got = adv.for_pair(u, v)
        if not got:
            continue
        pairs += 1
        best = min(got, key=lambda p: p.delay_ms)
        d_err.append(d - best.delay_ms)
        b_err.append(best.bandwidth - b)
    if not pairs:
        return {"pairs": 0.0}
    return {"pairs": float(pairs),
            "delay_optimism_ms": float(np.mean(d_err)),
            "delay_optimism_max_ms": float(np.max(d_err)),
            "bandwidth_optimism": float(np.mean(b_err)),
            "bandwidth_optimism_max": float(np.max(b_err)),
            "pathlets": float(len(adv.pathlets))}
