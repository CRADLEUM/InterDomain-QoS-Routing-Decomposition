from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import oracle as oracle_mod
from ..graph import A_BW_CAP, A_BW_FREE, A_DELAY, A_LOSS

AGGREGATION_LEVELS = ("node", "star", "mesh", "pathlet")
ALL_AGGREGATION_LEVELS = (
    "node", "star", "mesh", "mesh_eligible", "mesh_widest", "pathlet", "fastwide"
)
PER_PAIR_LEVELS = ("mesh", "mesh_eligible", "mesh_widest", "pathlet", "fastwide")

FASTWIDE_BETA = 20.0

ADV_HEADER_BYTES = 32
PATHLET_ENTRY_BYTES = 32


def serialized_bytes(adv: "Advertisement") -> int:
    return ADV_HEADER_BYTES + PATHLET_ENTRY_BYTES * len(adv.pathlets)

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
    paths: dict[tuple[int, int, int], tuple[int, ...]] = field(default_factory=dict)
    util: dict[tuple[int, int, int], float] = field(default_factory=dict)

    def for_pair(self, u: int, v: int) -> list[Pathlet]:
        if self.level in PER_PAIR_LEVELS:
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
    got = _measure_rows(graph, adj, u, v, 0.0)
    return None if got is None else got[0]


def _measure_rows(graph, adj, u: int, v: int, b_min: float):
    res = oracle_mod.solve(adj, u, v, _NO_BOUND, b_min, 1.0 - 1e-12)
    if not res.feasible or res.path is None or len(res.path) < 2:
        return None
    rows = graph.rows_for_path(res.path)
    delay = float(graph.edge_attr[rows, A_DELAY].sum())
    bw = float(graph.edge_attr[rows, A_BW_FREE].min())
    keep = 1.0
    for r in rows:
        keep *= (1.0 - float(graph.edge_attr[r, A_LOSS]))
    return (delay, bw, 1.0 - keep), tuple(int(r) for r in rows)


def _utilisation(graph, rows) -> float:
    if not rows:
        return 0.0
    cap = graph.edge_attr[list(rows), A_BW_CAP]
    free = graph.edge_attr[list(rows), A_BW_FREE]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(cap > 0.0, 1.0 - free / cap, 1.0)
    return float(np.clip(u, 0.0, 1.0).max())


def _median_triple(triples) -> tuple[float, float, float]:
    arr = np.asarray(triples, dtype=np.float64)
    return (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])),
            float(np.median(arr[:, 2])))


def _measure_pair_widest(graph, adj, u: int, v: int,
                         base: tuple[float, float, float]) -> tuple[float, float, float]:
    return _widest_rows(graph, adj, u, v, base, ())[0]


def _widest_rows(graph, adj, u, v, base, base_rows):
    (best_d, best_b, best_l), best_rows = base, base_rows
    while True:
        got = _wider_rows(graph, adj, u, v, best_b)
        if got is None or got[0][1] <= best_b:
            break
        (best_d, best_b, best_l), best_rows = got
    return (best_d, best_b, best_l), best_rows


def advertise(domain, seq: int, level: str | None = None,
              q: int = 3, beta: float = FASTWIDE_BETA) -> Advertisement:
    level = (level or domain.aggregation).lower()
    if level not in ALL_AGGREGATION_LEVELS:
        raise ValueError(f"unknown aggregation level {level!r}; "
                         f"expected one of {ALL_AGGREGATION_LEVELS}")

    graph = domain.graph
    adj = graph.adjacency(residual=True)
    exact: dict[tuple[int, int], tuple[float, float, float]] = {}
    exact_rows: dict[tuple[int, int], tuple[int, ...]] = {}
    for u, v in domain.border_pairs():
        got = _measure_rows(graph, adj, u, v, 0.0)
        if got is not None:
            exact[(u, v)], exact_rows[(u, v)] = got

    pathlets: list[Pathlet] = []
    paths: dict[tuple[int, int, int], tuple[int, ...]] = {}
    util: dict[tuple[int, int, int], float] = {}
    if not exact:
        return Advertisement(domain.index, seq, level, pathlets, exact,
                             {"pairs": 0.0})

    def publish(u, v, triple, rows, variant=0):
        d, b, l = triple
        pathlets.append(Pathlet(domain.index, u, v, d, b, l, seq, level, variant))
        paths[(u, v, variant)] = rows
        util[(u, v, variant)] = _utilisation(graph, rows)

    if level == "mesh":
        for (u, v), t in exact.items():
            publish(u, v, t, exact_rows[(u, v)])

    elif level == "mesh_eligible":
        for (u, v), t in exact.items():
            rows = exact_rows[(u, v)]
            if t[1] <= 0.0:
                got = _wider_rows(graph, adj, u, v, 0.0)
                if got is not None and got[0][1] > 0.0:
                    t, rows = got
            publish(u, v, t, rows)

    elif level == "mesh_widest":
        for (u, v), t in exact.items():
            publish(u, v, *_widest_rows(graph, adj, u, v, t, exact_rows[(u, v)]))

    elif level == "pathlet":
        for (u, v), t in exact.items():
            publish(u, v, t, exact_rows[(u, v)], 0)
            b = t[1]
            for k in range(1, max(1, q)):
                got = _wider_rows(graph, adj, u, v, b)
                if got is None:
                    break
                if got[0][1] <= b:
                    break
                publish(u, v, got[0], got[1], k)
                b = got[0][1]

    elif level == "fastwide":
        for (u, v), t in exact.items():
            if t[1] >= beta - 1e-9:
                fast = (t, exact_rows[(u, v)])
            else:
                fast = _measure_rows(graph, adj, u, v, beta)
            wide = _widest_rows(graph, adj, u, v, t, exact_rows[(u, v)])
            if fast is not None:
                publish(u, v, fast[0], fast[1], 0)
            if fast is None or wide[0] != fast[0]:
                publish(u, v, wide[0], wide[1], 1)

    elif level == "star":
        for u in domain.border:
            triples = [t for (a, _), t in exact.items() if a == u]
            if not triples:
                continue
            d, b, l = _median_triple(triples)
            half_loss = 1.0 - math.sqrt(max(0.0, 1.0 - l))
            pathlets.append(Pathlet(domain.index, u, -1, d / 2.0, b, half_loss,
                                    seq, level))
            util[(u, -1, 0)] = float(np.median(
                [_utilisation(graph, exact_rows[k]) for k in exact if k[0] == u]))

    elif level == "node":
        d, b, l = _median_triple(list(exact.values()))
        pathlets.append(Pathlet(domain.index, -1, -1, d, b, l, seq, level))
        util[(-1, -1, 0)] = float(np.median(
            [_utilisation(graph, r) for r in exact_rows.values()]))

    if level in ("star", "node"):
        for (u, v), rows in exact_rows.items():
            paths[(u, v, 0)] = rows

    adv = Advertisement(domain.index, seq, level, pathlets, exact,
                        paths=paths, util=util)
    adv.distortion = _distortion(adv, exact)
    return adv


def _measure_pair_wider(graph, adj, u: int, v: int, min_bw: float):
    got = _wider_rows(graph, adj, u, v, min_bw)
    return None if got is None else got[0]


def _wider_rows(graph, adj, u: int, v: int, min_bw: float):
    return _measure_rows(graph, adj, u, v, _strictly_wider_than(min_bw))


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
