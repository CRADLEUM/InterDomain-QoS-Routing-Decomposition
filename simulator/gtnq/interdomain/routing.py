from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from .. import oracle as oracle_mod
from ..graph import A_BW_FREE, A_DELAY, A_LOSS
from ..qos import loss_to_cost


@dataclass(frozen=True)
class Hop:


    kind: str
    domain: int
    u_global: int
    v_global: int
    delay_ms: float
    bandwidth: float
    loss: float
    seq: int = -1
    link_index: int = -1
    variant: int = 0


@dataclass
class Route:


    hops: list[Hop]
    advertised_delay: float
    advertised_bandwidth: float
    advertised_loss_cost: float
    domains: tuple[int, ...] = ()
    ingress_exact: bool = True

    @property
    def advertised_loss(self) -> float:
        return 1.0 - math.exp(-self.advertised_loss_cost)

    @property
    def transit_domains(self) -> tuple[int, ...]:

        return tuple(h.domain for h in self.hops if h.kind == "pathlet")

    def max_age(self, ages: dict[int, float]) -> float:

        used = [ages.get(d, 0.0) for d in self.transit_domains]
        return max(used) if used else 0.0


def _compose(hops) -> tuple[float, float, float]:

    delay = sum(h.delay_ms for h in hops)
    bw = min((h.bandwidth for h in hops), default=0.0)
    cost = sum(loss_to_cost(h.loss) for h in hops)
    return delay, bw, cost


class ViewGraph:


    def __init__(self, net, view, ages=None, q_level=None):
        self.net = net
        self.view = view
        self.ages = ages or {}
        self.out: dict[int, list[Hop]] = {}
        self._build(q_level)

    def _add(self, hop: Hop) -> None:
        self.out.setdefault(hop.u_global, []).append(hop)

    def _build(self, q_level) -> None:
        net = self.net

        for d in net.domains:
            rec = self.view.get(d.index)
            if rec is None:
                continue
            adv = rec.adv
            for (u, v) in d.border_pairs():
                for p in adv.for_pair(u, v):
                    self._add(Hop("pathlet", d.index,
                                  net.to_global(d.index, u),
                                  net.to_global(d.index, v),
                                  p.delay_ms, p.bandwidth, p.loss,
                                  seq=p.seq, variant=p.variant))

        for k, l in enumerate(net.links):
            a = net.to_global(l.a_domain, l.a_node)
            b = net.to_global(l.b_domain, l.b_node)
            self._add(Hop("interdomain", l.a_domain, a, b,
                          l.delay_ms, l.free, l.loss, link_index=k))
            self._add(Hop("interdomain", l.b_domain, b, a,
                          l.delay_ms, l.free, l.loss, link_index=k))

    def neighbours(self, node: int):
        return self.out.get(node, ())


def _interior_segment(net, domain_index: int, src_local: int, dst_local: int,
                      b_min: float, kind: str):

    if src_local == dst_local:
        return Hop(kind, domain_index, net.to_global(domain_index, src_local),
                   net.to_global(domain_index, dst_local), 0.0, float("inf"), 0.0)
    d = net.domains[domain_index]
    adj = d.graph.adjacency(residual=True)
    res = oracle_mod.solve(adj, src_local, dst_local, float("inf"), b_min,
                           1.0 - 1e-12)
    if not res.feasible or res.path is None:
        return None
    rows = d.graph.rows_for_path(res.path)
    keep = 1.0
    for r in rows:
        keep *= (1.0 - float(d.graph.edge_attr[r, A_LOSS]))
    return Hop(kind, domain_index,
               net.to_global(domain_index, src_local),
               net.to_global(domain_index, dst_local),
               float(d.graph.edge_attr[rows, A_DELAY].sum()),
               float(d.graph.edge_attr[rows, A_BW_FREE].min()),
               1.0 - keep)


def enumerate_routes(net, vg: ViewGraph, request, k: int = 16,
                     max_domains: int = 6) -> list[Route]:

    s_dom, s_local = net.to_local(request.src)
    t_dom, t_local = net.to_local(request.dst)
    b_min = float(request.b_min)
    d_max = float(request.d_max)
    c_max = loss_to_cost(float(request.l_max))

    if s_dom == t_dom:
        seg = _interior_segment(net, s_dom, s_local, t_local, b_min, "ingress")
        if seg is None:
            return []
        d, b, c = _compose([seg])
        if d > d_max + 1e-12 or b < b_min - 1e-9 or c > c_max + 1e-12:
            return []
        return [Route([seg], d, b, c, (s_dom,), True)]


    starts = []
    for u in net.domains[s_dom].border:
        seg = _interior_segment(net, s_dom, s_local, u, b_min, "ingress")
        if seg is not None:
            starts.append(seg)
    if not starts:
        return []
    egress_targets = set(net.domains[t_dom].border)

    found: list[Route] = []


    heap: list[tuple[float, float, int, int, tuple, frozenset]] = []
    seq = 0
    for seg in starts:
        heap.append((seg.delay_ms, loss_to_cost(seg.loss), seg.v_global, seq,
                     (seg,), frozenset({s_dom})))
        seq += 1
    heapq.heapify(heap)
    seen: dict[tuple[int, frozenset], list[tuple[float, float]]] = {}

    while heap and len(found) < k:
        delay, cost, node, _, hops, doms = heapq.heappop(heap)
        here_dom, here_local = net.to_local(node)

        if here_dom == t_dom and here_local in egress_targets:
            tail = _interior_segment(net, t_dom, here_local, t_local, b_min,
                                     "egress")
            if tail is not None:
                full = tuple(hops) + (tail,)
                d, b, c = _compose(full)
                if (d <= d_max + 1e-12 and b >= b_min - 1e-9
                        and c <= c_max + 1e-12):
                    found.append(Route(list(full), d, b, c,
                                       tuple(sorted(doms | {t_dom})), True))
                    continue

        key = (node, doms)
        settled = seen.setdefault(key, [])
        if any(d2 <= delay and c2 <= cost for d2, c2 in settled):
            continue
        settled.append((delay, cost))

        for hop in vg.neighbours(node):
            if hop.bandwidth < b_min - 1e-9:
                continue
            nd = delay + hop.delay_ms
            nc = cost + loss_to_cost(hop.loss)
            if nd > d_max + 1e-12 or nc > c_max + 1e-12:
                continue
            nxt_dom, _ = net.to_local(hop.v_global)
            ndoms = doms | {nxt_dom}
            if len(ndoms) > max_domains:
                continue
            heapq.heappush(heap, (nd, nc, hop.v_global, seq,
                                  tuple(hops) + (hop,), ndoms))
            seq += 1

    found.sort(key=lambda r: r.advertised_delay)
    return found[:k]
