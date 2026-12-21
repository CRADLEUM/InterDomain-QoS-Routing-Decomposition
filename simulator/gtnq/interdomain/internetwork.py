from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..graph import A_BW_FREE, SparseGraph, build as build_graph


@dataclass
class Domain:

    index: int
    graph: SparseGraph
    border: list[int]
    offset: int
    aggregation: str = "mesh"
    name: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = f"D{self.index}"
        if len(set(self.border)) != len(self.border):
            raise ValueError(f"{self.name}: duplicate border nodes")
        if any(not (0 <= b < self.graph.n) for b in self.border):
            raise ValueError(f"{self.name}: border node outside the interior")

    @property
    def n(self) -> int:
        return self.graph.n

    def border_pairs(self) -> list[tuple[int, int]]:
        return [(u, v) for u in self.border for v in self.border if u != v]


@dataclass
class InterDomainLink:

    a_domain: int
    a_node: int
    b_domain: int
    b_node: int
    delay_ms: float
    capacity: float
    loss: float
    free: float = field(default=0.0)

    def __post_init__(self):
        if self.free == 0.0:
            self.free = self.capacity


@dataclass
class Internetwork:

    domains: list[Domain]
    links: list[InterDomainLink]
    name: str = "internetwork"

    @property
    def n_domains(self) -> int:
        return len(self.domains)

    @property
    def n_nodes(self) -> int:
        return sum(d.n for d in self.domains)

    def to_global(self, domain: int, local: int) -> int:
        return self.domains[domain].offset + int(local)

    def to_local(self, global_id: int) -> tuple[int, int]:
        for d in self.domains:
            if d.offset <= global_id < d.offset + d.n:
                return d.index, int(global_id - d.offset)
        raise ValueError(f"global node {global_id} is in no domain")

    def domain_graph(self) -> dict[int, set[int]]:
        adj: dict[int, set[int]] = {d.index: set() for d in self.domains}
        for l in self.links:
            adj[l.a_domain].add(l.b_domain)
            adj[l.b_domain].add(l.a_domain)
        return adj

    def connected(self) -> bool:
        adj = self.domain_graph()
        seen, stack = {0}, [0]
        while stack:
            for nxt in adj[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return len(seen) == self.n_domains

    def reset(self) -> None:
        for d in self.domains:
            d.graph.reset_reservations()
        for l in self.links:
            l.free = l.capacity

    def total_free(self) -> float:
        intra = sum(float(d.graph.edge_attr[:, A_BW_FREE].sum()) / 2.0
                    for d in self.domains)
        return intra + sum(l.free for l in self.links)


def _pick_border(graph: SparseGraph, count: int, rng) -> list[int]:
    deg = np.zeros(graph.n, dtype=np.float64)
    for u in graph.edge_index[0]:
        deg[u] += 1.0
    count = int(min(count, graph.n))
    weights = deg + 1.0
    chosen: list[int] = []
    pool = list(range(graph.n))
    for _ in range(count):
        w = np.asarray([weights[i] for i in pool], dtype=np.float64)
        pick = int(rng.choice(len(pool), p=w / w.sum()))
        chosen.append(pool.pop(pick))
    return sorted(chosen)


def build_internetwork(spec: dict, rng, link_cfg: dict) -> Internetwork:
    dspec = spec.get("domains", 6)
    interior = spec.get("interior", {"kind": "waxman", "n": 40})
    n_border = int(spec.get("border", 4))
    peering = str(spec.get("peering", "ring"))
    extra = int(spec.get("extra_links", 0))
    aggregation = str(spec.get("aggregation", "mesh"))

    specs = (list(dspec) if isinstance(dspec, (list, tuple))
             else [dict(interior) for _ in range(int(dspec))])

    domains, offset = [], 0
    for i, s in enumerate(specs):
        s = dict(s)
        s.setdefault("name", f"dom{i}")
        g = build_graph(s, rng, link_cfg)
        border = _pick_border(g, n_border, rng)
        domains.append(Domain(index=i, graph=g, border=border, offset=offset,
                              aggregation=s.get("aggregation", aggregation)))
        offset += g.n

    def attrs():
        caps = link_cfg.get("capacities", [100.0, 400.0, 1000.0])
        lo, hi = link_cfg.get("delay_ms", [1.0, 20.0])
        l_lo, l_hi = link_cfg.get("loss", [0.0, 0.003])
        return (float(rng.uniform(lo, hi)), float(caps[rng.integers(len(caps))]),
                float(rng.uniform(l_lo, l_hi)))

    links: list[InterDomainLink] = []
    used: dict[int, set[int]] = {d.index: set() for d in domains}

    def join(i: int, j: int) -> None:
        free_i = [b for b in domains[i].border if b not in used[i]] or domains[i].border
        free_j = [b for b in domains[j].border if b not in used[j]] or domains[j].border
        u = int(free_i[rng.integers(len(free_i))])
        v = int(free_j[rng.integers(len(free_j))])
        used[i].add(u)
        used[j].add(v)
        d, c, l = attrs()
        links.append(InterDomainLink(i, u, j, v, d, c, l))

    m = len(domains)
    if peering == "named":
        from ..graph import NSFNET_LINKS, USNET_LINKS
        table = {"nsfnet": (14, NSFNET_LINKS), "usnet": (24, USNET_LINKS)}
        name = str(spec.get("peering_name", "")).lower()
        if name not in table:
            raise KeyError(f"unknown peering graph {name!r}; have {sorted(table)}")
        n_named, pairs = table[name]
        if m != n_named:
            raise ValueError(f"peering graph {name} needs {n_named} domains, got {m}")
        for i, j in pairs:
            join(int(i), int(j))
        net = Internetwork(domains=domains, links=links,
                           name=spec.get("name", "internetwork"))
        if not net.connected():
            raise RuntimeError(f"{net.name}: domain graph is not connected")
        return net
    for i in range(m):
        join(i, (i + 1) % m)
    if peering == "random" and extra > 0 and m > 3:
        for _ in range(extra):
            i = int(rng.integers(m))
            j = int(rng.integers(m))
            if i != j and (j - i) % m not in (1, m - 1):
                join(i, j)

    net = Internetwork(domains=domains, links=links,
                       name=spec.get("name", "internetwork"))
    if not net.connected():
        raise RuntimeError(f"{net.name}: domain graph is not connected")
    return net
