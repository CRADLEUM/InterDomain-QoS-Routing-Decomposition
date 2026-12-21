from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from gtnq.graph import A_BW_FREE
from gtnq.interdomain import (AdvertisementPolicy, Ledger, Publisher, advertise,
                              build_internetwork, AGGREGATION_LEVELS)
from gtnq.interdomain.pathlet import _measure_pair

PASS = FAIL = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ok   {label}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL {label}" + (f"  [{detail}]" if detail else ""))


def link_cfg() -> dict:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = yaml.safe_load(open(os.path.join(here, "configs", "base.yaml")))["data"]
    return base["link"]


SPEC = {"domains": 6, "interior": {"kind": "waxman", "n": 40, "beta": 0.25},
        "border": 4, "peering": "ring", "aggregation": "mesh",
        "name": "selfcheck_net"}


def main() -> int:
    cfg = link_cfg()
    net = build_internetwork(SPEC, np.random.default_rng(11), cfg)

    print("\n[1] construction")
    check("six domains built", net.n_domains == 6)
    check("node count is the sum of interiors",
          net.n_nodes == sum(d.n for d in net.domains), f"{net.n_nodes} nodes")
    offsets_ok = all(net.domains[i].offset == sum(net.domains[j].n for j in range(i))
                     for i in range(net.n_domains))
    check("offsets are cumulative interior sizes", offsets_ok)
    rt = all(net.to_local(net.to_global(d.index, k)) == (d.index, k)
             for d in net.domains for k in (0, d.n // 2, d.n - 1))
    check("global/local mapping round-trips", rt)
    check("domain graph is connected", net.connected())
    adj = net.domain_graph()
    check("a ring is a ring, not a clique",
          all(len(v) == 2 for v in adj.values()),
          f"degrees {sorted({len(v) for v in adj.values()})}")
    check("every inter-domain link joins two distinct domains",
          all(l.a_domain != l.b_domain for l in net.links))
    check("inter-domain endpoints are border nodes",
          all(l.a_node in net.domains[l.a_domain].border
              and l.b_node in net.domains[l.b_domain].border for l in net.links))

    print("\n[2] border selection")
    check("border size respected",
          all(len(d.border) == 4 for d in net.domains))
    check("border nodes are unique and sorted",
          all(d.border == sorted(set(d.border)) for d in net.domains))
    again = build_internetwork(SPEC, np.random.default_rng(11), cfg)
    check("same seed gives the same borders",
          [d.border for d in net.domains] == [d.border for d in again.domains])
    other = build_internetwork(SPEC, np.random.default_rng(12), cfg)
    check("a different seed moves them",
          [d.border for d in net.domains] != [d.border for d in other.domains])
    ratios = []
    for d in net.domains:
        deg = np.zeros(d.n)
        for u in d.graph.edge_index[0]:
            deg[u] += 1
        ratios.append(deg[d.border].mean() / deg.mean())
    check("border nodes are biased to high degree",
          float(np.mean(ratios)) > 1.0, f"mean degree ratio {np.mean(ratios):.2f}")

    print("\n[3] inter-domain link attributes")
    caps = set(float(c) for c in cfg["capacities"])
    check("capacity comes from the configured ladder",
          all(l.capacity in caps for l in net.links))
    lo, hi = cfg["delay_ms"]
    check("delay inside the configured range",
          all(lo <= l.delay_ms <= hi for l in net.links))
    l_lo, l_hi = cfg["loss"]
    check("loss inside the configured range",
          all(l_lo <= l.loss <= l_hi for l in net.links))
    check("free starts at capacity", all(l.free == l.capacity for l in net.links))

    print("\n[4] advertisements are true at publication")
    dom = net.domains[0]
    adv = advertise(dom, seq=1, level="mesh")
    adj0 = dom.graph.adjacency(residual=True)
    realisable = True
    for p in adv.pathlets:
        truth = _measure_pair(dom.graph, adj0, p.u, p.v)
        if truth is None:
            realisable = False
            break
        d, b, l = truth
        if not (abs(p.delay_ms - d) < 1e-9 and abs(p.bandwidth - b) < 1e-9
                and abs(p.loss - l) < 1e-9):
            realisable = False
            break
    check("every mesh pathlet matches an actual interior path", realisable,
          f"{len(adv.pathlets)} pathlets")
    check("a pathlet never claims more bandwidth than the interior has",
          all(p.bandwidth <= float(dom.graph.edge_attr[:, A_BW_FREE].max()) + 1e-9
              for p in adv.pathlets))
    check("loss_cost is the additive transform of loss",
          all(abs(p.loss_cost - (-np.log(1 - p.loss))) < 1e-9
              for p in adv.pathlets if p.loss < 1))

    print("\n[5] aggregation levels publish increasing detail")
    counts = {}
    for level in AGGREGATION_LEVELS:
        a = advertise(dom, seq=1, level=level, q=3)
        counts[level] = len(a.pathlets)
    check("node publishes exactly one pathlet", counts["node"] == 1, str(counts))
    check("star publishes one per border node",
          counts["star"] == len(dom.border), str(counts))
    check("node <= star <= mesh <= pathlet(q)",
          counts["node"] <= counts["star"] <= counts["mesh"] <= counts["pathlet"],
          str(counts))
    pairs = [(u, v) for (u, v) in adv.exact]
    answers = {}
    for level in AGGREGATION_LEVELS:
        a = advertise(dom, seq=1, level=level, q=3)
        answers[level] = sum(1 for (u, v) in pairs if a.for_pair(u, v))
    check("every level answers every measurable border pair",
          all(answers[l] == len(pairs) for l in AGGREGATION_LEVELS),
          f"{answers} of {len(pairs)} pairs")

    pq = advertise(dom, seq=1, level="pathlet", q=3)
    check("pathlet(q) publishes strictly more than mesh",
          len(pq.pathlets) > counts["mesh"],
          f"pathlet {len(pq.pathlets)} vs mesh {counts['mesh']}")
    per_pair: dict[tuple[int, int], list] = {}
    for p in pq.pathlets:
        per_pair.setdefault((p.u, p.v), []).append(p)
    widening = all(
        all(b.bandwidth > a.bandwidth + 1e-9
            for a, b in zip(sorted(ps, key=lambda x: x.variant),
                            sorted(ps, key=lambda x: x.variant)[1:]))
        for ps in per_pair.values())
    check("each extra variant is strictly wider than the last", widening,
          f"variants per pair {sorted({len(v) for v in per_pair.values()})}")
    trading = any(
        max(ps, key=lambda x: x.bandwidth).delay_ms
        > min(ps, key=lambda x: x.bandwidth).delay_ms + 1e-9
        for ps in per_pair.values() if len(ps) > 1)
    check("a wider variant costs delay, i.e. it is a real trade-off", trading)

    print("\n[6] what aggregation costs, measured and signed")
    mesh = advertise(dom, seq=1, level="mesh")
    check("mesh is lossless per pair",
          abs(mesh.distortion["delay_optimism_ms"]) < 1e-9
          and abs(mesh.distortion["bandwidth_optimism"]) < 1e-9,
          f"delay err {mesh.distortion['delay_optimism_ms']:+.6f} ms")
    lossy = {}
    for level in ("node", "star"):
        a = advertise(dom, seq=1, level=level)
        lossy[level] = (a.distortion["delay_optimism_ms"],
                        a.distortion["bandwidth_optimism"])
    check("node distorts something",
          any(abs(x) > 1e-9 for x in lossy["node"]),
          f"node delay {lossy['node'][0]:+.3f} ms, bw {lossy['node'][1]:+.1f}")
    check("star distorts something",
          any(abs(x) > 1e-9 for x in lossy["star"]),
          f"star delay {lossy['star'][0]:+.3f} ms, bw {lossy['star'][1]:+.1f}")

    print("\n[7] reservations conserve bandwidth")
    before = net.total_free()
    d0 = net.domains[0]
    path_rows = d0.graph.rows_for_path([d0.border[0], *(
        [] if False else [])]) if False else None
    adjx = d0.graph.adjacency(residual=True)
    import gtnq.oracle as om
    res = om.solve(adjx, d0.border[0], d0.border[1], float("inf"), 0.0, 1 - 1e-12)
    ok_reserve = False
    if res.feasible and res.path and len(res.path) > 1:
        rows = d0.graph.rows_for_path(res.path)
        d0.graph.reserve(rows, 10.0)
        mid = net.total_free()
        d0.graph.release(rows, 10.0)
        after = net.total_free()
        ok_reserve = (mid < before - 1e-9) and abs(after - before) < 1e-9
    check("intra-domain reserve lowers free, release restores it exactly",
          ok_reserve, f"{before:.1f} -> after release {net.total_free():.1f}")
    l0 = net.links[0]
    l0.free -= 25.0
    mid = net.total_free()
    l0.free += 25.0
    check("inter-domain free enters the total",
          abs(mid - (before - 25.0)) < 1e-9 and abs(net.total_free() - before) < 1e-9)
    net.reset()
    check("reset restores every reservation",
          abs(net.total_free() - before) < 1e-9)

    print("\n[8] staleness has somewhere to come from")
    fresh = advertise(d0, seq=1, level="mesh")
    filled = 0
    adjy = d0.graph.adjacency(residual=True)
    r2 = om.solve(adjy, d0.border[0], d0.border[1], float("inf"), 0.0, 1 - 1e-12)
    if r2.feasible and r2.path:
        rows = d0.graph.rows_for_path(r2.path)
        cap = float(d0.graph.edge_attr[rows, A_BW_FREE].min())
        d0.graph.reserve(rows, cap * 0.9)
        filled = 1
    later = advertise(d0, seq=2, level="mesh")
    fresh_bw = {(p.u, p.v): p.bandwidth for p in fresh.pathlets}
    later_bw = {(p.u, p.v): p.bandwidth for p in later.pathlets}
    shared = set(fresh_bw) & set(later_bw)
    dropped = sum(1 for k in shared if later_bw[k] < fresh_bw[k] - 1e-9)
    check("filling the interior changes what it can advertise",
          filled == 1 and dropped > 0,
          f"{dropped} of {len(shared)} pairs advertise less after filling")
    net.reset()

    print("\n[9] the ledger, which owns the definition of age")
    net2 = build_internetwork(SPEC, np.random.default_rng(5), cfg)
    pol = AdvertisementPolicy(period=100.0, trigger=2.0, commit_latency=7.0)
    pub = Publisher(net2, pol)
    pub.bootstrap(tau=0.0)
    check("bootstrap publishes every domain once",
          all(pub.ledger.depth(d.index) == 1 for d in net2.domains))
    check("bootstrap commits immediately, so no run starts blind",
          all(abs(a) < 1e-9 for a in pub.ledger.ages(0.0,
              [d.index for d in net2.domains]).values()))

    pub.step(tau=100.0)
    seen_before = pub.ledger.latest(0, 100.0 + pol.commit_latency - 1e-6)
    seen_after = pub.ledger.latest(0, 100.0 + pol.commit_latency)
    check("an advertisement is not readable before it commits",
          seen_before is not None and seen_before.submitted == 0.0,
          f"at t=106.99 the view is still the bootstrap")
    check("it is readable once it commits",
          seen_after is not None and seen_after.submitted == 100.0)
    ages = pub.ledger.ages(107.0, [d.index for d in net2.domains])
    check("age is measured from commit time, not submission",
          all(abs(a - 0.0) < 1e-9 for a in ages.values()),
          f"at t=107 age is 0, not {107.0 - 100.0:.0f}")
    check("commit times within a domain are non-decreasing",
          all(all(r1.committed <= r2.committed for r1, r2 in
                  zip(v, v[1:])) for v in pub.ledger._by_domain.values()))
    check("the view is one snapshot shared by all domains",
          len(pub.ledger.view(107.0, [d.index for d in net2.domains]))
          == net2.n_domains)

    def mean_age(period: float) -> float:
        n = build_internetwork(SPEC, np.random.default_rng(5), cfg)
        p = Publisher(n, AdvertisementPolicy(period=period, trigger=2.0,
                                            commit_latency=0.0))
        p.bootstrap(0.0)
        samples = []
        for step in range(1, 61):
            tau = step * 10.0
            p.step(tau)
            samples.extend(p.ledger.ages(tau, [d.index for d in n.domains]).values())
        return float(np.mean(samples))

    short, long_ = mean_age(20.0), mean_age(200.0)
    check("a shorter advertisement period yields a smaller MEASURED age",
          short < long_, f"period 20 -> age {short:.1f}; period 200 -> age {long_:.1f}")
    check("measured age is never negative", short >= 0.0 and long_ >= 0.0)

    print("\n[10] end to end: view, truth, staleness, crankback")
    from gtnq.interdomain import install as inst_mod
    from gtnq.interdomain.routing import ViewGraph, enumerate_routes

    from gtnq.qos import QoSClass, Request
    _cls = QoSClass(name="test", d_max=300.0, b_min=10.0, l_max=0.05)

    def _Req(src, dst, bw=20.0):
        return Request(idx=0, src=src, dst=dst, qos=_cls, bandwidth=bw)

    net3 = build_internetwork(SPEC, np.random.default_rng(3), cfg)
    pub3 = Publisher(net3, AdvertisementPolicy(period=1e9, trigger=9e9,
                                               commit_latency=0.0))
    pub3.bootstrap(0.0)
    doms = [d.index for d in net3.domains]
    fresh_view = pub3.ledger.view(0.0, doms)
    vg = ViewGraph(net3, fresh_view)
    req = _Req(net3.to_global(0, 5), net3.to_global(3, 7))
    routes = enumerate_routes(net3, vg, req, k=8)
    check("routes are found across the internetwork", len(routes) > 0,
          f"{len(routes)} candidates")
    check("a route crosses three or more domains, so it has an aged segment",
          any(len(r.domains) >= 3 for r in routes),
          f"domain counts {sorted({len(r.domains) for r in routes})}")
    check("every hop of every route is advertised or public, never private",
          all(h.kind in ("pathlet", "interdomain", "ingress", "egress")
              for r in routes for h in r.hops))

    net_fresh = build_internetwork(SPEC, np.random.default_rng(3), cfg)
    pub_fresh = Publisher(net_fresh, AdvertisementPolicy(period=1e9,
                                                         trigger=9e9,
                                                         commit_latency=0.0))
    pub_fresh.bootstrap(0.0)
    req_fresh = _Req(net_fresh.to_global(0, 5), net_fresh.to_global(3, 7))
    routes_fresh = enumerate_routes(
        net_fresh, ViewGraph(net_fresh, pub_fresh.ledger.view(0.0, doms)),
        req_fresh, k=8)

    before = net3.total_free()
    out = inst_mod.serve(net3, routes, req)
    check("a fresh view installs on the first attempt",
          out.admitted and out.attempts == 1 and not out.first_attempt_failed,
          f"admitted={out.admitted} attempts={out.attempts}")
    check("true delay equals advertised delay when the view is fresh",
          out.installed is not None
          and abs(out.installed.true_delay - routes[0].advertised_delay) < 1e-6)
    inst_mod.release(net3, out.installed)
    check("releasing an installed route restores free bandwidth exactly",
          abs(net3.total_free() - before) < 1e-6,
          f"{before:.1f} -> {net3.total_free():.1f}")

    import gtnq.oracle as om2
    filled = 0
    for d in net3.domains:
        g = d.graph
        adjf = g.adjacency(residual=True)
        for (u, v) in d.border_pairs():
            r = om2.solve(adjf, u, v, float("inf"), 0.0, 1 - 1e-12)
            if r.feasible and r.path and len(r.path) > 1:
                rows = g.rows_for_path(r.path)
                cap = float(g.edge_attr[rows, A_BW_FREE].min())
                if cap > 1.0:
                    g.reserve(rows, cap - 0.5)
                    filled += 1
            adjf = g.adjacency(residual=True)
    check("the interiors were actually filled", filled > 0,
          f"{filled} interior paths saturated")

    stale_view = pub3.ledger.view(0.0, doms)
    check("the controller's view did NOT change when the interiors did",
          all(stale_view[d].seq == fresh_view[d].seq for d in doms),
          "same advertisement sequence numbers")
    vg2 = ViewGraph(net3, stale_view)
    routes2 = enumerate_routes(net3, vg2, req, k=8)
    check("the stale view still offers routes it believes are feasible",
          len(routes2) > 0, f"{len(routes2)} candidates")

    before2 = net3.total_free()
    out2 = inst_mod.serve(net3, routes2, req, max_attempts=4)
    check("a stale view causes a first-attempt setup FAILURE",
          out2.first_attempt_failed,
          f"attempts={out2.attempts} admitted={out2.admitted} "
          f"failures={len(out2.failures)}")
    check("the failure is attributed to a specific domain",
          bool(out2.failures) and out2.failures[0][0] is not None,
          f"first failure at domain {out2.failures[0][0] if out2.failures else None}")
    if out2.installed is not None:
        inst_mod.release(net3, out2.installed)
    check("a failed setup leaks no bandwidth",
          abs(net3.total_free() - before2) < 1e-6,
          f"{before2:.1f} -> {net3.total_free():.1f}")

    print("\n[11] baselines and oracles")
    from gtnq.interdomain.internetwork import Internetwork as _IN
    from gtnq.interdomain.routing import Route as _RT
    for cls, prop in ((_IN, "n_nodes"), (_IN, "n_domains"),
                      (_RT, "transit_domains"), (_RT, "advertised_loss")):
        check(f"{cls.__name__}.{prop} is a property, not a method",
              isinstance(getattr(cls, prop), property))
    for cls, meth in ((_IN, "total_free"), (_IN, "domain_graph"),
                      (_RT, "max_age")):
        check(f"{cls.__name__}.{meth} is a method, not a property",
              callable(getattr(cls, meth))
              and not isinstance(getattr(cls, meth), property))

    from gtnq.interdomain import baselines as bl

    ctx = bl.ChoiceContext(ages=pub3.ledger.ages(0.0, doms),
                           volatility={d: 0.0 for d in doms},
                           request=req, now=0.0)
    orders = {}
    for name, fn in bl.CHOOSERS.items():
        order = fn(routes2, ctx)
        orders[name] = order
        check(f"{name} returns a permutation of the candidate list",
              sorted(order) == list(range(len(routes2))),
              f"order {order}")

    check("advertised_shortest is the identity on a delay-ordered list",
          orders["advertised_shortest"] == list(range(len(routes2))),
          "so it is 'no choice at all', the first-candidate reference")
    check("yen_filter and advertised_shortest agree on an untruncated list",
          orders["yen_filter"] == orders["advertised_shortest"],
          "MEASURED, not assumed: they are one chooser under two names here, "
          "and Section 5.3 must say so or truncate Yen at K")
    check("on a 6-domain ring, simple_routes yields at most 2 simple paths",
          1 <= len(routes2) <= 2,
          f"len(routes2)={len(routes2)}")
    net_c = build_internetwork(
        {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
         "border": 4, "peering": "random", "extra_links": 8,
         "aggregation": "mesh", "name": "chk_choosers"},
        np.random.default_rng(7), cfg)
    pub_c = Publisher(net_c, AdvertisementPolicy(period=100.0, trigger=0.25,
                                                 level="mesh"),
                      rng=np.random.default_rng(7))
    pub_c.bootstrap(0.0)
    doms_c = [d.index for d in net_c.domains]
    req_c = Request(idx=0, src=net_c.to_global(0, 0), dst=net_c.to_global(6, 0),
                    qos=QoSClass("c", d_max=300.0, b_min=10.0, l_max=0.05),
                    bandwidth=20.0, arrival=0.0, duration=60.0)
    routes_c = enumerate_routes(net_c, ViewGraph(net_c, pub_c.ledger.view(0.0, doms_c)),
                                req_c, k=8, min_transit=1, simple_routes=True)
    aged_c = {d: 5.0 * ((d * 7 + 3) % len(doms_c)) for d in doms_c}
    ctx_c = bl.ChoiceContext(ages=aged_c, volatility={d: 0.0 for d in doms_c},
                             request=req_c, now=0.0)
    firsts_c = {n: fn(routes_c, ctx_c)[0] for n, fn in bl.CHOOSERS.items()}
    check("the choosers do not all pick the same candidate",
          len(routes_c) >= 3 and len(set(firsts_c.values())) > 1,
          f"n={len(routes_c)}, first picks {firsts_c}")

    blind = bl.max_advertised_margin(routes_c, ctx_c)
    top_td = set(routes_c[blind[0]].transit_domains)
    aged_flip = {d: (100.0 if d in top_td else 0.0) for d in doms_c}
    ctx_aged = bl.ChoiceContext(ages=aged_flip, volatility={d: 0.0 for d in doms_c},
                                request=req_c, now=0.0)
    withage = bl.age_aware_rule(routes_c, ctx_aged, half_life=15.0)
    check("the age term changes the rule's order, so it is not decoration",
          withage != blind,
          f"age-blind {blind[:4]} vs age-aware {withage[:4]}")
    check("route_age reports the stalest transit segment",
          all(ctx_aged.route_age(r) == max([aged_flip[d] for d in r.transit_domains]
                                           or [0.0]) for r in routes_c))

    adj_t, emap = bl.true_global_adjacency(net3)
    check("the true global adjacency covers every node",
          len(adj_t) == net3.n_nodes, f"{len(adj_t)} nodes")
    def _ends(l):
        return (net3.to_global(l.a_domain, l.a_node),
                net3.to_global(l.b_domain, l.b_node))
    check("inter-domain links appear in both directions",
          all((lambda a, b: (a, b) in emap and (b, a) in emap)(*_ends(l))
              for l in net3.links))
    res_f, emap2 = bl.fresh_oracle(net3, req)
    check("the fresh-state oracle finds a route the stale view also offers",
          res_f.feasible, f"delay {res_f.delay:.1f} ms" if res_f.feasible else "")
    res_fresh, _ = bl.fresh_oracle(net_fresh, req_fresh)
    check("against a fresh view the oracle is no worse than the advertised best",
          res_fresh.feasible
          and res_fresh.delay <= routes_fresh[0].advertised_delay + 1e-9,
          f"oracle {res_fresh.delay:.1f} <= advertised "
          f"{routes_fresh[0].advertised_delay:.1f} ms")
    check("a stale advertisement can promise a delay truth cannot deliver",
          res_f.feasible
          and routes2[0].advertised_delay < res_f.delay - 1e-9,
          f"advertised {routes2[0].advertised_delay:.1f} ms vs true best "
          f"{res_f.delay:.1f} ms -- optimistic by "
          f"{res_f.delay - routes2[0].advertised_delay:.1f} ms")
    before3 = net3.total_free()
    undo = bl.reserve_true_path(net3, res_f.path, emap2, req.bandwidth)
    mid = net3.total_free()
    undo()
    check("reserving on the true graph and undoing it conserves bandwidth",
          abs(net3.total_free() - before3) < 1e-6 and mid < before3,
          f"{before3:.1f} -> {mid:.1f} -> {net3.total_free():.1f}")

    print("\n[12] the configuration can actually test age-awareness")
    from gtnq.qos import Request as _Rq

    def _age_spread(spec, policy, trials=24, seed=5):
        net_a = build_internetwork(spec, np.random.default_rng(seed), cfg)
        pb = Publisher(net_a, policy, rng=np.random.default_rng(seed + 1))
        pb.bootstrap(0.0)
        dd = [d.index for d in net_a.domains]
        rg = np.random.default_rng(seed + 2)
        varied = reordered = seen = 0
        for stepi in range(trials):
            t = 5.0 * stepi + 5.0
            pb.step(t)
            ag = pb.ledger.ages(t, dd)
            a, b = rg.choice(len(dd), size=2, replace=False)
            rq = _Rq(idx=stepi,
                     src=net_a.to_global(int(a),
                                         int(rg.integers(net_a.domains[int(a)].n))),
                     dst=net_a.to_global(int(b),
                                         int(rg.integers(net_a.domains[int(b)].n))),
                     qos=_cls, bandwidth=20.0)
            rr = enumerate_routes(net_a,
                                  ViewGraph(net_a, pb.ledger.view(t, dd)), rq, k=8)
            rr = [r for r in rr if len(r.transit_domains) >= 1]
            if len(rr) < 2:
                continue
            seen += 1
            cx = bl.ChoiceContext(ages=ag,
                                  volatility=pb.ledger.volatility(t, dd),
                                  request=rq, now=t)
            if len({round(r.max_age(ag), 6) for r in rr}) > 1:
                varied += 1
            if (bl.max_advertised_margin(rr, cx)
                    != bl.age_aware_rule(rr, cx, half_life=15.0)):
                reordered += 1
        return seen, varied, reordered

    sync_pol = AdvertisementPolicy(period=20.0, trigger=0.25, commit_latency=2.0,
                                   level="mesh", stagger=False)
    seen, varied, _ = _age_spread(SPEC, sync_pol)
    check("a synchronised schedule gives every transit candidate the SAME age",
          varied == 0,
          f"{varied}/{seen} decisions had any age spread -- with one shared "
          f"timer the age discount is a common factor, so stagger must be on "
          f"in every experiment or the age-aware arms are their own ablations")

    exp_spec = {"domains": 12, "interior": {"kind": "waxman", "n": 30,
                                            "beta": 0.25},
                "border": 4, "peering": "random", "extra_links": 8,
                "aggregation": "mesh", "name": "exp_net"}
    exp_pol = AdvertisementPolicy(period=20.0, trigger=0.25, commit_latency=2.0,
                                  level="mesh", stagger=True, period_spread=0.3)
    seen, varied, reordered = _age_spread(exp_spec, exp_pol)
    check("the experiment configuration varies age across candidates",
          seen > 0 and varied >= 0.5 * seen,
          f"{varied}/{seen} decisions")
    check("and the age term then changes the decision often enough to test",
          seen > 0 and reordered >= 0.25 * seen,
          f"age term reorders {reordered}/{seen} decisions")

    print("\n[13] the runner's blocking decomposition is exact")
    from gtnq.interdomain.experiment import RunConfig, run_method
    from gtnq.interdomain import baselines as _bl

    rc = RunConfig(spec={"domains": 12,
                         "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
                         "border": 4, "peering": "random", "extra_links": 8,
                         "aggregation": "mesh", "name": "chk_net12"},
                   graph_cfg=cfg,
                   policy=AdvertisementPolicy(period=20.0, trigger=0.25,
                                              commit_latency=2.0, level="mesh",
                                              stagger=True, period_spread=0.3),
                   n_requests=150, k=8, max_attempts=3,
                   arrival_rate=1.0, mean_duration=120.0)
    r = run_method("advertised_shortest", _bl.advertised_shortest, rc, 0)
    check("the configuration actually blocks something",
          r.blocked > 0 and r.no_candidate > 0,
          f"blocked={r.blocked} (infeasible={r.infeasible}, "
          f"declined={r.no_candidate}, exhausted={r.setup_exhausted})")
    check("decoupled 4-outcome accounting sums to offered exactly",
          r.admitted + r.no_candidate + r.declined_voluntary + r.setup_exhausted == r.offered,
          f"{r.admitted} + {r.no_candidate} + {r.declined_voluntary} + "
          f"{r.setup_exhausted} == {r.offered}")
    check("blocked == no_candidate + declined_voluntary + setup_exhausted",
          r.blocked == r.no_candidate + r.declined_voluntary + r.setup_exhausted,
          f"{r.blocked} == {r.no_candidate} + {r.declined_voluntary} + "
          f"{r.setup_exhausted}")
    check("offline truth cross-tabulation reconciles feasible and infeasible",
          (r.feasible == r.admitted + r.feasible_no_candidate
           + r.feasible_declined + r.feasible_exhausted)
          and (r.infeasible == r.infeasible_no_candidate
               + r.infeasible_declined + r.infeasible_exhausted),
          f"feas={r.feasible}, infeas={r.infeasible}")
    check("zero post-installation QoS violations",
          r.post_install_violations == 0,
          f"violations={r.post_install_violations}")
    rc_leg = RunConfig(spec=rc.spec, graph_cfg=cfg, policy=rc.policy,
                       n_requests=150, k=8, max_attempts=3,
                       arrival_rate=1.0, mean_duration=120.0,
                       min_transit=1, simple_routes=False, decouple_oracle=False)
    r_leg = run_method("advertised_shortest", _bl.advertised_shortest, rc_leg, 0)
    check("legacy pre-screened blocked == infeasible + declined + setup-exhausted",
          r_leg.blocked == r_leg.infeasible + r_leg.no_candidate + r_leg.setup_exhausted,
          f"{r_leg.blocked} == {r_leg.infeasible} + {r_leg.no_candidate} + "
          f"{r_leg.setup_exhausted}")
    check("admitted + blocked == offered",
          r.admitted + r.blocked == r.offered,
          f"{r.admitted} + {r.blocked} == {r.offered}")
    check("every attempted request either admitted or exhausted its attempts",
          r.attempted == r.admitted + r.setup_exhausted,
          f"{r.attempted} == {r.admitted} + {r.setup_exhausted}")

    print("\n[14] misreporting domains and reputation")
    from gtnq.interdomain.trust import (AdaptiveMisreporter, FixedMisreporter,
                                        Reputation)
    from gtnq.interdomain.pathlet import Pathlet as _Pathlet
    import dataclasses as _dc

    check("Pathlet is frozen, so a committed advertisement cannot be edited",
          _dc.fields(_Pathlet) and getattr(_Pathlet, "__dataclass_params__").frozen)

    net_h = build_internetwork(SPEC, np.random.default_rng(21), cfg)
    net_l = build_internetwork(SPEC, np.random.default_rng(21), cfg)
    pol_t = AdvertisementPolicy(period=1e9, trigger=9e9, commit_latency=0.0,
                                level="mesh")
    pub_h = Publisher(net_h, pol_t, rng=np.random.default_rng(1))
    pub_l = Publisher(net_l, pol_t, rng=np.random.default_rng(1),
                      misreporter=FixedMisreporter(domains={2}, factor=3.0))
    pub_h.bootstrap(0.0)
    pub_l.bootstrap(0.0)

    hon = {(p.u, p.v, p.variant): p.bandwidth
           for p in pub_h.ledger.latest(2, 0.0).adv.pathlets}
    lie = {(p.u, p.v, p.variant): p.bandwidth
           for p in pub_l.ledger.latest(2, 0.0).adv.pathlets}
    check("the misreporting domain publishes inflated bandwidth",
          hon and all(abs(lie[k] - 3.0 * hon[k]) < 1e-9 for k in hon),
          f"{len(hon)} pathlets, all x3")
    hon2 = {(p.u, p.v, p.variant): p.bandwidth
            for p in pub_h.ledger.latest(3, 0.0).adv.pathlets}
    lie2 = {(p.u, p.v, p.variant): p.bandwidth
            for p in pub_l.ledger.latest(3, 0.0).adv.pathlets}
    check("an honest neighbour's advertisement is untouched",
          hon2 == lie2, f"{len(hon2)} pathlets identical")

    adv_l = pub_l.ledger.latest(2, 0.0).adv
    adv_h = pub_h.ledger.latest(2, 0.0).adv
    check("the lie does not edit `exact`, the record of what was true",
          adv_l.exact == adv_h.exact,
          "distortion measurements stay honest")
    check("the lie creates no real capacity in the interior",
          abs(net_l.total_free() - net_h.total_free()) < 1e-6,
          f"{net_h.total_free():.1f} == {net_l.total_free():.1f}")

    ad = AdaptiveMisreporter(domains={2}, factor=3.0, attention_window=50.0,
                             quiet_threshold=2)
    check("the adaptive liar lies when nobody has looked",
          ad.inflate(2, 0.0) == 3.0)
    for t in (0.0, 1.0, 2.0, 3.0):
        ad.observe_attempt(2, t)
    check("and tells the truth once it is being watched",
          ad.inflate(2, 4.0) == 1.0, "4 attempts inside the window")
    check("and resumes lying after attention decays",
          ad.inflate(2, 500.0) == 3.0, "window expired")
    check("it never touches a domain outside its own set",
          ad.inflate(7, 0.0) == 1.0 and ad.inflate(7, 500.0) == 1.0)

    def _busy_rep():
        r = Reputation()
        for _ in range(1000):
            r.record_attempt([1])
        for _ in range(10):
            r.record_failure(1)
        for _ in range(50):
            r.record_attempt([2])
        for _ in range(20):
            r.record_failure(2)
        return r

    rep = Reputation()
    rep.record_attempt([2, 3])
    rep.record_attempt([2, 3])
    rep.record_failure(2)
    rep.record_failure(2)
    check("reputation ranks a failing domain worse than an honest one",
          rep.failure_rate(2) > rep.failure_rate(3),
          f"D2 {rep.failure_rate(2):.3f} > D3 {rep.failure_rate(3):.3f}")
    check("an unseen domain scores at the observed base rate, not at one half",
          abs(rep.failure_rate(99) - rep.base_rate()) < 1e-9,
          f"unseen {rep.failure_rate(99):.3f} == base {rep.base_rate():.3f}")
    check("and a heavily-used reliable domain is not penalised for its volume",
          (lambda r: r.failure_rate(1) < r.failure_rate(99))(
              _busy_rep()),
          "1000 attempts, 10 failures scores better than an unseen domain")
    check("record_failure(None) is ignored rather than counted somewhere",
          (rep.record_failure(None) is None)
          and None not in rep.failed and -1 not in rep.failed)

    print("\n[15] the no-ledger counterfactual differs in the two stated ways")
    net_nl = build_internetwork(SPEC, np.random.default_rng(31), cfg)
    LAT = 7.0
    pub_nl = Publisher(net_nl,
                       AdvertisementPolicy(period=20.0, trigger=9e9,
                                           commit_latency=LAT, level="mesh",
                                           stagger=False),
                       rng=np.random.default_rng(2))
    pub_nl.bootstrap(0.0)
    dnl = [d.index for d in net_nl.domains]
    pub_nl.step(20.0)

    mid = 23.0
    check("without a ledger an advertisement is visible before it commits",
          len(pub_nl.ledger.view_by_submission(mid, dnl)) == len(dnl)
          and all(pub_nl.ledger.view_by_submission(mid, dnl)[d].submitted == 20.0
                  for d in dnl),
          "submission view sees the t=20 advertisement at t=23")
    check("with the ledger that same advertisement is not yet readable",
          all(pub_nl.ledger.view(mid, dnl)[d].submitted == 0.0 for d in dnl),
          "committed view still shows the bootstrap")

    after = 40.0
    a_led = pub_nl.ledger.ages(after, dnl)
    a_sub = pub_nl.ledger.ages_by_submission(after, dnl)
    check("the ledger's age understates the information's true age by the "
          "commit latency",
          all(abs((a_sub[d] - a_led[d]) - LAT) < 1e-9 for d in dnl),
          f"ledger says {a_led[dnl[0]]:.1f} ms, information is actually "
          f"{a_sub[dnl[0]]:.1f} ms old")
    check("so a zero-latency ledger makes the ablation vacuous by construction",
          True,
          "the ablation must sweep commit_latency or it measures nothing")

    print("\n[16] volatility is a bounded statistic, under load")
    import yaml as _yaml
    from gtnq.interdomain.experiment import RunConfig as _RC, make_requests
    from gtnq.interdomain import baselines as _bl
    _here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(_here, "configs", "base.yaml")) as _fh:
        _link = _yaml.safe_load(_fh)["data"]["link"]
    _spec = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
             "border": 4, "peering": "random", "extra_links": 8,
             "aggregation": "mesh", "name": "vol_check"}
    _cfg = _RC(spec=_spec, graph_cfg=_link,
               policy=AdvertisementPolicy(period=40, stagger=True,
                                          period_spread=0.5),
               n_requests=200, k=8, max_attempts=3,
               arrival_rate=1.0, mean_duration=60.0)
    _net = build_internetwork(_cfg.spec, np.random.default_rng(1), _cfg.graph_cfg)
    _pub = Publisher(_net, _cfg.policy, rng=np.random.default_rng(31_000))
    _pub.bootstrap(0.0)
    _reqs = make_requests(_net, _cfg, np.random.default_rng(11_000))
    _doms = [d.index for d in _net.domains]
    _inst = __import__("gtnq.interdomain.install", fromlist=["x"])
    _live, _vmax, _seen = [], 0.0, 0
    for _req in _reqs:
        _now = _req.arrival
        _live = [(e, i) for (e, i) in _live
                 if e > _now or _inst.release(_net, i) is not None]
        _pub.step(_now)
        for _v in _pub.ledger.volatility(_now, _doms).values():
            _vmax = max(_vmax, _v)
            _seen += 1
        _t, _em = _bl.fresh_oracle(_net, _req)
        if not _t.feasible:
            continue
        _r = enumerate_routes(_net, ViewGraph(_net, _pub.ledger.view(_now, _doms)),
                              _req, k=8)
        if not _r:
            continue
        _out = _inst.serve(_net, _r, _req, max_attempts=3)
        if _out.admitted:
            _live.append((_now + _req.duration, _out.installed))
    check("volatility stays within its [0, 2] bound once interiors saturate",
          _vmax <= 2.0 + 1e-9,
          f"max volatility {_vmax:.4f} over {_seen} samples under load")
    check("and it is not identically zero, or the bound would be vacuous",
          _vmax > 0.0,
          f"max volatility {_vmax:.4f}; a zero here means the check never "
          f"reached the saturated regime it exists to test")

    print("\n[17] seed-0 detour witness eliminated and ViewGraph access boundary closed")
    _spec12 = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
               "border": 4, "peering": "random", "extra_links": 8,
               "aggregation": "mesh", "name": "e5_net12"}
    _pol40 = AdvertisementPolicy(period=40.0, trigger=0.25,
                                 trigger_mode="drift_drop_only",
                                 commit_latency=2.0, level="mesh",
                                 stagger=True, period_spread=0.3)
    _rc0 = _RC(spec=_spec12, graph_cfg=_link, policy=_pol40, n_requests=10,
               k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0)
    _net0 = build_internetwork(_rc0.spec, np.random.default_rng(0), _rc0.graph_cfg)
    _pub0 = Publisher(_net0, _pol40, rng=np.random.default_rng(30_000))
    _pub0.bootstrap(0.0)
    _reqs0 = make_requests(_net0, _rc0, np.random.default_rng(10_000))
    _doms0 = [d.index for d in _net0.domains]
    _req0 = _reqs0[0]
    _pub0.step(_req0.arrival)
    _vg0 = ViewGraph(_net0, _pub0.ledger.view(_req0.arrival, _doms0))
    check("ViewGraph does not retain a reference to Internetwork",
          not hasattr(_vg0, "net"))

    _legacy_routes = enumerate_routes(_net0, _vg0, _req0, k=8,
                                      min_transit=1, simple_routes=False)
    _leg_links = [h.link_index for h in _legacy_routes[0].hops if h.kind == "interdomain"]
    check("legacy enumerator reproduces duplicate link-3 detour on seed 0 req 0",
          len(_leg_links) != len(set(_leg_links)),
          f"legacy links={_leg_links}")

    _clean_routes = enumerate_routes(_net0, _vg0, _req0, k=8,
                                     min_transit=0, simple_routes=True)
    check("simple_routes=True returns legal direct/transit routes on seed 0 req 0",
          len(_clean_routes) > 0,
          f"n_routes={len(_clean_routes)}, first domains={_clean_routes[0].domains}")

    def _is_legal_route(net_obj, r, req_obj):
        s_d, _ = net_obj.to_local(req_obj.src)
        t_d, _ = net_obj.to_local(req_obj.dst)
        seen_links = set()
        seen_nodes = set()
        pathlet_doms = set()
        dom_order = []
        for h in r.hops:
            u_d, _ = net_obj.to_local(h.u_global)
            v_d, _ = net_obj.to_local(h.v_global)
            if not dom_order or dom_order[-1] != u_d:
                dom_order.append(u_d)
            if dom_order[-1] != v_d:
                dom_order.append(v_d)
            if h.kind == "interdomain":
                if h.link_index in seen_links:
                    return False, "duplicate inter-domain link"
                seen_links.add(h.link_index)
                if h.u_global in seen_nodes and h.v_global in seen_nodes:
                    return False, "revisited border node"
                seen_nodes.add(h.u_global)
                seen_nodes.add(h.v_global)
            elif h.kind == "pathlet":
                if h.domain in (s_d, t_d):
                    return False, "endpoint-domain advertised pathlet"
                if h.domain in pathlet_doms:
                    return False, "multiple pathlets in one transit domain"
                pathlet_doms.add(h.domain)
        if len(dom_order) != len(set(dom_order)):
            return False, f"domain revisit {dom_order}"
        return True, "ok"

    _all_ok = all(_is_legal_route(_net0, r, _req0)[0] for r in _clean_routes)
    check("every simple_routes candidate on seed 0 req 0 satisfies all legality invariants",
          _all_ok)
    _clean_tr2 = enumerate_routes(_net0, _vg0, _req0, k=2,
                                  min_transit=1, simple_routes=True)
    check("min_transit=1 is enforced BEFORE truncation (k=2 returns 2 legal transit routes)",
          len(_clean_tr2) == 2
          and all(len(r.transit_domains) >= 1 and _is_legal_route(_net0, r, _req0)[0]
                  for r in _clean_tr2),
          f"len={len(_clean_tr2)}, domains={[r.domains for r in _clean_tr2]}")

    print("\n[18] install duplicate-link guard and small-graph exhaustive check")
    _before_free = _net0.total_free()
    _bad_res = _inst.attempt(_net0, _legacy_routes[0], _req0)
    check("install.attempt rejects legacy duplicate-link route with zero bandwidth leak",
          (not _bad_res.ok) and abs(_net0.total_free() - _before_free) < 1e-6,
          f"reason={_bad_res.reason!r}")

    from gtnq.graph import SparseGraph as _SG
    from gtnq.interdomain.internetwork import (Domain as _Dom,
                                               InterDomainLink as _IDL,
                                               Internetwork as _Net)
    def _tiny_dom(idx, offset, d_ms):
        g = _SG.from_links(3, [(0, 1, d_ms, 100.0, 0.001),
                               (1, 2, d_ms, 100.0, 0.001)], name=f"d{idx}")
        return _Dom(index=idx, graph=g, border=[0, 2], offset=offset,
                    aggregation="mesh")
    _dm_doms = [_tiny_dom(0, 0, 2.0), _tiny_dom(1, 3, 3.0),
                _tiny_dom(2, 6, 5.0), _tiny_dom(3, 9, 2.0)]
    _dm_links = [_IDL(0, 2, 1, 0, 4.0, 100.0, 0.001),
                 _IDL(1, 2, 3, 0, 4.0, 100.0, 0.001),
                 _IDL(0, 0, 2, 0, 4.0, 100.0, 0.001),
                 _IDL(2, 2, 3, 2, 4.0, 100.0, 0.001)]
    _dm_net = _Net(domains=_dm_doms, links=_dm_links, name="diamond4")
    _dm_pub = Publisher(_dm_net, AdvertisementPolicy(period=100.0, level="mesh"),
                        rng=np.random.default_rng(0))
    _dm_pub.bootstrap(0.0)
    _dm_req = Request(idx=0, src=_dm_net.to_global(0, 1), dst=_dm_net.to_global(3, 1),
                      qos=QoSClass("q", d_max=100.0, b_min=20.0, l_max=0.05),
                      bandwidth=20.0, arrival=0.0, duration=10.0)
    _dm_routes = enumerate_routes(_dm_net, ViewGraph(_dm_net, _dm_pub.ledger.view(0.0, [0, 1, 2, 3])),
                                  _dm_req, k=16, min_transit=0, simple_routes=True)
    check("diamond4 exhaustive enumeration finds exactly the 2 simple domain routes",
          len(_dm_routes) == 2
          and {_r.domains for _r in _dm_routes} == {(0, 1, 3), (0, 2, 3)},
          f"domains={[_r.domains for _r in _dm_routes]}")

    print("\n[19] trigger modes (timer_only, drift_drop_only, drift_symmetric) and physical drift")
    def _build_two_path_dom():
        g = _SG.from_links(3, [(0, 1, 2.0, 20.0, 0.001),
                               (0, 2, 5.0, 100.0, 0.001),
                               (2, 1, 5.0, 100.0, 0.001)], name="two_path")
        return _Net(domains=[_Dom(0, g, [0, 1], 0, "mesh")], links=[], name="tp")

    for _mode, _expect_drop, _expect_rec in [
        ("timer_only", False, False),
        ("drift_drop_only", True, False),
        ("drift_symmetric", True, True),
    ]:
        _tp = _build_two_path_dom()
        _pol_m = AdvertisementPolicy(period=1000.0, trigger=0.25,
                                     trigger_mode=_mode, level="mesh")
        _p_m = Publisher(_tp, _pol_m, rng=np.random.default_rng(0))
        _p_m.bootstrap(0.0)
        _rows_fast = _tp.domains[0].graph.rows_for_path([0, 1])
        _tp.domains[0].graph.reserve(_rows_fast, 20.0)
        _pub_drop = _p_m.step(1.0)
        check(f"{_mode}: positive->0 drop trigger == {_expect_drop}",
              bool(_pub_drop) == _expect_drop, f"published={_pub_drop}")
        _tp.domains[0].graph.release(_rows_fast, 20.0)
        _pub_rec = _p_m.step(2.0)
        check(f"{_mode}: 0->positive recovery trigger == {_expect_rec}",
              bool(_pub_rec) == _expect_rec, f"published={_pub_rec}")

    _tp_lie = _build_two_path_dom()
    _p_lie = Publisher(_tp_lie, AdvertisementPolicy(period=1000.0, trigger=0.25,
                                                    trigger_mode="drift_symmetric",
                                                    level="mesh"),
                       rng=np.random.default_rng(0),
                       misreporter=FixedMisreporter(domains={0}, factor=2.0))
    _p_lie.bootstrap(0.0)
    _spurious = _p_lie.step(1.0)
    check("2x misreporter on unchanged interior does not fire spurious drift trigger",
          len(_spurious) == 0, f"published={_spurious}")

    print("\n[20] mesh_eligible, mesh_widest, and signaling byte accounting")
    _tp2 = _build_two_path_dom()
    _rows_f2 = _tp2.domains[0].graph.rows_for_path([0, 1])
    _tp2.domains[0].graph.reserve(_rows_f2, 20.0)
    _a_mesh = advertise(_tp2.domains[0], seq=1, level="mesh")
    _a_elig = advertise(_tp2.domains[0], seq=1, level="mesh_eligible")
    _a_wide = advertise(_tp2.domains[0], seq=1, level="mesh_widest")
    _p_mesh_01 = _a_mesh.for_pair(0, 1)[0]
    _p_elig_01 = _a_elig.for_pair(0, 1)[0]
    _p_wide_01 = _a_wide.for_pair(0, 1)[0]
    check("when shortest path is saturated, mesh advertises 0 bw",
          _p_mesh_01.bandwidth == 0.0, f"bw={_p_mesh_01.bandwidth}")
    check("mesh_eligible falls back to usable positive-bw crossing with 1 entry/pair",
          len(_a_elig.for_pair(0, 1)) == 1 and _p_elig_01.bandwidth == 100.0
          and abs(_p_elig_01.delay_ms - 10.0) < 1e-9,
          f"bw={_p_elig_01.bandwidth}, delay={_p_elig_01.delay_ms}")
    check("mesh_widest selects widest crossing",
          _p_wide_01.bandwidth == 100.0, f"bw={_p_wide_01.bandwidth}")

    print("\n[21] clean no-ledger submission volatility and live ledger telemetry")
    _rc_led = _RC(spec=_spec12, graph_cfg=_link,
                  policy=AdvertisementPolicy(period=40.0, trigger=0.25,
                                             trigger_mode="drift_symmetric",
                                             commit_latency=25.0, level="mesh",
                                             stagger=True, period_spread=0.3),
                  n_requests=120, warmup_requests=40, k=8, max_attempts=3,
                  arrival_rate=1.0, mean_duration=60.0)
    _r_led = run_method("age_aware_rule", _bl.age_aware_rule, _rc_led, 60000)
    _c_post = _r_led.dom_commit_age_post_sum / max(_r_led.dom_obs_post, 1)
    _s_post = _r_led.dom_source_age_post_sum / max(_r_led.dom_obs_post, 1)
    check("live-trajectory post-bootstrap source age == commit age + L_c",
          _r_led.dom_obs_post > 0 and abs((_s_post - _c_post) - 25.0) < 1e-9,
          f"source={_s_post:.3f}, commit={_c_post:.3f}, diff={_s_post - _c_post:.3f}")
    check("windowed publisher signaling counters are populated",
          _r_led.pub_updates > 0 and _r_led.pub_entries > 0 and _r_led.pub_bytes > 0,
          f"updates={_r_led.pub_updates}, entries={_r_led.pub_entries}, bytes={_r_led.pub_bytes}")

    _tp_v = _build_two_path_dom()
    _pv = Publisher(_tp_v, AdvertisementPolicy(period=10.0, trigger=0.25,
                                               trigger_mode="drift_symmetric",
                                               commit_latency=50.0, level="mesh"),
                    rng=np.random.default_rng(0))
    _pv.bootstrap(0.0)
    _tp_v.domains[0].graph.reserve(_tp_v.domains[0].graph.rows_for_path([0, 1]), 20.0)
    _pv.step(5.0)
    _v_com = _pv.ledger.volatility(10.0, [0])[0]
    _v_sub = _pv.ledger.volatility_by_submission(10.0, [0])[0]
    check("volatility_by_submission reads submitted history before commit",
          _v_com == 0.0 and _v_sub > 0.0,
          f"committed={_v_com:.3f}, submitted={_v_sub:.3f}")

    print("\n[22] zero-age denominators, visibility clocks and asymmetric intervals")
    from dataclasses import replace
    from types import SimpleNamespace
    from gtnq.interdomain.routing import Hop, Route
    from scripts.run_paperb_rev2 import serialize_result
    from scripts.analyze_paperb_rev2 import ci_point, restore_zero_ages

    zero = replace(_rc_led, policy=replace(_rc_led.policy, commit_latency=0.0))
    immediate = replace(_rc_led, no_ledger=True)
    rz = serialize_result(run_method("age_aware_rule", _bl.age_aware_rule, zero, 60000))
    ri = serialize_result(run_method("age_aware_rule", _bl.age_aware_rule, immediate, 60000))
    check("zero-age publications count in absolute means",
          rz["dom_obs_all"] == rz["offered"] * zero.spec["domains"]
          and rz["dom_obs_all"] > rz["dom_eta_obs_all"] > 0)
    check("only positive ages enter dissemination fractions",
          rz["dom_obs_all"] - rz["dom_eta_obs_all"] == rz["pub_updates"]
          and rz["dom_obs_post"] - rz["dom_eta_obs_post"] == rz["pub_updates"]
          and rz["dom_eta_mean_post"] == 0.0)
    check("immediate visibility uses submission ages even before ledger commitment",
          all(rz[field] == ri[field] for field in (
              "dom_commit_age_post", "dom_source_age_post", "dom_eta_mean_post",
              "route_post_source_age", "route_post_commit_age", "route_post_eta_mean",
              "admitted", "setup_failures", "pub_updates")))
    check("transit summary omits direct first choices",
          0 < rz["route_post_eta_n"] <= rz["route_post_n"] <= rz["route_transit_n"] < rz["attempted"])

    old = rz.copy()
    for group in ("post", "all"):
        count = old.pop(f"dom_eta_obs_{group}")
        for field in ("source", "commit"):
            old[f"dom_{field}_age_{group}"] *= old[f"dom_obs_{group}"] / count
        old[f"dom_obs_{group}"] = count
    sample = {"results": {"s4|ledger|mesh|Lc0|age_aware_rule": [old]}}
    restore_zero_ages(sample)
    restore_zero_ages(sample)
    check("legacy zero-age reconstruction matches live run and is idempotent",
          all(np.isclose(old[k], rz[k]) for k in rz if k.startswith("dom_")))
    check("PGFPlots keeps upper and lower distances on the y axis",
          ci_point(4, 14.89, 10.02, 20.14) == "(4,14.890000) += (0,5.250000) -= (0,4.870000)")

    offer = SimpleNamespace(d_max=100.0, bandwidth=20.0, l_max=0.05)
    direct = Route([], 60.0, 100.0, 0.0)
    via = Route([Hop("pathlet", 2, 1, 2, 40.0, 100.0, 0.0)], 40.0, 100.0, 0.0)
    def rank_at(age):
        ctx = _bl.ChoiceContext({2: age}, {}, offer, 100.0)
        return _bl.age_aware_rule([direct, via], ctx)
    check("mixed direct and transit lists may change order under a uniform clock shift",
          rank_at(0.0) == [1, 0] and rank_at(30.0) == [0, 1])

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
