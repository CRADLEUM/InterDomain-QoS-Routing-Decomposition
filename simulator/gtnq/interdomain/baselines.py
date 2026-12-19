from __future__ import annotations

import math

from .. import oracle as oracle_mod
from ..graph import A_BW_FREE, A_DELAY, A_LOSS
from ..qos import loss_to_cost


class ChoiceContext:


    __slots__ = ("ages", "volatility", "request", "now", "reputation")

    def __init__(self, ages, volatility, request, now, reputation=None):
        self.ages = ages
        self.volatility = volatility
        self.request = request
        self.now = now


        self.reputation = reputation

    def route_age(self, route) -> float:

        return route.max_age(self.ages)

    def route_volatility(self, route) -> float:
        vols = [self.volatility.get(d, 0.0) for d in route.transit_domains]
        return max(vols) if vols else 0.0


def advertised_shortest(routes, ctx):

    return sorted(range(len(routes)), key=lambda i: routes[i].advertised_delay)


def yen_filter(routes, ctx):

    return advertised_shortest(routes, ctx)


def max_advertised_margin(routes, ctx):

    req = ctx.request
    return sorted(range(len(routes)),
                  key=lambda i: -_margin(routes[i], req))


def age_discounted_widest(routes, ctx, half_life: float = 30.0):

    def key(i):
        r = routes[i]
        a = ctx.route_age(r)
        discount = 0.5 ** (a / half_life) if half_life > 0 else 1.0
        return -(r.advertised_bandwidth * discount)
    return sorted(range(len(routes)), key=key)


def age_aware_rule(routes, ctx, half_life: float = 30.0,
                   vol_weight: float = 1.0):

    req = ctx.request

    def key(i):
        r = routes[i]
        m = _margin(r, req)
        a = ctx.route_age(r)
        v = ctx.route_volatility(r)
        trust = (0.5 ** (a / half_life)) if half_life > 0 else 1.0
        trust /= (1.0 + vol_weight * v)
        return -(m * trust)
    return sorted(range(len(routes)), key=key)


def reputation_rule(routes, ctx, half_life: float = 30.0,
                    vol_weight: float = 1.0, rep_weight: float = 4.0):

    req = ctx.request
    rep = ctx.reputation

    def key(i):
        r = routes[i]
        m = _margin(r, req)
        a = ctx.route_age(r)
        v = ctx.route_volatility(r)
        trust = (0.5 ** (a / half_life)) if half_life > 0 else 1.0
        trust /= (1.0 + vol_weight * v)
        if rep is not None:
            trust /= (1.0 + rep_weight * rep.route_penalty(r))
        return -(m * trust)
    return sorted(range(len(routes)), key=key)


def fewest_domains(routes, ctx):

    return sorted(range(len(routes)),
                  key=lambda i: (len(routes[i].transit_domains),
                                 routes[i].advertised_delay))


def random_candidate(routes, ctx, rng=None):

    idx = list(range(len(routes)))
    if rng is not None:
        rng.shuffle(idx)
    return idx


def _margin(route, req) -> float:

    d_slack = ((req.d_max - route.advertised_delay) / req.d_max
               if req.d_max > 0 else 0.0)
    b_slack = ((route.advertised_bandwidth - req.bandwidth) / req.bandwidth
               if req.bandwidth > 0 else 0.0)
    c_max = loss_to_cost(req.l_max)
    c_slack = ((c_max - route.advertised_loss_cost) / c_max
               if c_max > 0 else 0.0)
    return min(d_slack, b_slack, c_slack)


CHOOSERS = {
    "advertised_shortest": advertised_shortest,
    "yen_filter": yen_filter,
    "max_advertised_margin": max_advertised_margin,
    "age_discounted_widest": age_discounted_widest,
    "age_aware_rule": age_aware_rule,
    "reputation_rule": reputation_rule,
    "fewest_domains": fewest_domains,
}


def true_global_adjacency(net):

    adj = [[] for _ in range(net.n_nodes)]
    edge_map = {}
    for d in net.domains:
        g = d.graph
        ei, ea = g.edge_index, g.edge_attr
        for j in range(g.num_edges):
            u = net.to_global(d.index, int(ei[0, j]))
            v = net.to_global(d.index, int(ei[1, j]))
            adj[u].append((v, float(ea[j, A_DELAY]), float(ea[j, A_BW_FREE]),
                           float(ea[j, A_LOSS]), j))
            edge_map[(u, v)] = ("interior", d.index, j)
    for li, link in enumerate(net.links):
        a = net.to_global(link.a_domain, link.a_node)
        b = net.to_global(link.b_domain, link.b_node)
        for (u, v) in ((a, b), (b, a)):
            adj[u].append((v, link.delay_ms, link.free, link.loss, -1))
            edge_map[(u, v)] = ("link", li)
    return adj, edge_map


def fresh_oracle(net, req):

    adj, edge_map = true_global_adjacency(net)


    res = oracle_mod.solve(adj, req.src, req.dst, req.d_max, req.b_min,
                           req.l_max)
    return res, edge_map


def reserve_true_path(net, path, edge_map, amount):

    done = []
    for u, v in zip(path, path[1:]):
        kind = edge_map.get((u, v))
        if kind is None:
            raise KeyError(f"no edge {u}->{v} in the true graph")
        if kind[0] == "interior":
            _, dom, row = kind
            net.domains[dom].graph.reserve([row], amount)
            done.append(("interior", dom, row))
        else:
            _, li = kind
            net.links[li].free -= amount
            done.append(("link", li))

    def undo():
        for entry in done:
            if entry[0] == "interior":
                net.domains[entry[1]].graph.release([entry[2]], amount)
            else:
                net.links[entry[1]].free += amount
    return undo
