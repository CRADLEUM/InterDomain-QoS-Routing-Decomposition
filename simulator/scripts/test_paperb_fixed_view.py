from itertools import combinations, permutations
from math import prod
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtnq.interdomain.routing import Hop, enumerate_routes

SEED = 681
TRIALS = 5000
CAPS = (1, 3, 8)


def toy_view(rng):
    n = rng.choice((3, 4, 5))
    limit = rng.randint(2, n)
    dst = 10 * (n - 1)
    groups = [[0]] + [[10 * i + j for j in range(3)] for i in range(1, n - 1)] + [[dst]]
    adj = {v: [] for borders in groups for v in borders}

    def add(kind, u, v, link=-1, variant=0):
        hop = Hop(kind, u // 10, u, v, rng.choice((1., 2., 3., 7.)),
                  rng.choice((0., 20., 40., 80.)), rng.choice((0., .002, .005, .01)),
                  link_index=link, variant=variant)
        adj[u].append(hop)
        return hop

    for group in groups[1:-1]:
        for u, v in permutations(group, 2):
            for variant in range(rng.randint(0, 3)):
                add("pathlet", u, v, variant=variant)
    link = 0
    for a, b in combinations(groups, 2):
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            u, v = rng.choice(a), rng.choice(b)
            e = add("interdomain", u, v, link)
            adj[v].append(Hop(e.kind, v // 10, v, u, e.delay_ms, e.bandwidth,
                              e.loss, link_index=link))
            link += 1

    net = SimpleNamespace(
        domains=[SimpleNamespace(border=[v % 10 for v in group]) for group in groups],
        to_local=lambda v: divmod(v, 10),
        to_global=lambda domain, local: 10 * domain + local,
    )
    request = SimpleNamespace(src=0, dst=dst, b_min=20.,
                              d_max=rng.choice((2., 6., 10., 15., 27.)),
                              l_max=rng.choice((.001, .004, .015, .035)))
    return net, adj, request, limit


def feasible_routes(adj, request, limit):
    def visit(node, domains, path):
        if node == request.dst:
            if (min(h.bandwidth for h in path) >= request.b_min
                    and sum(h.delay_ms for h in path) <= request.d_max
                    and 1 - prod(1 - h.loss for h in path) <= request.l_max + 1e-12):
                yield path
            return
        for hop in adj[node]:
            nxt = hop.v_global
            if hop.kind == "pathlet":
                if path and path[-1].kind == "interdomain":
                    yield from visit(nxt, domains, path + (hop,))
            elif len(domains) < limit and nxt // 10 not in domains:
                yield from visit(nxt, domains | {nxt // 10}, path + (hop,))

    return set(visit(request.src, {request.src // 10}, ()))


def test_fixed_view():
    rng = random.Random(SEED)
    feasible = checks = 0
    for trial in range(TRIALS):
        net, adj, request, limit = toy_view(rng)
        view = SimpleNamespace(neighbours=adj.__getitem__)
        expected = feasible_routes(adj, request, limit)
        feasible += bool(expected)
        for cap in CAPS:
            for aware in (False, True):
                got = enumerate_routes(net, view, request, k=cap, max_domains=limit,
                                       min_transit=0, simple_routes=True,
                                       bandwidth_dominance=aware)
                if (bool(got) != bool(expected) or len(got) > cap
                        or any(tuple(r.hops[1:-1]) not in expected for r in got)):
                    raise AssertionError(
                        f"seed={SEED} trial={trial} H={limit} M={cap} aware={aware} "
                        f"reference={len(expected)} returned={len(got)}"
                    )
                checks += 1
    if feasible in (0, TRIALS):
        raise AssertionError("Expected both feasible and infeasible views")
    print(f"Seed {SEED}: {feasible} of {TRIALS} fixed views feasible. "
          f"All {checks} comparisons passed for 2D and 3D at M={CAPS}.")


if __name__ == "__main__":
    test_fixed_view()
