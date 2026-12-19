from __future__ import annotations

from dataclasses import dataclass, field

from .. import oracle as oracle_mod
from ..graph import A_BW_FREE, A_DELAY, A_LOSS
from ..qos import loss_to_cost


@dataclass
class Installed:


    route: object
    reservations: list[tuple[int, list[int], float]] = field(default_factory=list)
    link_reservations: list[tuple[int, float]] = field(default_factory=list)
    true_delay: float = 0.0
    true_loss_cost: float = 0.0
    true_bottleneck: float = 0.0


@dataclass
class SetupResult:


    ok: bool
    installed: Installed | None = None
    failed_domain: int | None = None
    failed_kind: str | None = None
    reason: str = ""


def _realise_pathlet(net, hop, b_min: float):

    d = net.domains[hop.domain]
    _, u = net.to_local(hop.u_global)
    _, v = net.to_local(hop.v_global)
    if u == v:
        return [], 0.0, 0.0, float("inf")
    adj = d.graph.adjacency(residual=True)


    res = oracle_mod.solve(adj, u, v, hop.delay_ms + 1e-9, b_min, 1.0 - 1e-12)
    if not res.feasible or res.path is None:
        return None
    rows = d.graph.rows_for_path(res.path)
    keep = 1.0
    for r in rows:
        keep *= (1.0 - float(d.graph.edge_attr[r, A_LOSS]))
    return (rows, float(d.graph.edge_attr[rows, A_DELAY].sum()),
            loss_to_cost(1.0 - keep),
            float(d.graph.edge_attr[rows, A_BW_FREE].min()))


def attempt(net, route, request) -> SetupResult:

    b = float(request.bandwidth if request.bandwidth > 0 else request.b_min)
    b_min = float(request.b_min)
    need = max(b, b_min)

    inst = Installed(route=route)
    delay = cost = 0.0
    bottleneck = float("inf")

    def unwind():
        for dom, rows, amount in inst.reservations:
            net.domains[dom].graph.release(rows, amount)
        for k, amount in inst.link_reservations:
            net.links[k].free += amount

    for hop in route.hops:
        if hop.kind == "interdomain":
            link = net.links[hop.link_index]
            if link.free < need - 1e-9:
                unwind()
                return SetupResult(False, None, hop.domain, hop.kind,
                                   f"inter-domain link {hop.link_index} has "
                                   f"{link.free:.1f} < {need:.1f}")
            link.free -= need
            inst.link_reservations.append((hop.link_index, need))
            delay += hop.delay_ms
            cost += loss_to_cost(hop.loss)
            bottleneck = min(bottleneck, link.free + need)
            continue

        got = _realise_pathlet(net, hop, need)
        if got is None:
            unwind()
            return SetupResult(False, None, hop.domain, hop.kind,
                               f"domain {hop.domain} cannot honour its "
                               f"{hop.kind} within {hop.delay_ms:.2f} ms at "
                               f"{need:.1f} units")
        rows, seg_delay, seg_cost, seg_bw = got
        if rows:
            net.domains[hop.domain].graph.reserve(rows, need)
            inst.reservations.append((hop.domain, rows, need))
        delay += seg_delay
        cost += seg_cost
        bottleneck = min(bottleneck, seg_bw)


    if (delay > float(request.d_max) + 1e-9
            or cost > loss_to_cost(float(request.l_max)) + 1e-12):
        unwind()
        return SetupResult(False, None, None, "qos",
                           f"installed route violates its class on true state: "
                           f"delay {delay:.2f} ms, loss cost {cost:.5f}")

    inst.true_delay = delay
    inst.true_loss_cost = cost
    inst.true_bottleneck = bottleneck
    return SetupResult(True, inst)


def release(net, inst: Installed) -> None:

    for dom, rows, amount in inst.reservations:
        net.domains[dom].graph.release(rows, amount)
    for k, amount in inst.link_reservations:
        net.links[k].free += amount


@dataclass
class Outcome:


    admitted: bool
    attempts: int = 0
    first_attempt_failed: bool = False
    installed: Installed | None = None
    failures: list[tuple[int | None, str]] = field(default_factory=list)
    declined: bool = False
    chosen_index: int = -1
    chosen_route: object = None


def serve(net, routes, request, max_attempts: int = 4) -> Outcome:

    if not routes:
        return Outcome(admitted=False, attempts=0, declined=True)
    out = Outcome(admitted=False)
    for i, route in enumerate(routes[:max_attempts]):
        out.attempts += 1
        res = attempt(net, route, request)
        if res.ok:
            out.admitted = True
            out.installed = res.installed
            out.chosen_index = i
            out.chosen_route = route
            return out
        out.failures.append((res.failed_domain, res.reason))
        if i == 0:
            out.first_attempt_failed = True
    return out
