from __future__ import annotations

from dataclasses import dataclass, field

from .. import oracle as oracle_mod
from ..graph import A_BW_FREE, A_DELAY, A_LOSS
from ..qos import loss_to_cost

INSTALLER_MODES = ("per_domain_promise", "advertised_path", "end_to_end")

FAILURE_KINDS = ("delay_promise", "bandwidth", "link_bandwidth", "loss",
                 "e2e_delay", "endpoint", "other")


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
    cause: str | None = None


def _realise_pathlet(net, hop, b_min: float, delay_bound: float | None = None):
    d = net.domains[hop.domain]
    _, u = net.to_local(hop.u_global)
    _, v = net.to_local(hop.v_global)
    if u == v:
        return [], 0.0, 0.0, float("inf")
    adj = d.graph.adjacency(residual=True)
    bound = hop.delay_ms + 1e-9 if delay_bound is None else delay_bound
    res = oracle_mod.solve(adj, u, v, bound, b_min, 1.0 - 1e-12)
    if not res.feasible or res.path is None:
        return None
    rows = d.graph.rows_for_path(res.path)
    return _segment(d.graph, rows)


def _segment(graph, rows):
    d = graph
    rows = list(rows)
    keep = 1.0
    for r in rows:
        keep *= (1.0 - float(d.edge_attr[r, A_LOSS]))
    return (rows, float(d.edge_attr[rows, A_DELAY].sum()),
            loss_to_cost(1.0 - keep),
            float(d.edge_attr[rows, A_BW_FREE].min()))


def _pathlet_cause(net, hop, need: float) -> str:
    if hop.kind in ("ingress", "egress"):
        return "endpoint"
    d = net.domains[hop.domain]
    _, u = net.to_local(hop.u_global)
    _, v = net.to_local(hop.v_global)
    res = oracle_mod.solve(d.graph.adjacency(residual=True), u, v, float("inf"),
                           need, 1.0 - 1e-12)
    return "delay_promise" if (res.feasible and res.path is not None) else "bandwidth"


def _advertised_crossing(net, hop, need: float, crossing):
    _, u = net.to_local(hop.u_global)
    _, v = net.to_local(hop.v_global)
    if u == v:
        return [], 0.0, 0.0, float("inf")
    rows = crossing(hop.domain, hop.seq, u, v, hop.variant)
    if rows is None:
        raise LookupError(f"domain {hop.domain} has no record of seq {hop.seq} "
                          f"crossing ({u}, {v}, {hop.variant})")
    g = net.domains[hop.domain].graph
    if float(g.edge_attr[list(rows), A_BW_FREE].min()) < need - 1e-9:
        return None
    return _segment(g, rows)


def attempt(net, route, request, mode: str = "per_domain_promise",
            crossing=None) -> SetupResult:
    if mode not in INSTALLER_MODES:
        raise ValueError(f"unknown installer mode {mode!r}")
    if mode == "advertised_path" and crossing is None:
        raise ValueError("advertised_path mode needs the publishers' records")
    b = float(request.bandwidth if request.bandwidth > 0 else request.b_min)
    b_min = float(request.b_min)
    need = max(b, b_min)

    inst = Installed(route=route)
    delay = cost = 0.0
    bottleneck = float("inf")
    used_links: set[int] = set()
    used_domains: set[int] = set()

    def unwind():
        for dom, rows, amount in inst.reservations:
            net.domains[dom].graph.release(rows, amount)
        for k, amount in inst.link_reservations:
            net.links[k].free += amount

    for hop in route.hops:
        if hop.kind == "interdomain":
            if hop.link_index in used_links:
                unwind()
                return SetupResult(False, None, hop.domain, "duplicate_link",
                                   f"duplicate inter-domain link {hop.link_index}",
                                   cause="other")
            link = net.links[hop.link_index]
            if link.free < need - 1e-9:
                unwind()
                return SetupResult(False, None, hop.domain, hop.kind,
                                   f"inter-domain link {hop.link_index} has "
                                   f"{link.free:.1f} < {need:.1f}",
                                   cause="link_bandwidth")
            link.free -= need
            used_links.add(hop.link_index)
            inst.link_reservations.append((hop.link_index, need))
            delay += hop.delay_ms
            cost += loss_to_cost(hop.loss)
            bottleneck = min(bottleneck, link.free + need)
            continue

        if hop.domain in used_domains:
            unwind()
            return SetupResult(False, None, hop.domain, "duplicate_domain",
                               f"duplicate reservation inside domain {hop.domain}",
                               cause="other")
        if hop.kind != "pathlet" or mode == "per_domain_promise":
            got = _realise_pathlet(net, hop, need)
        elif mode == "advertised_path":
            got = _advertised_crossing(net, hop, need, crossing)
        else:
            got = _realise_pathlet(net, hop, need, delay_bound=float("inf"))
        if got is None:
            if hop.kind != "pathlet":
                cause = "endpoint"
            elif mode == "per_domain_promise":
                cause = _pathlet_cause(net, hop, need)
            else:
                cause = "bandwidth"
            unwind()
            return SetupResult(False, None, hop.domain, hop.kind,
                               f"domain {hop.domain} cannot honour its "
                               f"{hop.kind} within {hop.delay_ms:.2f} ms at "
                               f"{need:.1f} units", cause=cause)
        rows, seg_delay, seg_cost, seg_bw = got
        used_domains.add(hop.domain)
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
                           f"delay {delay:.2f} ms, loss cost {cost:.5f}",
                           cause=("e2e_delay" if delay > float(request.d_max) + 1e-9
                                  else "loss"))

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
    causes: list[str] = field(default_factory=list)
    declined: bool = False
    chosen_index: int = -1
    chosen_route: object = None


def serve(net, routes, request, max_attempts: int = 4,
          mode: str = "per_domain_promise", crossing=None) -> Outcome:
    if not routes:
        return Outcome(admitted=False, attempts=0, declined=True)
    out = Outcome(admitted=False)
    for i, route in enumerate(routes[:max_attempts]):
        out.attempts += 1
        res = attempt(net, route, request, mode=mode, crossing=crossing)
        if res.ok:
            out.admitted = True
            out.installed = res.installed
            out.chosen_index = i
            out.chosen_route = route
            return out
        out.failures.append((res.failed_domain, res.reason))
        out.causes.append(res.cause or "other")
        if i == 0:
            out.first_attempt_failed = True
    return out
