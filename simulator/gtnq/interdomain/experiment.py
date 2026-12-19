from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..qos import QoSClass, Request
from . import baselines as bl
from . import install as inst
from .internetwork import build_internetwork
from .ledger import AdvertisementPolicy, Publisher
from .pathlet import advertise
from .trust import Reputation
from .routing import ViewGraph, enumerate_routes


@dataclass
class RunConfig:


    spec: dict
    graph_cfg: dict
    policy: AdvertisementPolicy
    n_requests: int = 400
    k: int = 8
    k_oracle: int = 64
    max_attempts: int = 3
    arrival_rate: float = 1.0
    mean_duration: float = 60.0
    bandwidth: float = 20.0
    d_max: float = 300.0
    b_min: float = 10.0
    l_max: float = 0.05
    min_transit: int = 1


    misreporter: object = None
    use_reputation: bool = True
    no_ledger: bool = False


@dataclass
class MethodResult:
    method: str
    seed: int
    offered: int = 0
    feasible: int = 0
    admitted: int = 0
    blocked: int = 0
    setup_failures: int = 0
    attempts_total: int = 0
    age_sum: float = 0.0
    age_n: int = 0
    optimism_sum: float = 0.0
    crankback_installs: int = 0
    through_liar: int = 0
    through_liar_failed: int = 0
    optimism_n: int = 0
    per_request: list = field(default_factory=list)

    attempted: int = 0


    infeasible: int = 0
    no_candidate: int = 0
    setup_exhausted: int = 0

    @property
    def blocking(self) -> float:

        return self.blocked / self.offered if self.offered else float("nan")

    @property
    def infeasible_share(self) -> float:

        return ((self.offered - self.feasible) / self.offered
                if self.offered else float("nan"))

    @property
    def setup_failure_rate(self) -> float:

        return (self.setup_failures / self.attempted
                if self.attempted else float("nan"))

    @property
    def declined_share(self) -> float:

        return (self.no_candidate / self.offered
                if self.offered else float("nan"))

    @property
    def setup_exhausted_share(self) -> float:

        return (self.setup_exhausted / self.offered
                if self.offered else float("nan"))

    @property
    def liar_failure_rate(self) -> float:

        return (self.through_liar_failed / self.through_liar
                if self.through_liar else float("nan"))

    @property
    def mean_attempts(self) -> float:
        return (self.attempts_total / self.attempted
                if self.attempted else float("nan"))

    @property
    def mean_age(self) -> float:
        return self.age_sum / self.age_n if self.age_n else 0.0

    @property
    def mean_optimism(self) -> float:

        return self.optimism_sum / self.optimism_n if self.optimism_n else 0.0


def make_requests(net, cfg: RunConfig, rng) -> list[Request]:

    qos = QoSClass(name="interdomain", d_max=cfg.d_max, b_min=cfg.b_min,
                   l_max=cfg.l_max)
    out = []
    t = 0.0
    nd = net.n_domains
    for i in range(cfg.n_requests):
        t += rng.exponential(1.0 / cfg.arrival_rate)
        a, b = rng.choice(nd, size=2, replace=False)
        src = net.to_global(int(a), int(rng.integers(net.domains[int(a)].n)))
        dst = net.to_global(int(b), int(rng.integers(net.domains[int(b)].n)))
        out.append(Request(idx=i, src=src, dst=dst, qos=qos,
                           bandwidth=cfg.bandwidth, arrival=t,
                           duration=float(rng.exponential(cfg.mean_duration))))
    return out


def run_method(name, chooser, cfg: RunConfig, seed: int,
               collect: bool = False) -> MethodResult:

    net = build_internetwork(cfg.spec, np.random.default_rng(seed),
                             cfg.graph_cfg)


    mis = copy.deepcopy(cfg.misreporter) if cfg.misreporter is not None else None
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(seed + 30_000),
                    misreporter=mis)
    pub.bootstrap(0.0)
    reputation = Reputation() if cfg.use_reputation else None
    requests = make_requests(net, cfg, np.random.default_rng(seed + 10_000))
    doms = [d.index for d in net.domains]
    choice_rng = np.random.default_rng(seed + 20_000)

    res = MethodResult(method=name, seed=seed)
    live: list[tuple[float, object]] = []

    for req in requests:
        now = req.arrival


        still = []
        for expiry, installed in live:
            if expiry <= now:
                if isinstance(installed, tuple) and installed[0] == "oracle":
                    installed[1]()
                else:
                    inst.release(net, installed)
            else:
                still.append((expiry, installed))
        live = still
        pub.step(now)


        truth, _emap = bl.fresh_oracle(net, req)
        res.offered += 1
        if not truth.feasible:


            res.blocked += 1
            res.infeasible += 1
            if collect:
                res.per_request.append((req.idx, False, False))
            continue
        res.feasible += 1

        if name == "fresh_oracle":


            undo = bl.reserve_true_path(net, truth.path, _emap, req.bandwidth)
            res.admitted += 1
            res.attempted += 1
            res.attempts_total += 1
            live.append((now + req.duration, ("oracle", undo)))
            if collect:
                res.per_request.append((req.idx, True, True))
            continue

        view = (pub.ledger.view_by_submission(now, doms) if cfg.no_ledger
                else pub.ledger.view(now, doms))


        k_eff = cfg.k_oracle if name == "stale_oracle" else cfg.k
        routes = enumerate_routes(net, ViewGraph(net, view), req, k=k_eff)
        if cfg.min_transit > 0:
            routes = [r for r in routes
                      if len(r.transit_domains) >= cfg.min_transit]
        if not routes:
            res.blocked += 1
            res.no_candidate += 1
            if collect:
                res.per_request.append((req.idx, True, False))
            continue

        ages = (pub.ledger.ages_by_submission(now, doms) if cfg.no_ledger
                else pub.ledger.ages(now, doms))
        ctx = bl.ChoiceContext(ages=ages, volatility=pub.ledger.volatility(now, doms),
                               request=req, now=now, reputation=reputation)
        if name == "random_candidate":
            order = bl.random_candidate(routes, ctx, rng=choice_rng)
        elif name == "stale_oracle":
            order = bl.advertised_shortest(routes, ctx)
        else:
            order = chooser(routes, ctx)
        ordered = [routes[i] for i in order]

        res.age_sum += ctx.route_age(ordered[0])
        res.age_n += 1

        res.attempted += 1
        attempts_allowed = (len(ordered) if name == "stale_oracle"
                            else cfg.max_attempts)


        if mis is not None:
            for r_try in ordered[:attempts_allowed]:
                for d_idx in r_try.transit_domains:
                    mis.observe_attempt(d_idx, now)
        if reputation is not None:
            for d_idx in ordered[0].transit_domains:
                reputation.record_attempt([d_idx])
        out = inst.serve(net, ordered, req, max_attempts=attempts_allowed)
        if reputation is not None:
            for failed_domain, _reason in out.failures:
                reputation.record_failure(failed_domain)
        res.attempts_total += out.attempts

        if cfg.misreporter is not None:
            liars = set(getattr(cfg.misreporter, "domains", ()) or ())
            if liars & set(ordered[0].transit_domains):
                res.through_liar += 1
                if out.first_attempt_failed:
                    res.through_liar_failed += 1
        if out.first_attempt_failed:
            res.setup_failures += 1
        if out.admitted:
            res.admitted += 1
            if out.chosen_index > 0:
                res.crankback_installs += 1
            live.append((now + req.duration, out.installed))


            res.optimism_sum += (out.installed.true_delay
                                 - out.chosen_route.advertised_delay)
            res.optimism_n += 1
        else:
            res.blocked += 1
            res.setup_exhausted += 1
        if collect:
            res.per_request.append((req.idx, True, bool(out.admitted)))

    return res


def run_all(cfg: RunConfig, methods, seeds, collect: bool = False):

    out = {}
    for name in methods:
        chooser = bl.CHOOSERS.get(name)
        if chooser is None and name not in ("random_candidate", "fresh_oracle",
                                            "stale_oracle"):
            raise KeyError(f"unknown method {name!r}")
        out[name] = [run_method(name, chooser, cfg, s, collect=collect)
                     for s in seeds]
    return out
