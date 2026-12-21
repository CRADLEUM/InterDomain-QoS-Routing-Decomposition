from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from ..qos import QoSClass, Request
from . import baselines as bl
from . import install as inst
from .internetwork import build_internetwork
from .ledger import AdvertisementPolicy, Publisher, _Record
from .pathlet import advertise
from .trust import Reputation
from .routing import ViewGraph, enumerate_routes


@dataclass
class RunConfig:

    spec: dict
    graph_cfg: dict
    policy: AdvertisementPolicy
    n_requests: int = 400
    warmup_requests: int = 0
    k: int = 8
    k_oracle: int = 64
    max_attempts: int = 3
    arrival_rate: float = 1.0
    mean_duration: float = 60.0
    bandwidth: float = 20.0
    demand_choices: tuple[float, ...] | None = None
    demand_range: tuple[float, float] | None = None
    d_max: float = 300.0
    b_min: float = 10.0
    l_max: float = 0.05
    min_transit: int = 0
    simple_routes: bool = True
    decouple_oracle: bool = True
    misreporter: object = None
    use_reputation: bool = True
    no_ledger: bool = False
    bandwidth_dominance: bool = False
    installer: str = "per_domain_promise"
    fresh_view: bool = False
    max_domains: int = 6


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
    route_source_age_sum: float = 0.0
    route_transit_n: int = 0
    route_eta_sum: float = 0.0
    route_eta_n: int = 0
    route_post_commit_age_sum: float = 0.0
    route_post_source_age_sum: float = 0.0
    route_post_eta_sum: float = 0.0
    route_post_eta_n: int = 0
    route_post_n: int = 0
    dom_obs_all: int = 0
    dom_commit_age_all_sum: float = 0.0
    dom_source_age_all_sum: float = 0.0
    dom_eta_all_sum: float = 0.0
    dom_eta_obs_all: int = 0
    dom_obs_post: int = 0
    dom_commit_age_post_sum: float = 0.0
    dom_source_age_post_sum: float = 0.0
    dom_eta_post_sum: float = 0.0
    dom_eta_obs_post: int = 0
    dom_obs_bootstrap: int = 0
    optimism_sum: float = 0.0
    crankback_installs: int = 0
    through_liar: int = 0
    through_liar_failed: int = 0
    optimism_n: int = 0
    post_install_violations: int = 0
    per_request: list = field(default_factory=list)

    attempted: int = 0
    infeasible: int = 0
    no_candidate: int = 0
    declined_voluntary: int = 0
    setup_exhausted: int = 0

    feasible_no_candidate: int = 0
    feasible_declined: int = 0
    feasible_exhausted: int = 0
    infeasible_no_candidate: int = 0
    infeasible_declined: int = 0
    infeasible_exhausted: int = 0
    adjacent_offered: int = 0
    adjacent_blocked: int = 0
    nonadjacent_offered: int = 0
    nonadjacent_blocked: int = 0
    pub_updates: int = 0
    pub_trigger_updates: int = 0
    pub_period_updates: int = 0
    pub_entries: int = 0
    pub_bytes: int = 0
    enum_time_s: float = 0.0
    rank_time_s: float = 0.0
    decision_count: int = 0
    first_fail_kinds: dict = field(default_factory=dict)
    all_fail_kinds: dict = field(default_factory=dict)
    fresh_view_time_s: float = 0.0
    cand_len_hist: dict = field(default_factory=dict)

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
    def first_failure_per_offer(self) -> float:
        return (self.setup_failures / self.offered
                if self.offered else float("nan"))

    @property
    def attempted_share(self) -> float:
        return self.attempted / self.offered if self.offered else float("nan")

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
    def attempts_per_offer(self) -> float:
        return (self.attempts_total / self.offered
                if self.offered else float("nan"))

    @property
    def attempts_per_admitted(self) -> float:
        return (self.attempts_total / self.admitted
                if self.admitted else float("nan"))

    @property
    def mean_age(self) -> float:
        return self.age_sum / self.age_n if self.age_n else 0.0

    @property
    def mean_optimism(self) -> float:
        return self.optimism_sum / self.optimism_n if self.optimism_n else 0.0


def _clock_values(now, rec, no_ledger):
    visible = rec.submitted if no_ledger else rec.committed
    ts = float(now) - rec.submitted
    tc = float(now) - visible
    if ts < 0.0 or tc < 0.0 or visible < rec.submitted:
        raise ValueError("noncausal clock for visible advertisement")
    return tc, ts, (visible - rec.submitted) / ts if ts > 0.0 else None


def make_requests(net, cfg: RunConfig, rng) -> list[Request]:
    out = []
    t = 0.0
    nd = net.n_domains
    for i in range(cfg.n_requests):
        t += rng.exponential(1.0 / cfg.arrival_rate)
        a, b = rng.choice(nd, size=2, replace=False)
        src = net.to_global(int(a), int(rng.integers(net.domains[int(a)].n)))
        dst = net.to_global(int(b), int(rng.integers(net.domains[int(b)].n)))
        if cfg.demand_choices is not None:
            bw = float(cfg.demand_choices[int(rng.integers(len(cfg.demand_choices)))])
        elif cfg.demand_range is not None:
            bw = float(rng.uniform(cfg.demand_range[0], cfg.demand_range[1]))
        else:
            bw = float(cfg.bandwidth)
        qos = QoSClass(name="interdomain", d_max=cfg.d_max,
                       b_min=min(cfg.b_min, bw), l_max=cfg.l_max)
        out.append(Request(idx=i, src=src, dst=dst, qos=qos,
                           bandwidth=bw, arrival=t,
                           duration=float(rng.exponential(cfg.mean_duration))))
    return out


def run_method(name, chooser, cfg: RunConfig, seed: int,
               collect: bool = False) -> MethodResult:
    if cfg.installer not in inst.INSTALLER_MODES:
        raise ValueError(f"unknown installer {cfg.installer!r}")
    if cfg.fresh_view and (cfg.no_ledger or cfg.installer == "advertised_path"
                           or cfg.misreporter is not None):
        raise ValueError("fresh_view is defined for the honest ledger with the "
                         "per_domain_promise or end_to_end installer only")
    net = build_internetwork(cfg.spec, np.random.default_rng(seed),
                             cfg.graph_cfg)
    dom_adj = net.domain_graph()
    mis = copy.deepcopy(cfg.misreporter) if cfg.misreporter is not None else None
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(seed + 30_000),
                    misreporter=mis)
    pub.bootstrap(0.0)
    if cfg.warmup_requests > 0:
        pub._in_window = False
    reputation = Reputation() if cfg.use_reputation else None
    requests = make_requests(net, cfg, np.random.default_rng(seed + 10_000))
    doms = [d.index for d in net.domains]
    choice_rng = np.random.default_rng(seed + 20_000)

    res = MethodResult(method=name, seed=seed)
    live: list[tuple[float, object]] = []
    window_started = (cfg.warmup_requests <= 0)

    for req in requests:
        scored = (req.idx >= cfg.warmup_requests)
        if scored and not window_started:
            pub.start_window()
            window_started = True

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

        s_dom, _ = net.to_local(req.src)
        t_dom, _ = net.to_local(req.dst)
        is_adjacent = (t_dom in dom_adj.get(s_dom, ()))

        truth, _emap = bl.fresh_oracle(net, req)
        is_true_feasible = bool(truth.feasible)

        if scored:
            res.offered += 1
            if is_adjacent:
                res.adjacent_offered += 1
            else:
                res.nonadjacent_offered += 1
            if is_true_feasible:
                res.feasible += 1
            else:
                res.infeasible += 1

        if name == "fresh_oracle":
            if not is_true_feasible:
                if scored:
                    res.blocked += 1
                    res.no_candidate += 1
                    res.infeasible_no_candidate += 1
                    if is_adjacent:
                        res.adjacent_blocked += 1
                    else:
                        res.nonadjacent_blocked += 1
                    if collect:
                        res.per_request.append((req.idx, False, False))
                continue
            undo = bl.reserve_true_path(net, truth.path, _emap, req.bandwidth)
            live.append((now + req.duration, ("oracle", undo)))
            if scored:
                res.admitted += 1
                res.attempted += 1
                res.attempts_total += 1
                if collect:
                    res.per_request.append((req.idx, True, True))
            continue

        if (not cfg.decouple_oracle) and (not is_true_feasible):
            if scored:
                res.blocked += 1
                if is_adjacent:
                    res.adjacent_blocked += 1
                else:
                    res.nonadjacent_blocked += 1
                if collect:
                    res.per_request.append((req.idx, False, False))
            continue

        view = (pub.ledger.view_by_submission(now, doms) if cfg.no_ledger
                else pub.ledger.view(now, doms))
        if cfg.fresh_view:
            tf = time.perf_counter()
            view = {d.index: _Record(domain=d.index, seq=-1, submitted=float(now),
                                     committed=float(now),
                                     adv=pub._advertise(d, seq=-1))
                    for d in net.domains}
            if scored:
                res.fresh_view_time_s += time.perf_counter() - tf

        if scored:
            for d_i in doms:
                rec = view.get(d_i)
                if rec is None:
                    continue
                tc, ts, eta = _clock_values(now, rec, cfg.no_ledger)
                res.dom_obs_all += 1
                res.dom_commit_age_all_sum += tc
                res.dom_source_age_all_sum += ts
                if eta is not None:
                    res.dom_eta_all_sum += eta
                    res.dom_eta_obs_all += 1
                if rec.submitted > 0.0:
                    res.dom_obs_post += 1
                    res.dom_commit_age_post_sum += tc
                    res.dom_source_age_post_sum += ts
                    if eta is not None:
                        res.dom_eta_post_sum += eta
                        res.dom_eta_obs_post += 1
                else:
                    res.dom_obs_bootstrap += 1

        k_eff = cfg.k_oracle if name == "stale_oracle" else cfg.k
        t0 = time.perf_counter()
        vg = ViewGraph(net, view)
        routes = enumerate_routes(net, vg, req, k=k_eff,
                                  max_domains=cfg.max_domains,
                                  min_transit=cfg.min_transit,
                                  simple_routes=cfg.simple_routes,
                                  bandwidth_dominance=cfg.bandwidth_dominance)
        t1 = time.perf_counter()
        if scored:
            res.enum_time_s += (t1 - t0)
            res.cand_len_hist[len(routes)] = res.cand_len_hist.get(len(routes), 0) + 1

        if not routes:
            if scored:
                res.blocked += 1
                res.no_candidate += 1
                if is_true_feasible:
                    res.feasible_no_candidate += 1
                else:
                    res.infeasible_no_candidate += 1
                if is_adjacent:
                    res.adjacent_blocked += 1
                else:
                    res.nonadjacent_blocked += 1
                if collect:
                    res.per_request.append((req.idx, is_true_feasible, False))
            continue

        ages = (pub.ledger.ages_by_submission(now, doms) if cfg.no_ledger
                else pub.ledger.ages(now, doms))
        if cfg.fresh_view:
            ages = {d: 0.0 for d in doms}
        vol = (pub.ledger.volatility_by_submission(now, doms) if cfg.no_ledger
               else pub.ledger.volatility(now, doms))
        ctx = bl.ChoiceContext(ages=ages, volatility=vol,
                               request=req, now=now, reputation=reputation)
        t2 = time.perf_counter()
        if name == "random_candidate":
            order = bl.random_candidate(routes, ctx, rng=choice_rng)
        elif name == "stale_oracle":
            order = bl.advertised_shortest(routes, ctx)
        else:
            order = chooser(routes, ctx)
        t3 = time.perf_counter()
        if scored:
            res.rank_time_s += (t3 - t2)
            res.decision_count += 1

        if not order:
            if scored:
                res.blocked += 1
                res.declined_voluntary += 1
                if is_true_feasible:
                    res.feasible_declined += 1
                else:
                    res.infeasible_declined += 1
                if is_adjacent:
                    res.adjacent_blocked += 1
                else:
                    res.nonadjacent_blocked += 1
                if collect:
                    res.per_request.append((req.idx, is_true_feasible, False))
            continue

        ordered = [routes[i] for i in order]

        if scored:
            r0 = ordered[0]
            res.age_sum += ctx.route_age(r0)
            res.age_n += 1
            td = r0.transit_domains
            if td:
                r_recs = [view[d_i] for d_i in td if d_i in view]
                if r_recs:
                    r_src_ages = [float(now) - rec.submitted for rec in r_recs]
                    worst_rec = r_recs[int(np.argmax(r_src_ages))]
                    w_tc, w_ts, w_eta = _clock_values(now, worst_rec, cfg.no_ledger)
                    res.route_source_age_sum += w_ts
                    res.route_transit_n += 1
                    if w_eta is not None:
                        res.route_eta_sum += w_eta
                        res.route_eta_n += 1
                    if worst_rec.submitted > 0.0:
                        res.route_post_commit_age_sum += w_tc
                        res.route_post_source_age_sum += w_ts
                        if w_eta is not None:
                            res.route_post_eta_sum += w_eta
                            res.route_post_eta_n += 1
                        res.route_post_n += 1

        attempts_allowed = (len(ordered) if name == "stale_oracle"
                            else cfg.max_attempts)
        if mis is not None:
            for r_try in ordered[:attempts_allowed]:
                for d_idx in r_try.transit_domains:
                    mis.observe_attempt(d_idx, now)
        if reputation is not None:
            for d_idx in ordered[0].transit_domains:
                reputation.record_attempt([d_idx])
        out = inst.serve(net, ordered, req, max_attempts=attempts_allowed,
                         mode=cfg.installer, crossing=pub.crossing)
        if reputation is not None:
            for failed_domain, _reason in out.failures:
                reputation.record_failure(failed_domain)
        if scored:
            for i, cause in enumerate(out.causes):
                res.all_fail_kinds[cause] = res.all_fail_kinds.get(cause, 0) + 1
                if i == 0 and out.first_attempt_failed:
                    res.first_fail_kinds[cause] = res.first_fail_kinds.get(cause, 0) + 1

        if out.admitted:
            viol = (out.installed.true_delay > float(req.d_max) + 1e-9
                    or out.installed.true_loss_cost > bl.loss_to_cost(float(req.l_max)) + 1e-12)
            live.append((now + req.duration, out.installed))
            if scored:
                res.attempted += 1
                res.attempts_total += out.attempts
                if viol:
                    res.post_install_violations += 1
                if out.first_attempt_failed:
                    res.setup_failures += 1
                res.admitted += 1
                if out.chosen_index > 0:
                    res.crankback_installs += 1
                res.optimism_sum += (out.installed.true_delay
                                     - out.chosen_route.advertised_delay)
                res.optimism_n += 1
        else:
            if scored:
                res.attempted += 1
                res.attempts_total += out.attempts
                if out.first_attempt_failed:
                    res.setup_failures += 1
                res.blocked += 1
                res.setup_exhausted += 1
                if is_true_feasible:
                    res.feasible_exhausted += 1
                else:
                    res.infeasible_exhausted += 1
                if is_adjacent:
                    res.adjacent_blocked += 1
                else:
                    res.nonadjacent_blocked += 1

        if scored and cfg.misreporter is not None:
            liars = set(getattr(cfg.misreporter, "domains", ()) or ())
            if liars & set(ordered[0].transit_domains):
                res.through_liar += 1
                if out.first_attempt_failed:
                    res.through_liar_failed += 1
        if scored and collect:
            res.per_request.append((req.idx, is_true_feasible, bool(out.admitted)))

    res.pub_trigger_updates = pub.window_trigger_count
    res.pub_period_updates = pub.window_period_count
    res.pub_updates = pub.window_trigger_count + pub.window_period_count
    res.pub_entries = pub.window_entry_count
    res.pub_bytes = pub.window_bytes_count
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
