from __future__ import annotations

import bisect

import numpy as _np
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace

from .pathlet import Advertisement, advertise, serialized_bytes


@dataclass
class AdvertisementPolicy:

    period: float = 200.0
    trigger: float = 0.25
    trigger_mode: str = "drift_symmetric"
    commit_latency: float = 0.0
    level: str | None = None
    q: int = 3
    stagger: bool = False
    period_spread: float = 0.0
    drift_delay: float | None = None
    drift_loss: float | None = None
    band_edges: tuple[float, ...] = (0.5, 0.75, 0.9, 1.0)
    beta: float = 20.0


@dataclass
class _Record:
    domain: int
    seq: int
    submitted: float
    committed: float
    adv: Advertisement


@dataclass
class Ledger:

    records: list[_Record] = field(default_factory=list)
    _by_domain: dict[int, list[_Record]] = field(default_factory=dict)
    _seq: int = 0

    def append(self, domain: int, adv: Advertisement, submitted: float,
               commit_latency: float) -> _Record:
        self._seq += 1
        rec = _Record(domain=domain, seq=self._seq, submitted=float(submitted),
                      committed=float(submitted) + float(commit_latency), adv=adv)
        self.records.append(rec)
        self._by_domain.setdefault(domain, []).append(rec)
        return rec

    def latest(self, domain: int, tau: float) -> _Record | None:
        recs = self._by_domain.get(domain)
        if not recs:
            return None
        times = [r.committed for r in recs]
        i = bisect.bisect_right(times, float(tau)) - 1
        return recs[i] if i >= 0 else None

    def latest_by_submission(self, domain: int, tau: float):
        recs = self._by_domain.get(domain)
        if not recs:
            return None
        times = [r.submitted for r in recs]
        i = bisect.bisect_right(times, float(tau)) - 1
        return recs[i] if i >= 0 else None

    def view_by_submission(self, tau: float, domains) -> dict:
        out = {}
        for d in domains:
            rec = self.latest_by_submission(d, tau)
            if rec is not None:
                out[d] = rec
        return out

    def ages_by_submission(self, tau: float, domains) -> dict[int, float]:
        out = {}
        for d in domains:
            rec = self.latest_by_submission(d, tau)
            out[d] = (float(tau) - rec.submitted) if rec is not None else 0.0
        return out

    def _volatility_from(self, recs: list[_Record], window: int) -> float:
        recs = recs[-(window + 1):]
        if len(recs) < 2:
            return 0.0
        diffs = []
        for a, b in zip(recs, recs[1:]):
            pa = {(p.u, p.v, p.variant): p.bandwidth for p in a.adv.pathlets}
            pb = {(p.u, p.v, p.variant): p.bandwidth for p in b.adv.pathlets}
            shared = set(pa) & set(pb)
            if not shared:
                continue
            for key in shared:
                base = max(0.5 * (pa[key] + pb[key]), 1e-9)
                diffs.append(min(abs(pb[key] - pa[key]) / base, 2.0))
        return float(sum(diffs) / len(diffs)) if diffs else 0.0

    def volatility(self, tau: float, domains, window: int = 5) -> dict[int, float]:
        out: dict[int, float] = {}
        for d in domains:
            recs = [r for r in self._by_domain.get(d, [])
                    if r.committed <= float(tau) + 1e-12]
            out[d] = self._volatility_from(recs, window)
        return out

    def volatility_by_submission(self, tau: float, domains,
                                 window: int = 5) -> dict[int, float]:
        out: dict[int, float] = {}
        for d in domains:
            recs = [r for r in self._by_domain.get(d, [])
                    if r.submitted <= float(tau) + 1e-12]
            out[d] = self._volatility_from(recs, window)
        return out

    def view(self, tau: float, domains) -> dict[int, _Record]:
        out = {}
        for d in domains:
            rec = self.latest(d, tau)
            if rec is not None:
                out[d] = rec
        return out

    def ages(self, tau: float, domains) -> dict[int, float]:
        return {d: float(tau) - r.committed
                for d, r in self.view(tau, domains).items()}

    def depth(self, domain: int) -> int:
        return len(self._by_domain.get(domain, []))


class Publisher:

    def __init__(self, net, policy: AdvertisementPolicy, ledger: Ledger | None = None,
                 rng=None, misreporter=None):
        self.net = net
        self.policy = policy
        self.ledger = ledger if ledger is not None else Ledger()
        self._last_pub: dict[int, float] = {}
        self._last_adv: dict[int, Advertisement] = {}
        self._last_true_adv: dict[int, Advertisement] = {}
        self.own_records: dict[tuple[int, int], Advertisement] = {}
        self.trigger_count = 0
        self.period_count = 0
        self.entry_count = 0
        self.bytes_count = 0
        self.window_trigger_count = 0
        self.window_period_count = 0
        self.window_entry_count = 0
        self.window_bytes_count = 0
        self._in_window = True
        self.misreporter = misreporter
        self._period: dict[int, float] = {}
        self._next_due: dict[int, float] = {}
        if rng is None:
            rng = _np.random.default_rng(0)
        for d in self.net.domains:
            per = float(policy.period)
            if policy.period_spread:
                per *= 1.0 + policy.period_spread * float(rng.uniform(-1.0, 1.0))
            self._period[d.index] = per
            phase = float(rng.uniform(0.0, 1.0))
            self._next_due[d.index] = per * phase if policy.stagger else per

    def bootstrap(self, tau: float = 0.0) -> None:
        for d in self.net.domains:
            true_adv = self._advertise(d, seq=0)
            adv = self._distort(true_adv, d.index, tau)
            self.ledger.append(d.index, adv, submitted=tau, commit_latency=0.0)
            self._last_pub[d.index] = float(tau)
            self._last_adv[d.index] = adv
            self._last_true_adv[d.index] = true_adv
            self.own_records[(d.index, true_adv.seq)] = true_adv
            self._next_due[d.index] = float(tau) + self._next_due[d.index]

    def _advertise(self, domain, seq: int):
        return advertise(domain, seq=seq, level=self.policy.level, q=self.policy.q,
                         beta=self.policy.beta)

    def crossing(self, domain: int, seq: int, u: int, v: int, variant: int):
        adv = self.own_records.get((domain, seq))
        if adv is None:
            return None
        return adv.paths.get((u, v, variant))

    def start_window(self) -> None:
        self.window_trigger_count = 0
        self.window_period_count = 0
        self.window_entry_count = 0
        self.window_bytes_count = 0
        self._in_window = True

    def _distort(self, adv, domain_index: int, tau: float):
        if self.misreporter is None:
            return adv
        factor = self.misreporter.inflate(domain_index, tau)
        if factor == 1.0:
            return adv
        inflated = [_dc_replace(pl, bandwidth=pl.bandwidth * factor)
                    for pl in adv.pathlets]
        return _dc_replace(adv, pathlets=inflated)

    def _drifted(self, domain) -> tuple[bool, Advertisement | None]:
        mode = self.policy.trigger_mode
        if mode == "timer_only":
            return False, None
        if mode not in ("drift_drop_only", "drift_symmetric", "band"):
            raise ValueError(f"unknown trigger_mode {mode!r}")
        prev = self._last_true_adv.get(domain.index)
        if prev is None or not prev.pathlets:
            return True, None
        now = self._advertise(domain, seq=-1)
        if mode == "band":
            return self._band_changed(prev, now), now
        prev_bw = {(p.u, p.v, p.variant): p.bandwidth for p in prev.pathlets}
        now_bw = {(p.u, p.v, p.variant): p.bandwidth for p in now.pathlets}
        worst = 0.0
        for key, cur in now_bw.items():
            before = prev_bw.get(key)
            if before is None:
                if mode == "drift_symmetric" and cur > 0.0:
                    return True, now
                continue
            if before <= 0.0:
                if mode == "drift_symmetric" and cur > 0.0:
                    return True, now
                continue
            worst = max(worst, abs(before - cur) / before)
        if mode == "drift_symmetric":
            for key, before in prev_bw.items():
                if key not in now_bw and before > 0.0:
                    return True, now
        if worst > self.policy.trigger:
            return True, now
        if self.policy.drift_delay is not None or self.policy.drift_loss is not None:
            return self._delay_or_loss_moved(prev, now), now
        return False, now

    def _delay_or_loss_moved(self, prev, now) -> bool:
        before = {(p.u, p.v, p.variant): p for p in prev.pathlets}
        for p in now.pathlets:
            q = before.get((p.u, p.v, p.variant))
            if q is None:
                continue
            th_d, th_l = self.policy.drift_delay, self.policy.drift_loss
            if th_d is not None and abs(p.delay_ms - q.delay_ms) > th_d * max(q.delay_ms, 1e-9):
                return True
            if th_l is not None and abs(p.loss - q.loss) > th_l * max(q.loss, 1e-6):
                return True
        return False

    def _band_changed(self, prev, now) -> bool:
        edges = self.policy.band_edges

        def bands(adv):
            out = {}
            for p in adv.pathlets:
                key = (p.u, p.v, p.variant)
                u = adv.util.get(key, 1.0 if p.bandwidth <= 0.0 else 0.0)
                out[key] = (bisect.bisect_right(edges, u), p.bandwidth > 0.0)
            return out

        b_prev, b_now = bands(prev), bands(now)
        for key in set(b_prev) | set(b_now):
            if key not in b_prev or key not in b_now:
                if (b_prev.get(key) or b_now.get(key))[1]:
                    return True
                continue
            if b_prev[key][0] != b_now[key][0]:
                return True
        return False

    def step(self, tau: float) -> list[int]:
        published = []
        for d in self.net.domains:
            last = self._last_pub.get(d.index)
            cached_adv = None
            if last is None:
                due, why = True, "period"
            elif tau >= self._next_due.get(d.index, 0.0) - 1e-12:
                due, why = True, "period"
            else:
                due, cached_adv = self._drifted(d)
                why = "trigger"
            if not due:
                continue
            seq_id = self.ledger._seq + 1
            if cached_adv is not None:
                true_adv = _dc_replace(
                    cached_adv,
                    seq=seq_id,
                    pathlets=[_dc_replace(p, seq=seq_id) for p in cached_adv.pathlets],
                )
            else:
                true_adv = self._advertise(d, seq=seq_id)
            adv = self._distort(true_adv, d.index, tau)
            self.ledger.append(d.index, adv, submitted=tau,
                               commit_latency=self.policy.commit_latency)
            self._last_pub[d.index] = float(tau)
            self._last_adv[d.index] = adv
            self._last_true_adv[d.index] = true_adv
            self.own_records[(d.index, true_adv.seq)] = true_adv
            self._next_due[d.index] = float(tau) + self._period[d.index]
            published.append(d.index)
            n_ent = len(adv.pathlets)
            n_byt = serialized_bytes(adv)
            self.entry_count += n_ent
            self.bytes_count += n_byt
            if why == "period":
                self.period_count += 1
            else:
                self.trigger_count += 1
            if self._in_window:
                self.window_entry_count += n_ent
                self.window_bytes_count += n_byt
                if why == "period":
                    self.window_period_count += 1
                else:
                    self.window_trigger_count += 1
        return published
