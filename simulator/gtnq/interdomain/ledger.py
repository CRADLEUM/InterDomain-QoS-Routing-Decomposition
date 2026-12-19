from __future__ import annotations

import bisect

import numpy as _np
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace

from .pathlet import Advertisement, advertise


@dataclass
class AdvertisementPolicy:


    period: float = 200.0
    trigger: float = 0.25
    commit_latency: float = 0.0
    level: str | None = None
    q: int = 3
    stagger: bool = False
    period_spread: float = 0.0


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

    def volatility(self, tau: float, domains, window: int = 5) -> dict[int, float]:

        out: dict[int, float] = {}
        for d in domains:
            recs = [r for r in self._by_domain.get(d, [])
                    if r.committed <= float(tau) + 1e-12]
            recs = recs[-(window + 1):]
            if len(recs) < 2:
                out[d] = 0.0
                continue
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
            out[d] = float(sum(diffs) / len(diffs)) if diffs else 0.0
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
        self.trigger_count = 0
        self.period_count = 0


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
            adv = advertise(d, seq=0, level=self.policy.level, q=self.policy.q)
            adv = self._distort(adv, d.index, tau)
            self.ledger.append(d.index, adv, submitted=tau, commit_latency=0.0)
            self._last_pub[d.index] = float(tau)
            self._last_adv[d.index] = adv


            self._next_due[d.index] = float(tau) + self._next_due[d.index]

    def _distort(self, adv, domain_index: int, tau: float):

        if self.misreporter is None:
            return adv
        factor = self.misreporter.inflate(domain_index, tau)
        if factor == 1.0:
            return adv


        inflated = [_dc_replace(pl, bandwidth=pl.bandwidth * factor)
                    for pl in adv.pathlets]
        return _dc_replace(adv, pathlets=inflated)

    def _drifted(self, domain) -> bool:

        prev = self._last_adv.get(domain.index)
        if prev is None or not prev.pathlets:
            return True
        now = advertise(domain, seq=-1, level=self.policy.level, q=self.policy.q)
        prev_bw = {(p.u, p.v, p.variant): p.bandwidth for p in prev.pathlets}
        worst = 0.0
        for p in now.pathlets:
            before = prev_bw.get((p.u, p.v, p.variant))
            if before is None or before <= 0:
                continue
            worst = max(worst, abs(before - p.bandwidth) / before)
        return worst > self.policy.trigger

    def step(self, tau: float) -> list[int]:

        published = []
        for d in self.net.domains:
            last = self._last_pub.get(d.index)
            if last is None:
                due, why = True, "period"
            elif tau >= self._next_due.get(d.index, 0.0) - 1e-12:
                due, why = True, "period"
            else:
                due, why = self._drifted(d), "trigger"
            if not due:
                continue
            adv = advertise(d, seq=self.ledger._seq + 1, level=self.policy.level,
                            q=self.policy.q)
            adv = self._distort(adv, d.index, tau)
            self.ledger.append(d.index, adv, submitted=tau,
                               commit_latency=self.policy.commit_latency)
            self._last_pub[d.index] = float(tau)
            self._last_adv[d.index] = adv


            self._next_due[d.index] = float(tau) + self._period[d.index]
            published.append(d.index)
            if why == "period":
                self.period_count += 1
            else:
                self.trigger_count += 1
        return published
