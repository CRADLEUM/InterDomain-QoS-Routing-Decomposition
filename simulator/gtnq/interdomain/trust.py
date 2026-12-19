from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FixedMisreporter:


    domains: set[int]
    factor: float = 2.0

    def inflate(self, domain_index: int, now: float) -> float:
        return self.factor if domain_index in self.domains else 1.0

    def observe_attempt(self, domain_index: int, now: float) -> None:
        return None

    @property
    def label(self) -> str:
        return f"fixed x{self.factor:g}"


@dataclass
class AdaptiveMisreporter:


    domains: set[int]
    factor: float = 2.0
    attention_window: float = 60.0
    quiet_threshold: int = 2
    _attempts: dict[int, list[float]] = field(default_factory=dict)

    def observe_attempt(self, domain_index: int, now: float) -> None:
        if domain_index not in self.domains:
            return
        hits = self._attempts.setdefault(domain_index, [])
        hits.append(float(now))
        cutoff = float(now) - self.attention_window
        self._attempts[domain_index] = [t for t in hits if t >= cutoff]

    def inflate(self, domain_index: int, now: float) -> float:
        if domain_index not in self.domains:
            return 1.0
        hits = self._attempts.get(domain_index, [])
        cutoff = float(now) - self.attention_window
        recent = sum(1 for t in hits if t >= cutoff)
        return 1.0 if recent > self.quiet_threshold else self.factor

    @property
    def label(self) -> str:
        return (f"adaptive x{self.factor:g} "
                f"(quiet<={self.quiet_threshold}/{self.attention_window:g})")


@dataclass
class Reputation:


    tried: dict[int, int] = field(default_factory=dict)
    failed: dict[int, int] = field(default_factory=dict)
    strength: float = 4.0
    fallback: float = 0.05

    def record_attempt(self, domains) -> None:
        for d in domains:
            self.tried[d] = self.tried.get(d, 0) + 1

    def record_failure(self, domain: int | None) -> None:
        if domain is None:
            return
        self.failed[domain] = self.failed.get(domain, 0) + 1

    def base_rate(self) -> float:

        t = sum(self.tried.values())
        f = sum(self.failed.values())
        return (f / t) if t > 0 else self.fallback

    def failure_rate(self, domain: int) -> float:
        t = self.tried.get(domain, 0)
        f = self.failed.get(domain, 0)
        base = self.base_rate()
        return (f + self.strength * base) / (t + self.strength)

    def route_penalty(self, route) -> float:

        rates = [self.failure_rate(d) for d in route.transit_domains]
        return max(rates) if rates else self.failure_rate(-1)

    def snapshot(self) -> dict[int, float]:
        keys = set(self.tried) | set(self.failed)
        return {d: self.failure_rate(d) for d in sorted(keys)}
