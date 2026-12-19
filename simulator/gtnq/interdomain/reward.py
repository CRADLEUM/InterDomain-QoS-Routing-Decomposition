from __future__ import annotations

from dataclasses import dataclass

from . import install as inst


@dataclass(frozen=True)
class RewardSpec:

    w_class: float = 1.0
    lam_attempt: float = 0.1
    rho_decline: float = 1.0
    gamma: float = 0.95


def reward_for_outcome(spec: RewardSpec, admitted: bool, attempts: int,
                       servable: bool) -> float:

    if admitted:
        return spec.w_class - spec.lam_attempt * attempts
    if servable:
        return -spec.rho_decline
    return 0.0


def probe_honourable(net, route, request) -> bool:

    res = inst.attempt(net, route, request)
    if res.ok:
        inst.release(net, res.installed)
        return True
    return False


def candidate_rewards(net, routes, request, spec: RewardSpec):

    honourable = [probe_honourable(net, r, request) for r in routes]
    rewards = [(spec.w_class - spec.lam_attempt) if ok
               else (-spec.lam_attempt) for ok in honourable]
    return rewards, honourable
