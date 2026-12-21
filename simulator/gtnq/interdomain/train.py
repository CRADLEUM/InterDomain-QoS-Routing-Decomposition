from __future__ import annotations

import collections
import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from . import baselines as bl
from . import install as inst
from .agent import AgentConfig, InterdomainAgent, InterdomainQNet
from .experiment import RunConfig, make_requests
from .internetwork import build_internetwork
from .ledger import AdvertisementPolicy, Publisher
from .reward import RewardSpec, probe_honourable, reward_for_outcome
from .routing import ViewGraph, enumerate_routes
from .trust import Reputation

Transition = collections.namedtuple(
    "Transition", "gt rows rf dem action reward next done")


@dataclass
class TrainConfig:
    episodes: int = 600
    requests_per_episode: int = 200
    warmup: int = 300
    batch: int = 32
    replay: int = 20_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 300
    target_period: int = 200
    update_every: int = 4
    val_every: int = 50
    val_seeds: tuple = (90000, 90001, 90002)
    train_seed_offset: int = 100_000
    grad_clip: float = 5.0


class Replay:
    def __init__(self, cap: int):
        self.buf: collections.deque = collections.deque(maxlen=cap)

    def add(self, t: Transition) -> None:
        self.buf.append(t)

    def sample(self, n: int):
        return random.sample(self.buf, min(n, len(self.buf)))

    def __len__(self) -> int:
        return len(self.buf)


def _world(spec, graph_cfg, policy, seed, n_requests):
    cfg = RunConfig(spec=spec, graph_cfg=graph_cfg, policy=policy,
                    n_requests=n_requests, k=8, min_transit=0,
                    simple_routes=True, decouple_oracle=True)
    net = build_internetwork(cfg.spec, np.random.default_rng(seed), cfg.graph_cfg)
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(seed + 30_000))
    pub.bootstrap(0.0)
    reqs = make_requests(net, cfg, np.random.default_rng(seed + 10_000))
    return cfg, net, pub, reqs


def _decisions(cfg, net, pub, reqs, agent, choose, rspec, collect=None):
    doms = [d.index for d in net.domains]
    reputation = Reputation()
    live: list = []
    admitted = offered = 0
    pending = None

    for req in reqs:
        now = req.arrival
        still = []
        for expiry, installed in live:
            if expiry <= now:
                inst.release(net, installed)
            else:
                still.append((expiry, installed))
        live = still
        pub.step(now)

        offered += 1
        view = pub.ledger.view(now, doms)
        vg = ViewGraph(net, view)
        routes = enumerate_routes(net, vg, req, k=cfg.k,
                                  min_transit=cfg.min_transit,
                                  simple_routes=cfg.simple_routes)
        if not routes:
            continue

        ctx = bl.ChoiceContext(ages=pub.ledger.ages(now, doms),
                               volatility=pub.ledger.volatility(now, doms),
                               request=req, now=now, reputation=reputation)
        agent.set_view(vg, {d: view[d].adv.level for d in view})
        gt, rows, rf, dem = agent.tensors(routes, ctx)
        with torch.no_grad():
            q_cand, q_rej = agent.net(gt, rows, rf, dem)
        a = choose(q_cand, q_rej, len(routes))

        if a == len(routes):
            servable = any(probe_honourable(net, r, req) for r in routes)
            r_imm = reward_for_outcome(rspec, False, 0, servable=servable)
            state = (gt, rows, rf, dem, a, r_imm)
        else:
            ordered = [routes[i] for i in
                       ([a] + [j for j in range(len(routes)) if j != a])]
            for d_idx in ordered[0].transit_domains:
                reputation.record_attempt([d_idx])
            out = inst.serve(net, ordered, req, max_attempts=cfg.max_attempts)
            for failed_domain, _reason in out.failures:
                reputation.record_failure(failed_domain)
            if out.admitted:
                r_imm = rspec.w_class - rspec.lam_attempt * out.attempts
            else:
                r_imm = -rspec.lam_attempt * max(out.attempts, 1)
            if out.admitted:
                admitted += 1
                live.append((now + req.duration, out.installed))
            state = (gt, rows, rf, dem, a, r_imm)
            if collect is not None:
                collect.append({"first_attempt_failed": bool(out.first_attempt_failed),
                                "admitted": bool(out.admitted),
                                "attempts": int(out.attempts)})

        if pending is not None and collect is None:
            yield Transition(*pending[:6], next=(gt, rows, rf, dem), done=False)
        pending = state

    if pending is not None and collect is None:
        yield Transition(*pending[:6], next=None, done=True)


def _target_q(net_t, net_o, tr_next, gamma):
    gt, rows, rf, dem = tr_next
    with torch.no_grad():
        q_o_c, q_o_r = net_o(gt, rows, rf, dem)
        q_t_c, q_t_r = net_t(gt, rows, rf, dem)
        q_o = torch.cat([q_o_c, q_o_r.reshape(1)])
        q_t = torch.cat([q_t_c, q_t_r.reshape(1)])
        a = int(torch.argmax(q_o))
        return float(q_t[a])


def train(spec, graph_cfg, policy, seed: int, acfg: AgentConfig,
          tcfg: TrainConfig, rspec: RewardSpec, log=print):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    agent = InterdomainAgent(acfg)
    agent.net.train()
    target = copy.deepcopy(agent.net)
    target.eval()
    opt = torch.optim.Adam(agent.net.parameters(), lr=acfg.lr)
    buf = Replay(tcfg.replay)
    steps = 0
    history = []

    best_val_block = float("inf")
    best_state = copy.deepcopy(agent.net.state_dict())

    for ep in range(tcfg.episodes):
        frac = min(1.0, ep / max(1, tcfg.eps_decay_episodes))
        eps = tcfg.eps_start + frac * (tcfg.eps_end - tcfg.eps_start)

        def choose(q_cand, q_rej, n, _eps=eps):
            if random.random() < _eps:
                return random.randrange(n + 1)
            q = torch.cat([q_cand, q_rej.reshape(1)])
            return int(torch.argmax(q))

        cfg, net_w, pub, reqs = _world(spec, graph_cfg, policy,
                                       tcfg.train_seed_offset + seed * 1000 + ep,
                                       tcfg.requests_per_episode)
        for tr in _decisions(cfg, net_w, pub, reqs, agent, choose, rspec):
            buf.add(tr)
            steps += 1
            if len(buf) < tcfg.warmup or steps % tcfg.update_every:
                continue
            batch = buf.sample(tcfg.batch)
            qs, ys = [], []
            for b in batch:
                q_c, q_r = agent.net(b.gt, b.rows, b.rf, b.dem)
                qs.append(torch.cat([q_c, q_r.reshape(1)])[b.action])
                y = b.reward
                if not b.done and b.next is not None:
                    y = y + acfg.gamma * _target_q(target, agent.net, b.next,
                                                   acfg.gamma)
                ys.append(y)
            loss = nn.functional.smooth_l1_loss(
                torch.stack(qs), torch.tensor(ys, dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.net.parameters(), tcfg.grad_clip)
            opt.step()
            if steps % tcfg.target_period == 0:
                target.load_state_dict(agent.net.state_dict())

        if (ep + 1) % tcfg.val_every == 0 or ep == tcfg.episodes - 1:
            v = validate(spec, graph_cfg, policy, agent, tcfg, rspec)
            history.append({"episode": ep + 1, "eps": eps, **v})
            if v["blocking"] < best_val_block:
                best_val_block = v["blocking"]
                best_state = copy.deepcopy(agent.net.state_dict())
            log(f"ep {ep+1:4d}  eps {eps:.3f}  "
                f"block {v['blocking']:.4f}  "
                f"setupF {v['setup_failure']:.4f}  "
                f"Qc {v['q_cand_max']:+.3f}  Qr {v['q_reject']:+.3f}  "
                f"rej {v['reject_share']:.2f}  buf {len(buf)}")
    agent.net.load_state_dict(best_state)
    agent.net.eval()
    return agent, history


def validate(spec, graph_cfg, policy, agent, tcfg, rspec):
    agent.net.eval()
    adm = off = 0
    fails = attempts_n = 0
    qstat = {"cand": [], "rej": [], "reject_chosen": []}
    for s in tcfg.val_seeds:
        cfg, net_w, pub, reqs = _world(spec, graph_cfg, policy, s,
                                       tcfg.requests_per_episode)
        rows: list = []
        def greedy(q_cand, q_rej, n):
            qstat["cand"].append(float(q_cand.max()))
            qstat["rej"].append(float(q_rej))
            qstat["reject_chosen"].append(bool(float(q_rej) > float(q_cand.max())))
            q = torch.cat([q_cand, q_rej.reshape(1)])
            return int(torch.argmax(q))
        for _ in _decisions(cfg, net_w, pub, reqs, agent, greedy, rspec,
                            collect=rows):
            pass
        off += cfg.n_requests
        adm += sum(r["admitted"] for r in rows)
        fails += sum(r["first_attempt_failed"] for r in rows)
        attempts_n += len(rows)
    agent.net.train()
    return {"blocking": 1.0 - adm / max(off, 1),
            "setup_failure": fails / max(attempts_n, 1),
            "decisions": attempts_n,
            "q_cand_max": float(np.mean(qstat["cand"])) if qstat["cand"] else 0.0,
            "q_reject": float(np.mean(qstat["rej"])) if qstat["rej"] else 0.0,
            "reject_share": (float(np.mean(qstat["reject_chosen"]))
                             if qstat["reject_chosen"] else 0.0)}
