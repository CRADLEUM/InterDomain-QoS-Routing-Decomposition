from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from gtnq.interdomain.agent import AgentConfig
from gtnq.interdomain.ledger import AdvertisementPolicy
from gtnq.interdomain.reward import RewardSpec
from gtnq.interdomain.train import TrainConfig, train

SPEC = {"domains": 12, "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
        "border": 4, "peering": "random", "extra_links": 8,
        "aggregation": "mesh", "name": "e5_net12"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--period", type=float, default=40.0)
    ap.add_argument("--update-every", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "base.yaml")) as fh:
        link = yaml.safe_load(fh)["data"]["link"]

    pol = AdvertisementPolicy(period=a.period, stagger=True, period_spread=0.5)
    acfg = AgentConfig()
    tcfg = TrainConfig(episodes=a.episodes, requests_per_episode=a.requests,
                       warmup=500, batch=32, update_every=a.update_every,
                       eps_decay_episodes=max(1, a.episodes // 2),
                       val_every=25, val_seeds=(900, 901))
    agent, hist = train(SPEC, link, pol, seed=a.seed, acfg=acfg, tcfg=tcfg,
                        rspec=RewardSpec(),
                        log=lambda m: print(m, flush=True))
    agent.save(os.path.join(a.out, "best.pt"))
    with open(os.path.join(a.out, "history.json"), "w") as fh:
        json.dump({"seed": a.seed, "history": hist,
                   "agent": acfg.__dict__, "train": tcfg.__dict__,
                   "reward": RewardSpec().__dict__}, fh, indent=2)
    print(f"SEED {a.seed} DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
