from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import multiprocessing
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gtnq.interdomain.ledger import AdvertisementPolicy, Publisher
from gtnq.interdomain.pathlet import serialized_bytes

BUDGETS = {600: 32, 1800: 96}
BURST = 1536
WARM, SCORED, DOMAINS = 400, 1600, 12
DEMANDS = ("uniform", "mixed")
DELAYS = (100, 150, 200, 300)

class BudgetPublisher(Publisher):
    def __init__(self, net, policy, rng, budget):
        super().__init__(net, policy, rng=rng)
        self.credit = [BURST] * DOMAINS
        self.rate = BUDGETS[budget]
        self.quota = WARM * self.rate
        self.spent = [0] * DOMAINS
        self.skipped_timer = self.skipped_drift = 0
        self.blocked_by_quota = 0
        self.ticks = 0
        self.warm_bytes = None
        assert [d.index for d in net.domains] == list(range(DOMAINS))

    def start_window(self):
        assert self.ticks == WARM
        assert sum(self.spent) == self.window_bytes_count
        assert max(self.spent) <= self.quota
        self.warm_bytes = self.spent
        self.initial_credit = self.credit[:]
        self.spent = [0] * DOMAINS
        self.quota = SCORED * self.rate
        self.skipped_timer = self.skipped_drift = 0
        self.blocked_by_quota = 0
        super().start_window()

    def _pay(self, i, size):
        assert 0 < size <= BURST
        if self.spent[i] + size > self.quota:
            self.blocked_by_quota += 1
            return False
        if self.credit[i] < size:
            return False
        self.spent[i] += size
        self.credit[i] -= size
        return True

    def step(self, tau):
        self.ticks += 1
        for d in self.net.domains:
            i = d.index
            self.credit[i] = min(BURST, self.credit[i] + self.rate)
            periodic = tau >= self._next_due[i] - 1e-12
            if periodic:
                cur = self._advertise(d, -1)
            else:
                drift, cur = self._drifted(d)
                if not drift:
                    continue
                if cur is None:
                    cur = self._advertise(d, -1)
            size = serialized_bytes(cur)
            if not self._pay(i, size):
                if periodic:
                    self.skipped_timer += 1
                else:
                    self.skipped_drift += 1
                continue
            seq = self.ledger._seq + 1
            adv = dataclasses.replace(cur, seq=seq, pathlets=[
                dataclasses.replace(p, seq=seq) for p in cur.pathlets])
            self.ledger.append(i, adv, tau, self.policy.commit_latency)
            self._last_pub[i] = float(tau)
            self._last_adv[i] = self._last_true_adv[i] = adv
            self.own_records[(i, seq)] = adv
            self._next_due[i] = float(tau) + self._period[i]
            self.window_bytes_count += size
            self.window_period_count += int(periodic)
            self.window_trigger_count += int(not periodic)

    def report(self):
        assert self.ticks == WARM + SCORED
        assert sum(self.spent) == self.window_bytes_count
        assert max(self.spent) <= self.quota
        return {k: getattr(self, k) for k in
                ("spent","warm_bytes","initial_credit","credit","skipped_timer",
                 "skipped_drift","blocked_by_quota","ticks")}

TAGS = {"elig": ("mesh_eligible",1), "wide": ("mesh_widest",1),
        "p2": ("pathlet",2), "fastwide": ("fastwide",2), "p3": ("pathlet",3)}

def reference(idx, demand, delay, summary, budget):
    from validation_worlds import world
    from gtnq.interdomain import routing, install
    net, offers, rng, inputs = world("pilot", idx, demand, delay)
    level, q = TAGS[summary]
    policy = AdvertisementPolicy(period=40., trigger=.25, trigger_mode="drift_symmetric",
                                 commit_latency=2., level=level, q=q, beta=20.,
                                 stagger=True, period_spread=.3)
    pub = BudgetPublisher(net, policy, rng, budget)
    old = pub._advertise
    @lru_cache(maxsize=512)
    def encoded(i, attrs):
        return old(net.domains[i], -1)
    def cached(d, seq):
        adv = encoded(d.index, d.graph.edge_attr.tobytes())
        if seq == -1:
            return adv
        return dataclasses.replace(adv, seq=seq, pathlets=[
            dataclasses.replace(p, seq=seq) for p in adv.pathlets])
    pub._advertise = cached
    pub.bootstrap(0.)
    live, events = [], []
    for req in offers:
        if req.idx == WARM:
            pub.start_window()
        now = req.arrival
        for expiry, res in live:
            if expiry <= now:
                install.release(net, res)
        live = [(e, res) for e, res in live if e > now]
        pub.step(now)
        view = pub.ledger.view(now, range(DOMAINS))
        vg = routing.ViewGraph(net, view)
        candidates = routing.enumerate_routes(net, vg, req, k=8, bandwidth_dominance=True)
        out = install.serve(net, candidates, req, max_attempts=3,
                            mode="per_domain_promise", crossing=pub.crossing)
        if out.admitted:
            live.append((now+req.duration, out.installed))
        if req.idx >= WARM:
            events.append([int(out.admitted), out.attempts])
    encoded.cache_clear()
    return dict(events=events, pub_bytes=pub.window_bytes_count,
                pub_period_updates=pub.window_period_count,
                pub_trigger_updates=pub.window_trigger_count, budget=pub.report())

PILOTS = [(i, DEMANDS[i % 2], DELAYS[i % 4], summary, budget)
          for i, summary in enumerate(TAGS) for budget in BUDGETS]


def check_pilot(pilot):
    from validation_a import run_native
    from validation_worlds import world
    idx, demand, delay, summary, budget = PILOTS[pilot]
    net, offers, rng, _ = world("pilot", idx, demand, delay)
    trial = run_native(net, offers, rng, summary, rate=BUDGETS[budget])
    expected = reference(*PILOTS[pilot])
    return compare(pilot, trial, expected)


def compare(pilot, trial, expected):
    from validation_worlds import digest
    for key in expected:
        if trial[key] != expected[key]:
            if key == "events":
                for j, (u, v) in enumerate(zip(trial[key], expected[key])):
                    if u != v:
                        raise ValueError((pilot, j+WARM, u, v))
            raise ValueError((pilot, key, trial[key], expected[key]))
    return dict(pilot=pilot, parameters=list(PILOTS[pilot]), n_match=len(expected["events"]),
                sha256=digest(expected), counters={k:v for k,v in expected.items() if k!="events"})

def totals(data):
    return dict(offered=len(data),
                admitted=sum(a for a,n,q in data),
                blocked=sum(1-a for a,n,q in data),
                no_candidate=sum(n==0 for a,n,q in data),
                setup_exhausted=sum(n>0 and not a for a,n,q in data),
                attempted=sum(n>0 for a,n,q in data),
                attempts_total=sum(n for a,n,q in data),
                setup_failures=sum(n>0 and (n>1 or not a) for a,n,q in data),
                requested_bt=sum(q for a,n,q in data),
                denied_bt=sum(q for a,n,q in data if not a))

def summarize(offers, events):
    assert len(events) == SCORED
    split, alloffers = {}, []
    for req, code in zip(offers[WARM:], events):
        assert code in "0123456"
        a, n = int(code) > 3, (int(code)-1)%3 + 1 if code!="0" else 0
        t = (a, n, req.duration*req.bandwidth)
        split.setdefault(str(int(req.bandwidth)), []).append(t)
        alloffers.append(t)
    return dict(**totals(alloffers), by_class={k:totals(v) for k,v in split.items()})

@lru_cache(maxsize=3)
def encoded_inputs(idx, demand, delay):
    from validation_a import encode
    from validation_worlds import world
    net, offers, rng, inputs = world("B", idx, demand, delay)
    return encode(net, offers, rng, 40.0), offers, inputs

def compute(job):
    from validation_a import run_encoded
    idx, demand, delay, summary, budget = job
    payload, offers, inputs = encoded_inputs(idx,demand,delay)
    trial = run_encoded(payload, summary, rate=BUDGETS[budget])
    assert all(a in (0,1) and a<=n<=3 for a,n in trial["events"])
    events = "".join(str(3*a+n) for a,n in trial["events"])
    outcomes = summarize(offers, events)
    for key, value in outcomes.items():
        if key not in ("by_class","requested_bt","denied_bt"):
            assert value == trial[key], (job, key, value, trial[key])
    pubs = {k:trial[k] for k in ("pub_bytes","pub_trigger_updates","pub_period_updates","budget")}
    row = dict(world=idx, demand=demand, delay=delay, summary=summary,
               budget_kib=budget, inputs=inputs, events=events, **outcomes, **pubs)
    check_caps(row)
    return row

def check_caps(row):
    b, cap = row["budget"], row["budget_kib"]
    rate = BUDGETS[cap]
    assert len(b["spent"]) == len(b["warm_bytes"]) == DOMAINS
    assert b["ticks"] == WARM+SCORED
    assert all(0<=v<=SCORED*rate and v%32==0 for v in b["spent"])
    assert all(0<=v<=WARM*rate and v%32==0 for v in b["warm_bytes"])
    assert sum(b["spent"]) == row["pub_bytes"] <= cap*1024
    assert b["skipped_timer"]+b["skipped_drift"]>=b["blocked_by_quota"]>=0
    assert all(0<=v<=BURST for v in b["initial_credit"]+b["credit"])
    n = row["pub_period_updates"]+row["pub_trigger_updates"]
    assert 32*n <= row["pub_bytes"] <= 1184*n
    assert n+b["skipped_timer"]+b["skipped_drift"] <= SCORED*DOMAINS

def cells(idx):
    return list(itertools.product([idx], DEMANDS, DELAYS, TAGS, BUDGETS))

def verify(dest):
    from validation_worlds import world
    for idx in range(20):
        rows = json.loads((dest / f"{idx:02}.json").read_text())
        assert len(rows) == len(cells(idx)) == 80
        ref = {}
        for row, job in zip(rows, cells(idx)):
            assert [row[k] for k in ("world","demand","delay","summary","budget_kib")] == list(job)
            group = row["demand"],row["delay"]
            if group not in ref:
                _, offers, _, inputs = world("B", idx, *group)
                ref[group] = offers, inputs
            offers, inputs = ref[group]
            assert inputs == row["inputs"]
            check_caps(row)
            for key, value in summarize(offers, row["events"]).items():
                assert value == row[key], (job, key)
        assert len({(r["inputs"]["traffic"],r["inputs"]["topology"],r["inputs"]["timer"]) for r in rows}) == 1
        assert len({r["inputs"]["bandwidth"] for r in rows}) == 2
    print("Verified 1,600 trajectories, 2,560,000 scored outcomes, paired inputs and quotas.",flush=True)

def write_new(path, value):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False)+"\n")
    os.replace(tmp,path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--mode", choices=("pilot","grid","verify"), required=True)
    args = p.parse_args()
    if args.mode == "verify":
        verify(args.out)
        return
    from validation_a import compile_native
    compile_native()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        if args.mode == "pilot":
            checks = list(pool.map(check_pilot, range(len(PILOTS))))
            write_new(args.out/"pilot_matches.json", checks)
            print("Verified 10 Python and C++ pilot trajectories.",flush=True)
            return
        start = time.monotonic()
        jobs = [job for idx in range(20) if not (args.out/f"{idx:02}.json").exists()
                for job in cells(idx)]
        rows = []
        for r in pool.map(compute, jobs):
            rows.append(r)
            if len(rows)==80:
                write_new(args.out/f"{r['world']:02}.json", rows)
                print("Saved world", r["world"], "after",round(time.monotonic()-start,2),"s",flush=True)
                rows = []
    verify(args.out)

if __name__ == "__main__":
    main()

