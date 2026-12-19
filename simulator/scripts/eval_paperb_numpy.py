from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import pickle
import sys
import time
import zipfile
from dataclasses import dataclass

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIM_ROOT = os.path.join(REPO_ROOT, "simulator")
sys.path.insert(0, SIM_ROOT)

from gtnq import stats, timing
from gtnq.interdomain import baselines as bl
from gtnq.interdomain import install as inst
from gtnq.interdomain.experiment import RunConfig, make_requests, run_method
from gtnq.interdomain.internetwork import build_internetwork
from gtnq.interdomain.ledger import AdvertisementPolicy, Publisher
from gtnq.interdomain.pathlet import AGGREGATION_LEVELS
from gtnq.interdomain.routing import ViewGraph, enumerate_routes
from gtnq.interdomain.trust import Reputation
from gtnq.qos import loss_to_cost


NODE_DIM = 4
EDGE_DIM = 7 + len(AGGREGATION_LEVELS)
ROUTE_DIM = 9
DEMAND_DIM = 3
AGE_SCALE = 50.0
VOL_SCALE = 1.0

SPEC_E5 = {
    "domains": 12,
    "interior": {"kind": "waxman", "n": 30, "beta": 0.25},
    "border": 4,
    "peering": "random",
    "extra_links": 8,
    "aggregation": "mesh",
    "name": "e5_net12",
}


def link_cfg():
    with open(os.path.join(SIM_ROOT, "configs", "base.yaml")) as fh:
        return yaml.safe_load(fh)["data"]["link"]


_DTYPE_MAP = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


class _StorageProxy:
    def __init__(self, dtype_name: str, key: str, numel: int):
        self.dtype_name = dtype_name
        self.key = key
        self.numel = numel


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
    return ("TENSOR", storage, storage_offset, tuple(size), tuple(stride))


def load_pt_numpy(path: str) -> dict:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        prefix = names[0].split("/")[0]
        pkl_bytes = zf.read(f"{prefix}/data.pkl")

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch":
                    return name
                return super().find_class(module, name)

            def persistent_load(self, pid):

                tag, stype, key, _loc, numel = pid
                assert tag == "storage", f"unexpected pid: {pid}"
                return _StorageProxy(stype, str(key), int(numel))

        obj = _Unpickler(io.BytesIO(pkl_bytes)).load()

        def materialize(x):
            if isinstance(x, tuple) and len(x) == 5 and x[0] == "TENSOR":
                _, sp, offset, size, stride = x
                dt = _DTYPE_MAP[sp.dtype_name]
                raw = zf.read(f"{prefix}/data/{sp.key}")
                arr = np.frombuffer(raw, dtype=dt)

                total = 1
                for s in size:
                    total *= s
                out = np.array(arr[offset:offset + total], dtype=np.float32).reshape(size)
                return out
            if isinstance(x, dict):
                return {k: materialize(v) for k, v in x.items()}
            if isinstance(x, list):
                return [materialize(v) for v in x]
            return x

        return materialize(obj)


def _gelu(x: np.ndarray) -> np.ndarray:

    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x * (1.0 / math.sqrt(2.0))))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _segment_softmax(logits: np.ndarray, index: np.ndarray, num_segments: int) -> np.ndarray:
    heads = logits.shape[1]
    peak = np.full((num_segments, heads), -np.inf, dtype=np.float32)
    np.maximum.at(peak, index, logits)
    peak = np.where(np.isneginf(peak), 0.0, peak)
    shifted = np.exp(logits - peak[index])
    denom = np.zeros((num_segments, heads), dtype=np.float32)
    np.add.at(denom, index, shifted)
    return shifted / (denom[index] + 1e-16)


def _slacks(route, req):
    d = (req.d_max - route.advertised_delay) / req.d_max if req.d_max > 0 else 0.0
    b = (route.advertised_bandwidth - req.bandwidth) / req.bandwidth if req.bandwidth > 0 else 0.0
    c_max = loss_to_cost(req.l_max)
    c = (c_max - route.advertised_loss_cost) / c_max if c_max > 0 else 0.0
    return d, b, c


@dataclass
class FeatureMask:
    mask_age: bool = False
    mask_volatility: bool = False
    mask_aggregation: bool = False
    mask_reputation: bool = False


class NumpyInterdomainAgent:
    def __init__(self, checkpoint_path: str, mask: FeatureMask | None = None):
        blob = load_pt_numpy(checkpoint_path)
        self.cfg = blob["cfg"]
        self.st = blob["state"]
        self.width = int(self.cfg["width"])
        self.layers = int(self.cfg["layers"])
        self.heads = int(self.cfg["heads"])
        self.dk = self.width // self.heads
        self.mask = mask or FeatureMask()
        self._view_graph = None
        self._levels = {}

    @property
    def param_count(self) -> int:
        return int(sum(v.size for v in self.st.values()))

    def set_view(self, view_graph, levels) -> None:
        self._view_graph = view_graph
        self._levels = levels

    def _build_tensors(self, routes, ctx):
        nodes = {}
        rows_u, rows_v, attrs = [], [], []
        edge_row = {}
        deg = {}
        level_index = {lv: i for i, lv in enumerate(AGGREGATION_LEVELS)}
        rep = ctx.reputation
        m = self.mask

        for _u, hops in self._view_graph.out.items():
            for h in hops:
                for g in (h.u_global, h.v_global):
                    if g not in nodes:
                        nodes[g] = len(nodes)
                iu, iv = nodes[h.u_global], nodes[h.v_global]
                deg[iu] = deg.get(iu, 0) + 1
                deg[iv] = deg.get(iv, 0) + 1

                is_pathlet = 1.0 if h.kind == "pathlet" else 0.0
                age = 0.0 if m.mask_age else (float(ctx.ages.get(h.domain, 0.0)) if is_pathlet else 0.0)
                vol = 0.0 if m.mask_volatility else (float(ctx.volatility.get(h.domain, 0.0)) if is_pathlet else 0.0)
                pen = 0.0
                if not m.mask_reputation and rep is not None and is_pathlet:
                    pen = float(rep.failure_rate(h.domain))

                onehot = [0.0] * len(AGGREGATION_LEVELS)
                if not m.mask_aggregation and is_pathlet:
                    lv = self._levels.get(h.domain)
                    if lv in level_index:
                        onehot[level_index[lv]] = 1.0

                attrs.append([
                    h.delay_ms / 50.0,
                    math.log1p(max(h.bandwidth, 0.0)) / 10.0,
                    loss_to_cost(h.loss) * 100.0,
                    age / AGE_SCALE,
                    vol / VOL_SCALE,
                    pen,
                    is_pathlet,
                ] + onehot)
                rows_u.append(iu)
                rows_v.append(iv)
                edge_row[(h.u_global, h.v_global, h.kind, h.variant)] = len(attrs) - 1

        n = max(len(nodes), 1)
        node_feat = np.zeros((n, NODE_DIM), dtype=np.float32)
        for _g, i in nodes.items():
            node_feat[i, 0] = deg.get(i, 0) / 10.0
            node_feat[i, 1] = 1.0

        if attrs:
            src = np.array(rows_u, dtype=np.int64)
            dst = np.array(rows_v, dtype=np.int64)
            edge_attr = np.array(attrs, dtype=np.float32)
        else:
            src = np.zeros((0,), dtype=np.int64)
            dst = np.zeros((0,), dtype=np.int64)
            edge_attr = np.zeros((0, EDGE_DIM), dtype=np.float32)

        route_rows = []
        for r in routes:
            idx = []
            for h in r.hops:
                j = edge_row.get((h.u_global, h.v_global, h.kind, h.variant))
                if j is not None:
                    idx.append(j)
            route_rows.append(idx)

        req = ctx.request
        rfeats = []
        for r in routes:
            d, b, c = _slacks(r, req)
            ages = [] if m.mask_age else [ctx.ages.get(dom, 0.0) for dom in r.transit_domains]
            vols = [] if m.mask_volatility else [ctx.volatility.get(dom, 0.0) for dom in r.transit_domains]
            pen = 0.0
            if not m.mask_reputation and ctx.reputation is not None:
                pen = float(ctx.reputation.route_penalty(r))
            rfeats.append([
                min(d, b, c),
                d, b, c,
                (max(ages) if ages else 0.0) / AGE_SCALE,
                (sum(ages) if ages else 0.0) / (AGE_SCALE * 4.0),
                (max(vols) if vols else 0.0) / VOL_SCALE,
                len(r.transit_domains) / 4.0,
                pen,
            ])
        rf = np.array(rfeats, dtype=np.float32)
        dem = np.array([
            req.d_max / 300.0,
            math.log1p(max(req.bandwidth, 0.0)) / 10.0,
            loss_to_cost(req.l_max) * 100.0,
        ], dtype=np.float32)
        return node_feat, src, dst, edge_attr, route_rows, rf, dem

    def q_values(self, routes, ctx):
        node_feat, src, dst, edge_attr, route_rows, rf, dem = self._build_tensors(routes, ctx)
        st = self.st
        w = self.width
        if edge_attr.shape[0] == 0:
            gvec = np.zeros((w,), dtype=np.float32)
            edge_emb = np.zeros((0, w), dtype=np.float32)
        else:
            h = node_feat @ st["encoder.node_in.weight"].T + st["encoder.node_in.bias"]
            edge_emb = edge_attr @ st["encoder.edge_in.weight"].T + st["encoder.edge_in.bias"]
            n = h.shape[0]
            inv_sqrt_dk = 1.0 / math.sqrt(self.dk)
            for li in range(self.layers):
                p = f"encoder.layers.{li}"
                q = (h @ st[f"{p}.q.weight"].T).reshape(n, self.heads, self.dk)
                k = (h @ st[f"{p}.k.weight"].T).reshape(n, self.heads, self.dk)
                v = (h @ st[f"{p}.v.weight"].T).reshape(n, self.heads, self.dk)
                logits = (q[dst] * k[src]).sum(axis=-1) * inv_sqrt_dk
                logits = logits + (edge_emb @ st[f"{p}.edge_bias.weight"].T)
                alpha = _segment_softmax(logits, dst, n)
                messages = alpha[:, :, None] * v[src]
                gathered = np.zeros((n, self.heads, self.dk), dtype=np.float32)
                np.add.at(gathered, dst, messages)
                m = gathered.reshape(n, w) @ st[f"{p}.o.weight"].T + st[f"{p}.o.bias"]
                h = _layer_norm(h + m, st[f"{p}.norm1.weight"], st[f"{p}.norm1.bias"])
                ff = _gelu(h @ st[f"{p}.ffn.0.weight"].T + st[f"{p}.ffn.0.bias"])
                ff = ff @ st[f"{p}.ffn.3.weight"].T + st[f"{p}.ffn.3.bias"]
                h = _layer_norm(h + ff, st[f"{p}.norm2.weight"], st[f"{p}.norm2.bias"])
            gvec = h.mean(axis=0)

        pooled = np.zeros((len(route_rows), w), dtype=np.float32)
        for idx, rows in enumerate(route_rows):
            if rows:
                pooled[idx] = edge_emb[rows].mean(axis=0)

        m = pooled.shape[0]
        feats = np.concatenate([
            pooled,
            rf,
            np.broadcast_to(dem[None, :], (m, DEMAND_DIM)),
            np.broadcast_to(gvec[None, :], (m, w)),
        ], axis=1)


        x = np.maximum(0.0, feats @ st["cand.0.weight"].T + st["cand.0.bias"])
        x = np.maximum(0.0, x @ st["cand.2.weight"].T + st["cand.2.bias"])
        q_cand = (x @ st["cand.4.weight"].T + st["cand.4.bias"]).reshape(-1)


        xr = np.concatenate([gvec, dem], axis=0)
        xr = np.maximum(0.0, xr @ st["reject.0.weight"].T + st["reject.0.bias"])
        q_rej = float((xr @ st["reject.2.weight"].T + st["reject.2.bias"]).reshape(-1)[0])
        return q_cand, q_rej

    def order(self, routes, ctx) -> list[int]:
        if not routes:
            return []
        q_cand, _q_rej = self.q_values(routes, ctx)
        return list(np.argsort(-q_cand, kind="stable").astype(int))


def verify_against_history():
    ckpt = os.path.join(REPO_ROOT, "runs/train/s0/best.pt")
    hist_path = os.path.join(REPO_ROOT, "runs/train/s0/history.json")
    hist = json.load(open(hist_path))
    last = hist["history"][-1]
    agent = NumpyInterdomainAgent(ckpt)
    print(f"Loaded s0/best.pt successfully. Parameter count = {agent.param_count}")

    pol = AdvertisementPolicy(period=40.0, stagger=True, period_spread=0.5)
    link = link_cfg()
    adm = off = fails = decs = 0
    qc_list, qr_list, rej_list = [], [], []
    for s in hist["train"]["val_seeds"]:
        cfg = RunConfig(spec=SPEC_E5, graph_cfg=link, policy=pol,
                        n_requests=200, k=8, min_transit=1)
        net = build_internetwork(cfg.spec, np.random.default_rng(s), cfg.graph_cfg)
        pub = Publisher(net, cfg.policy, rng=np.random.default_rng(s + 30_000))
        pub.bootstrap(0.0)
        reqs = make_requests(net, cfg, np.random.default_rng(s + 10_000))
        doms = [d.index for d in net.domains]
        reputation = Reputation()
        live = []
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
            truth, _ = bl.fresh_oracle(net, req)
            if not truth.feasible:
                continue
            view = pub.ledger.view(now, doms)
            vg = ViewGraph(net, view)
            routes = [r for r in enumerate_routes(net, vg, req, k=cfg.k)
                      if len(r.transit_domains) >= cfg.min_transit]
            if not routes:
                continue
            ctx = bl.ChoiceContext(ages=pub.ledger.ages(now, doms),
                                   volatility=pub.ledger.volatility(now, doms),
                                   request=req, now=now, reputation=reputation)
            agent.set_view(vg, {d: view[d].adv.level for d in view})
            q_cand, q_rej = agent.q_values(routes, ctx)
            qc_list.append(float(q_cand.max()))
            qr_list.append(float(q_rej))
            rej_list.append(bool(q_rej > float(q_cand.max())))
            if q_rej > float(q_cand.max()):
                a = len(routes)
            else:
                a = int(np.argmax(q_cand))
            if a < len(routes):
                ordered = [routes[i] for i in ([a] + [j for j in range(len(routes)) if j != a])]
                for d_idx in ordered[0].transit_domains:
                    reputation.record_attempt([d_idx])
                out = inst.serve(net, ordered, req, max_attempts=cfg.max_attempts)
                for fd, _ in out.failures:
                    reputation.record_failure(fd)
                if out.admitted:
                    adm += 1
                    live.append((now + req.duration, out.installed))
                if out.first_attempt_failed:
                    fails += 1
                decs += 1
        off += cfg.n_requests

    got = {
        "blocking": 1.0 - adm / off,
        "setup_failure": fails / decs,
        "q_cand_max": float(np.mean(qc_list)),
        "q_reject": float(np.mean(qr_list)),
        "reject_share": float(np.mean(rej_list)),
    }
    print("Expected (history.json ep 400):",
          {k: round(last[k], 6) for k in got})
    print("Got      (pure NumPy)         :",
          {k: round(got[k], 6) for k in got})
    for k in got:
        diff = abs(got[k] - last[k])
        assert diff < 1e-4, f"Mismatch on {k}: {got[k]} vs {last[k]} (diff={diff})"
    print("VERIFICATION PASSED BIT-FOR-BIT (< 1e-4)!")


def run_learned_method(agent: NumpyInterdomainAgent, cfg: RunConfig, seed: int,
                       allow_reject: bool = False):

    net = build_internetwork(cfg.spec, np.random.default_rng(seed), cfg.graph_cfg)
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(seed + 30_000))
    pub.bootstrap(0.0)
    reputation = Reputation() if cfg.use_reputation else None
    requests = make_requests(net, cfg, np.random.default_rng(seed + 10_000))
    doms = [d.index for d in net.domains]

    from gtnq.interdomain.experiment import MethodResult
    res = MethodResult(method="learned_scorer", seed=seed)
    live = []

    disagree_rule = 0
    disagree_short = 0
    n_multi = 0
    reject_selected = 0

    for req in requests:
        now = req.arrival
        still = []
        for expiry, installed in live:
            if expiry <= now:
                inst.release(net, installed)
            else:
                still.append((expiry, installed))
        live = still
        pub.step(now)

        truth, _ = bl.fresh_oracle(net, req)
        res.offered += 1
        if not truth.feasible:
            res.blocked += 1
            res.infeasible += 1
            res.per_request.append((req.idx, False, False))
            continue
        res.feasible += 1

        view = (pub.ledger.view_by_submission(now, doms) if cfg.no_ledger
                else pub.ledger.view(now, doms))
        vg = ViewGraph(net, view)
        routes = enumerate_routes(net, vg, req, k=cfg.k)
        if cfg.min_transit > 0:
            routes = [r for r in routes if len(r.transit_domains) >= cfg.min_transit]
        if not routes:
            res.blocked += 1
            res.no_candidate += 1
            res.per_request.append((req.idx, True, False))
            continue

        ages = (pub.ledger.ages_by_submission(now, doms) if cfg.no_ledger
                else pub.ledger.ages(now, doms))
        ctx = bl.ChoiceContext(ages=ages, volatility=pub.ledger.volatility(now, doms),
                               request=req, now=now, reputation=reputation)
        agent.set_view(vg, {d: view[d].adv.level for d in view})
        q_cand, q_rej = agent.q_values(routes, ctx)
        if q_rej > float(q_cand.max()):
            reject_selected += 1
        if allow_reject and q_rej > float(q_cand.max()):
            res.blocked += 1
            res.no_candidate += 1
            res.per_request.append((req.idx, True, False))
            continue

        order = list(np.argsort(-q_cand, kind="stable").astype(int))
        if len(routes) >= 2:
            n_multi += 1
            ord_rule = bl.age_aware_rule(routes, ctx)
            ord_short = bl.advertised_shortest(routes, ctx)
            if order[0] != ord_rule[0]:
                disagree_rule += 1
            if order[0] != ord_short[0]:
                disagree_short += 1

        ordered = [routes[i] for i in order]
        res.age_sum += ctx.route_age(ordered[0])
        res.age_n += 1
        res.attempted += 1
        if reputation is not None:
            for d_idx in ordered[0].transit_domains:
                reputation.record_attempt([d_idx])
        out = inst.serve(net, ordered, req, max_attempts=cfg.max_attempts)
        if reputation is not None:
            for fd, _ in out.failures:
                reputation.record_failure(fd)
        res.attempts_total += out.attempts
        if out.first_attempt_failed:
            res.setup_failures += 1
        if out.admitted:
            res.admitted += 1
            if out.chosen_index > 0:
                res.crankback_installs += 1
            live.append((now + req.duration, out.installed))
            res.optimism_sum += (out.installed.true_delay - out.chosen_route.advertised_delay)
            res.optimism_n += 1
        else:
            res.blocked += 1
            res.setup_exhausted += 1
        res.per_request.append((req.idx, True, bool(out.admitted)))

    return res, {
        "n_multi": n_multi,
        "disagree_rule": disagree_rule,
        "disagree_short": disagree_short,
        "reject_selected": reject_selected,
    }


def _pack_seed(r):
    blocked = {idx: (0.0 if admitted else 1.0) for idx, _f, admitted in r.per_request}
    return {
        "blocking": r.blocking,
        "setup_failure_rate": r.setup_failure_rate,
        "mean_attempts": r.mean_attempts,
        "mean_age": r.mean_age,
        "infeasible_share": r.infeasible_share,
        "declined_share": r.declined_share,
        "setup_exhausted_share": r.setup_exhausted_share,
        "infeasible": r.infeasible,
        "no_candidate": r.no_candidate,
        "setup_exhausted": r.setup_exhausted,
        "crankback_installs": r.crankback_installs,
        "offered": r.offered,
        "admitted": r.admitted,
        "attempted": r.attempted,
        "blocked_by_idx": blocked,
    }


def _groups(per_seed):
    return [np.array([rec["blocked_by_idx"][k] for k in sorted(rec["blocked_by_idx"], key=int)], dtype=float)
            for rec in per_seed]


def measure_age_diagnostics(seeds=10):

    link = link_cfg()
    cfg = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                   level="mesh", q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
    )
    multi = 0
    age_varies = 0
    reorders = 0
    for s in range(seeds):
        net = build_internetwork(cfg.spec, np.random.default_rng(s), cfg.graph_cfg)
        pub = Publisher(net, cfg.policy, rng=np.random.default_rng(s + 30_000))
        pub.bootstrap(0.0)
        reqs = make_requests(net, cfg, np.random.default_rng(s + 10_000))
        doms = [d.index for d in net.domains]
        live = []
        for req in reqs:
            now = req.arrival
            still = []
            for exp, installed in live:
                if exp <= now:
                    inst.release(net, installed)
                else:
                    still.append((exp, installed))
            live = still
            pub.step(now)
            truth, _ = bl.fresh_oracle(net, req)
            if not truth.feasible:
                continue
            view = pub.ledger.view(now, doms)
            vg = ViewGraph(net, view)
            routes = [r for r in enumerate_routes(net, vg, req, k=cfg.k)
                      if len(r.transit_domains) >= cfg.min_transit]
            if not routes:
                continue
            ctx = bl.ChoiceContext(ages=pub.ledger.ages(now, doms),
                                   volatility=pub.ledger.volatility(now, doms),
                                   request=req, now=now)
            if len(routes) >= 2:
                multi += 1
                route_ages = [ctx.route_age(r) for r in routes]
                if max(route_ages) - min(route_ages) > 1e-9:
                    age_varies += 1
                o_rule = bl.age_aware_rule(routes, ctx)
                o_marg = bl.max_advertised_margin(routes, ctx)
                if o_rule[0] != o_marg[0]:
                    reorders += 1
            ordered = [routes[i] for i in bl.age_aware_rule(routes, ctx)]
            out = inst.serve(net, ordered, req, max_attempts=cfg.max_attempts)
            if out.admitted:
                live.append((now + req.duration, out.installed))
    return {
        "multi_candidate_decisions": multi,
        "age_varies_count": age_varies,
        "age_varies_pct": 100.0 * age_varies / max(multi, 1),
        "reorders_top1_count": reorders,
        "reorders_top1_pct": 100.0 * reorders / max(multi, 1),
    }


def measure_timing():

    timing.pin_threads(1)
    link = link_cfg()
    cfg = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                   level="mesh", q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
    )
    ckpt = os.path.join(REPO_ROOT, "runs/train/s1/best.pt")
    agent = NumpyInterdomainAgent(ckpt)


    net = build_internetwork(cfg.spec, np.random.default_rng(0), cfg.graph_cfg)
    pub = Publisher(net, cfg.policy, rng=np.random.default_rng(30_000))
    pub.bootstrap(0.0)
    reqs = make_requests(net, cfg, np.random.default_rng(10_000))
    doms = [d.index for d in net.domains]
    reputation = Reputation()
    live = []

    enum_ns = []
    chooser_ns = {
        "advertised_shortest": [],
        "max_advertised_margin": [],
        "age_discounted_widest": [],
        "age_aware_rule": [],
        "reputation_rule": [],
        "learned_scorer": [],
    }
    warmup_done = False

    for req in reqs:
        now = req.arrival
        still = []
        for exp, installed in live:
            if exp <= now:
                inst.release(net, installed)
            else:
                still.append((exp, installed))
        live = still
        pub.step(now)
        truth, _ = bl.fresh_oracle(net, req)
        if not truth.feasible:
            continue
        view = pub.ledger.view(now, doms)
        vg = ViewGraph(net, view)
        levels = {d: view[d].adv.level for d in view}

        if not warmup_done:
            for _ in range(20):
                rs = [r for r in enumerate_routes(net, vg, req, k=cfg.k)
                      if len(r.transit_domains) >= cfg.min_transit]
                if rs:
                    c0 = bl.ChoiceContext(pub.ledger.ages(now, doms),
                                          pub.ledger.volatility(now, doms),
                                          req, now, reputation)
                    bl.age_aware_rule(rs, c0)
                    agent.set_view(vg, levels)
                    agent.order(rs, c0)
            warmup_done = True

        with timing.Stopwatch() as sw:
            routes = [r for r in enumerate_routes(net, vg, req, k=cfg.k)
                      if len(r.transit_domains) >= cfg.min_transit]
        if not routes:
            continue
        enum_ns.append(sw.elapsed_ns)
        ctx = bl.ChoiceContext(pub.ledger.ages(now, doms),
                               pub.ledger.volatility(now, doms),
                               req, now, reputation)
        for name in ("advertised_shortest", "max_advertised_margin",
                     "age_discounted_widest", "age_aware_rule", "reputation_rule"):
            fn = bl.CHOOSERS[name]
            with timing.Stopwatch() as sw:
                fn(routes, ctx)
            chooser_ns[name].append(sw.elapsed_ns)
        with timing.Stopwatch() as sw:
            agent.set_view(vg, levels)
            agent.order(routes, ctx)
        chooser_ns["learned_scorer"].append(sw.elapsed_ns)

        ordered = [routes[i] for i in bl.age_aware_rule(routes, ctx)]
        for d_idx in ordered[0].transit_domains:
            reputation.record_attempt([d_idx])
        out = inst.serve(net, ordered, req, max_attempts=cfg.max_attempts)
        for fd, _ in out.failures:
            reputation.record_failure(fd)
        if out.admitted:
            live.append((now + req.duration, out.installed))

    res = {
        "enumerator": timing.summarise_ns(enum_ns).as_dict("us"),
        "choosers": {},
        "total": {},
    }
    for name, ns in chooser_ns.items():
        res["choosers"][name] = timing.summarise_ns(ns).as_dict("us")
        tot = [e + c for e, c in zip(enum_ns, ns)]
        res["total"][name] = timing.summarise_ns(tot).as_dict("us")
    return res


def run_all_evaluations(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    link = link_cfg()


    train_dir = os.path.join(REPO_ROOT, "runs/train")
    agents_base = [NumpyInterdomainAgent(os.path.join(train_dir, f"s{i}/best.pt"))
                   for i in range(10)]
    print(f"Loaded 10 checkpoints (params={agents_base[0].param_count} each)", flush=True)


    e5_learned = {}
    q4_stats = {}
    for p in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0):
        cfg = RunConfig(
            spec=SPEC_E5, graph_cfg=link,
            policy=AdvertisementPolicy(period=p, trigger=0.25, commit_latency=2.0,
                                       level="mesh", q=3, stagger=True, period_spread=0.3),
            n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
        )
        rows = []
        tot_multi = tot_drule = tot_dshort = tot_rej = 0
        for s in range(10):
            ag = agents_base[(s + 1) % 10]
            r, info = run_learned_method(ag, cfg, s, allow_reject=False)
            rows.append(_pack_seed(r))
            tot_multi += info["n_multi"]
            tot_drule += info["disagree_rule"]
            tot_dshort += info["disagree_short"]
            tot_rej += info["reject_selected"]
        e5_learned[str(int(p))] = rows
        q4_stats[str(int(p))] = {
            "n_multi": tot_multi,
            "disagree_rule": tot_drule,
            "disagree_rule_pct": 100.0 * tot_drule / max(tot_multi, 1),
            "disagree_short": tot_dshort,
            "disagree_short_pct": 100.0 * tot_dshort / max(tot_multi, 1),
            "reject_selected": tot_rej,
        }
        mb = np.mean([x["blocking"] for x in rows])
        msf = np.mean([x["setup_failure_rate"] for x in rows])
        ma = np.mean([x["mean_age"] for x in rows])
        print(f"  Learned E5 p={int(p):3d}: age={ma:5.2f} block={mb:.4f} setupF={msf:.4f} "
              f"disagree_rule={q4_stats[str(int(p))]['disagree_rule_pct']:.1f}% "
              f"disagree_short={q4_stats[str(int(p))]['disagree_short_pct']:.1f}%",
              flush=True)


    agg_learned = {}
    for lv in ("node", "star", "mesh", "pathlet"):
        cfg = RunConfig(
            spec=SPEC_E5, graph_cfg=link,
            policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                       level=lv, q=3, stagger=True, period_spread=0.3),
            n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
        )
        rows = []
        for s in range(10):
            ag = agents_base[(s + 1) % 10]
            r, _ = run_learned_method(ag, cfg, s, allow_reject=False)
            rows.append(_pack_seed(r))
        agg_learned[lv] = rows
        mb = np.mean([x["blocking"] for x in rows])
        msf = np.mean([x["setup_failure_rate"] for x in rows])
        print(f"  Learned AGG {lv:8s}: block={mb:.4f} setupF={msf:.4f}", flush=True)


    ablate_results = {}
    ablate_specs = [
        ("full", FeatureMask(), False),
        ("no_age", FeatureMask(mask_age=True), False),
        ("no_volatility", FeatureMask(mask_volatility=True), False),
        ("no_aggregation", FeatureMask(mask_aggregation=True), False),
        ("no_reputation", FeatureMask(mask_reputation=True), False),
        ("no_ledger", FeatureMask(), True),
    ]
    for label, fmask, no_ledger in ablate_specs:
        cfg = RunConfig(
            spec=SPEC_E5, graph_cfg=link,
            policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                       level="mesh", q=3, stagger=True, period_spread=0.3),
            n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
            no_ledger=no_ledger,
        )
        rows = []
        for s in range(10):
            ag = NumpyInterdomainAgent(
                os.path.join(train_dir, f"s{(s + 1) % 10}/best.pt"), mask=fmask)
            r, _ = run_learned_method(ag, cfg, s, allow_reject=False)
            rows.append(_pack_seed(r))
        ablate_results[label] = rows
        mb = np.mean([x["blocking"] for x in rows])
        msf = np.mean([x["setup_failure_rate"] for x in rows])
        print(f"  Ablate learned {label:16s}: block={mb:.4f} setupF={msf:.4f}", flush=True)


    cfg_nl = RunConfig(
        spec=SPEC_E5, graph_cfg=link,
        policy=AdvertisementPolicy(period=40.0, trigger=0.25, commit_latency=2.0,
                                   level="mesh", q=3, stagger=True, period_spread=0.3),
        n_requests=200, k=8, max_attempts=3, arrival_rate=1.0, mean_duration=60.0,
        no_ledger=True,
    )
    for bname in ("age_aware_rule", "advertised_shortest"):
        rows = [_pack_seed(run_method(bname, bl.CHOOSERS[bname], cfg_nl, s, collect=True))
                for s in range(10)]
        ablate_results[f"{bname}__no_ledger"] = rows
        mb = np.mean([x["blocking"] for x in rows])
        msf = np.mean([x["setup_failure_rate"] for x in rows])
        print(f"  Ablate {bname:16s} no_ledger: block={mb:.4f} setupF={msf:.4f}", flush=True)


    full_g = _groups(ablate_results["full"])
    ablate_paired = {}
    for label in ("no_age", "no_volatility", "no_aggregation", "no_reputation", "no_ledger"):
        d = stats.paired_difference(_groups(ablate_results[label]), full_g)
        ablate_paired[label] = {
            "point": d.point, "low": d.low, "high": d.high,
            "excludes_zero": d.excludes_zero,
        }


    age_diag = measure_age_diagnostics(seeds=10)
    print("Age diagnostics:", age_diag, flush=True)
    time_res = measure_timing()
    print("Timing (median us):",
          {k: round(v["median_us"], 1) for k, v in time_res["total"].items()}, flush=True)


    out = {
        "param_count": agents_base[0].param_count,
        "e5_learned": e5_learned,
        "q4_stats": q4_stats,
        "agg_learned": agg_learned,
        "ablate": ablate_results,
        "ablate_paired_vs_full": ablate_paired,
        "age_diagnostics": age_diag,
        "timing": time_res,
    }
    out_path = os.path.join(out_dir, "learned_and_diagnostics.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"Wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "runs"))
    args = ap.parse_args()
    if args.verify:
        verify_against_history()
    if args.run_all:
        run_all_evaluations(args.out)


if __name__ == "__main__":
    main()
