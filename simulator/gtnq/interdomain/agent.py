from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from ..agent.encoder import EncoderConfig, GraphEncoder
from ..qos import loss_to_cost
from .pathlet import AGGREGATION_LEVELS


NODE_DIM = 4
EDGE_DIM = 7 + len(AGGREGATION_LEVELS)
ROUTE_DIM = 9
DEMAND_DIM = 3

AGE_SCALE = 50.0
VOL_SCALE = 1.0


@dataclass
class AgentConfig:
    width: int = 64
    layers: int = 3
    heads: int = 4
    dropout: float = 0.0
    candidates: int = 8
    gamma: float = 0.90
    lr: float = 3e-4
    target_period: int = 200
    reject_bias: float = -0.5

    def encoder(self) -> EncoderConfig:
        return EncoderConfig(node_dim=NODE_DIM, edge_dim=EDGE_DIM,
                             width=self.width, layers=self.layers,
                             heads=self.heads, dropout=self.dropout)


def _slacks(route, req):

    d = ((req.d_max - route.advertised_delay) / req.d_max
         if req.d_max > 0 else 0.0)
    b = ((route.advertised_bandwidth - req.bandwidth) / req.bandwidth
         if req.bandwidth > 0 else 0.0)
    c_max = loss_to_cost(req.l_max)
    c = ((c_max - route.advertised_loss_cost) / c_max if c_max > 0 else 0.0)
    return d, b, c


@dataclass
class GraphTensors:
    node_feat: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    index_of: dict = field(default_factory=dict)
    edge_row: dict = field(default_factory=dict)


def build_graph_tensors(view_graph, ctx, levels) -> GraphTensors:

    nodes: dict[int, int] = {}
    rows_u, rows_v, attrs = [], [], []
    edge_row: dict = {}
    deg: dict[int, int] = {}

    level_index = {lv: i for i, lv in enumerate(AGGREGATION_LEVELS)}
    rep = ctx.reputation

    for u, hops in view_graph.out.items():
        for h in hops:
            for g in (h.u_global, h.v_global):
                if g not in nodes:
                    nodes[g] = len(nodes)
            iu, iv = nodes[h.u_global], nodes[h.v_global]
            deg[iu] = deg.get(iu, 0) + 1
            deg[iv] = deg.get(iv, 0) + 1

            is_pathlet = 1.0 if h.kind == "pathlet" else 0.0
            age = float(ctx.ages.get(h.domain, 0.0)) if is_pathlet else 0.0
            vol = float(ctx.volatility.get(h.domain, 0.0)) if is_pathlet else 0.0
            pen = 0.0
            if rep is not None and is_pathlet:
                pen = float(rep.failure_rate(h.domain))

            onehot = [0.0] * len(AGGREGATION_LEVELS)
            if is_pathlet:
                lv = levels.get(h.domain)
                if lv in level_index:
                    onehot[level_index[lv]] = 1.0

            attrs.append([
                h.delay_ms / 50.0,
                np.log1p(max(h.bandwidth, 0.0)) / 10.0,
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
    node_feat = torch.zeros((n, NODE_DIM), dtype=torch.float32)
    for g, i in nodes.items():
        node_feat[i, 0] = deg.get(i, 0) / 10.0
        node_feat[i, 1] = 1.0
    if not attrs:
        return GraphTensors(node_feat, torch.zeros((2, 0), dtype=torch.long),
                            torch.zeros((0, EDGE_DIM), dtype=torch.float32),
                            nodes, edge_row)

    edge_index = torch.tensor([rows_u, rows_v], dtype=torch.long)
    edge_attr = torch.tensor(attrs, dtype=torch.float32)
    return GraphTensors(node_feat, edge_index, edge_attr, nodes, edge_row)


def route_features(route, ctx) -> list[float]:

    req = ctx.request
    d, b, c = _slacks(route, req)
    ages = [ctx.ages.get(dom, 0.0) for dom in route.transit_domains]
    vols = [ctx.volatility.get(dom, 0.0) for dom in route.transit_domains]
    pen = 0.0
    if ctx.reputation is not None:
        pen = float(ctx.reputation.route_penalty(route))
    return [
        min(d, b, c),
        d, b, c,
        (max(ages) if ages else 0.0) / AGE_SCALE,
        (sum(ages) if ages else 0.0) / (AGE_SCALE * 4),
        (max(vols) if vols else 0.0) / VOL_SCALE,
        len(route.transit_domains) / 4.0,
        pen,
    ]


def demand_features(req) -> list[float]:
    return [req.d_max / 300.0,
            np.log1p(max(req.bandwidth, 0.0)) / 10.0,
            loss_to_cost(req.l_max) * 100.0]


def _mlp(sizes, dropout=0.0):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class InterdomainQNet(nn.Module):


    def __init__(self, cfg: AgentConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = GraphEncoder(cfg.encoder())
        w = cfg.width
        self.cand = _mlp([w + ROUTE_DIM + DEMAND_DIM + w, w, w // 2, 1],
                         cfg.dropout)
        self.reject = _mlp([w + DEMAND_DIM, w // 2, 1], cfg.dropout)
        with torch.no_grad():
            self.reject[-1].bias.fill_(cfg.reject_bias)

    def forward(self, gt: GraphTensors, route_rows, route_feats, demand):

        if gt.edge_attr.shape[0] == 0:
            gvec = torch.zeros(self.cfg.width)
            edge_emb = torch.zeros((0, self.cfg.width))
        else:
            _h, edge_emb, gvec = self.encoder(gt.node_feat, gt.edge_index,
                                              gt.edge_attr)
        pooled = []
        for rows in route_rows:
            if rows:
                pooled.append(edge_emb[torch.tensor(rows, dtype=torch.long)].mean(0))
            else:
                pooled.append(torch.zeros(self.cfg.width))
        pooled = torch.stack(pooled) if pooled else torch.zeros((0, self.cfg.width))
        m = pooled.shape[0]
        feats = torch.cat([pooled,
                           route_feats,
                           demand.unsqueeze(0).expand(m, -1),
                           gvec.unsqueeze(0).expand(m, -1)], dim=1)
        q_cand = self.cand(feats).squeeze(-1)
        q_rej = self.reject(torch.cat([gvec, demand]).unsqueeze(0)).squeeze()
        return q_cand, q_rej


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class InterdomainAgent:


    def __init__(self, cfg: AgentConfig | None = None, checkpoint: str | None = None):
        self.cfg = cfg or AgentConfig()
        self.net = InterdomainQNet(self.cfg)
        self.net.eval()
        self._levels: dict = {}
        if checkpoint:
            self.load(checkpoint)


    def save(self, path: str) -> None:
        torch.save({"cfg": self.cfg.__dict__,
                    "state": self.net.state_dict()}, path)

    def load(self, path: str) -> None:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.cfg = AgentConfig(**blob["cfg"])
        self.net = InterdomainQNet(self.cfg)
        self.net.load_state_dict(blob["state"])
        self.net.eval()

    def set_view(self, view_graph, levels) -> None:

        self._view_graph = view_graph
        self._levels = levels


    def tensors(self, routes, ctx):
        gt = build_graph_tensors(self._view_graph, ctx, self._levels)
        rows = []
        for r in routes:
            idx = []
            for h in r.hops:
                key = (h.u_global, h.v_global, h.kind, h.variant)
                j = gt.edge_row.get(key)
                if j is not None:
                    idx.append(j)
            rows.append(idx)
        rf = torch.tensor([route_features(r, ctx) for r in routes],
                          dtype=torch.float32)
        dem = torch.tensor(demand_features(ctx.request), dtype=torch.float32)
        return gt, rows, rf, dem

    def q_values(self, routes, ctx):
        gt, rows, rf, dem = self.tensors(routes, ctx)
        with torch.no_grad():
            q_cand, q_rej = self.net(gt, rows, rf, dem)
        return q_cand, q_rej

    def order(self, routes, ctx) -> list[int]:

        if not routes:
            return []
        q_cand, _q_rej = self.q_values(routes, ctx)
        return list(np.argsort(-q_cand.numpy(), kind="stable").astype(int))
