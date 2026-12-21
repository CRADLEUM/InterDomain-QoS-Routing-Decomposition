from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.run_paperb_rev2 import BASE_SPEC, load_link_cfg
import run_paperb_rev4 as rev4
from gtnq.graph import A_BW_FREE, A_DELAY
from gtnq.interdomain import experiment, install, ledger, pathlet, routing
from gtnq.interdomain import baselines as bl

SEED = 70006
LINK = load_link_cfg()


def short_cfg(**kw):
    pol = dict(level="mesh", q=3, period=40.0, trigger_mode="drift_symmetric",
               commit_latency=2.0, stagger=True, period_spread=0.3)
    pol.update(kw.pop("policy", {}))
    base = dict(spec=BASE_SPEC, graph_cfg=LINK,
                policy=ledger.AdvertisementPolicy(**pol),
                n_requests=300, warmup_requests=60)
    base.update(kw)
    return experiment.RunConfig(**base)


def run(method="advertised_shortest", seed=SEED, **kw):
    return experiment.run_method(method, bl.CHOOSERS.get(method), short_cfg(**kw), seed)


def fresh_net(seed=SEED, spec=BASE_SPEC):
    return experiment.build_internetwork(spec, np.random.default_rng(seed), LINK)


class AdvertisementRecords(unittest.TestCase):

    def test_rows_reproduce_published_triples(self):
        net = fresh_net()
        for level in ("mesh", "mesh_eligible", "mesh_widest", "pathlet", "fastwide"):
            for d in net.domains[:4]:
                adv = pathlet.advertise(d, seq=1, level=level, q=3)
                for p in adv.pathlets:
                    rows = list(adv.paths[(p.u, p.v, p.variant)])
                    self.assertAlmostEqual(float(d.graph.edge_attr[rows, A_DELAY].sum()),
                                           p.delay_ms, places=9)
                    self.assertAlmostEqual(float(d.graph.edge_attr[rows, A_BW_FREE].min()),
                                           p.bandwidth, places=9)
                    self.assertTrue(0.0 <= adv.util[(p.u, p.v, p.variant)] <= 1.0)

    def test_summaries_record_pair_crossings(self):
        net = fresh_net()
        for level in ("node", "star"):
            adv = pathlet.advertise(net.domains[0], seq=1, level=level)
            self.assertEqual(set((u, v) for u, v, _ in adv.paths), set(adv.exact))
            self.assertEqual(len(adv.util), len(adv.pathlets))


class Fastwide(unittest.TestCase):

    def test_invariants(self):
        net = fresh_net()
        rng = np.random.default_rng(1)
        for d in net.domains:
            rows = rng.choice(d.graph.num_edges, size=d.graph.num_edges // 3, replace=False)
            for r in rows:
                d.graph.reserve([int(r)], float(d.graph.edge_attr[r, A_BW_FREE]) * 0.9)
        n_split = 0
        for d in net.domains:
            for beta in (20.0, 40.0):
                fw = pathlet.advertise(d, seq=1, level="fastwide", beta=beta)
                wide = pathlet.advertise(d, seq=1, level="mesh_widest")
                for (u, v) in fw.exact:
                    got = fw.for_pair(u, v)
                    self.assertTrue(1 <= len(got) <= 2)
                    w = wide.for_pair(u, v)[0]
                    self.assertAlmostEqual(max(p.bandwidth for p in got), w.bandwidth)
                    fast = [p for p in got if p.variant == 0]
                    if fast:
                        self.assertGreaterEqual(fast[0].bandwidth, beta - 1e-9)
                        self.assertLessEqual(fast[0].delay_ms, min(p.delay_ms for p in got) + 1e-12)
                    n_split += len(got) == 2
        self.assertGreater(n_split, 0, "fast and wide never differ: test is vacuous")


class FailureCauses(unittest.TestCase):

    def test_candidate_length_histogram(self):
        r = run(policy=dict(level="pathlet"))
        n = sum(r.cand_len_hist.values())
        self.assertEqual(n, r.offered)
        self.assertEqual(r.cand_len_hist.get(0, 0), r.no_candidate)
        self.assertLessEqual(max(r.cand_len_hist), 8)
        rec = rev4.serialize(r)
        self.assertEqual(sum(rec["cand_len_hist"]), r.offered)

    def test_counts_add_up(self):
        r = run(policy=dict(level="mesh_eligible"))
        self.assertGreater(r.setup_failures, 0)
        self.assertEqual(sum(r.first_fail_kinds.values()), r.setup_failures)
        self.assertEqual(sum(r.all_fail_kinds.values()), r.attempts_total - r.admitted)
        self.assertTrue(set(r.all_fail_kinds) <= set(install.FAILURE_KINDS))
        self.assertEqual(r.all_fail_kinds.get("endpoint", 0), 0)

    def _first_route(self, net, pub, seed=SEED):
        cfg = short_cfg()
        reqs = experiment.make_requests(net, cfg, np.random.default_rng(seed + 10_000))
        vg = routing.ViewGraph(net, pub.ledger.view(0.0, [d.index for d in net.domains]))
        for req in reqs:
            routes = routing.enumerate_routes(net, vg, req, k=8)
            for rt in routes:
                if rt.transit_domains:
                    return req, rt
        self.fail("no transit route found")

    def test_delay_promise_and_bandwidth(self):
        net = fresh_net()
        pub = ledger.Publisher(net, ledger.AdvertisementPolicy(level="mesh"))
        pub.bootstrap(0.0)
        req, rt = self._first_route(net, pub)
        i = next(i for i, h in enumerate(rt.hops) if h.kind == "pathlet")
        before = net.total_free()
        tight = replace(rt, hops=rt.hops[:i] + [replace(rt.hops[i], delay_ms=1e-6)]
                        + rt.hops[i + 1:])
        res = install.attempt(net, tight, req)
        self.assertFalse(res.ok)
        self.assertEqual(res.cause, "delay_promise")
        big = replace(req, bandwidth=1e6)
        res = install.attempt(net, rt, big)
        self.assertFalse(res.ok)
        self.assertIn(res.cause, ("bandwidth", "link_bandwidth", "endpoint"))
        self.assertAlmostEqual(net.total_free(), before, places=6)


class InstallerModes(unittest.TestCase):

    def setUp(self):
        self.net = fresh_net()
        self.pub = ledger.Publisher(self.net, ledger.AdvertisementPolicy(level="pathlet", q=3))
        self.pub.bootstrap(0.0)
        self.req, self.rt = FailureCauses._first_route(self, self.net, self.pub)

    def test_advertised_path_installs_the_published_crossing(self):
        before = self.net.total_free()
        res = install.attempt(self.net, self.rt, self.req, mode="advertised_path",
                              crossing=self.pub.crossing)
        self.assertTrue(res.ok, res.reason)
        for h in self.rt.hops:
            if h.kind != "pathlet":
                continue
            _, u = self.net.to_local(h.u_global)
            _, v = self.net.to_local(h.v_global)
            want = list(self.pub.crossing(h.domain, h.seq, u, v, h.variant))
            got = [rows for dom, rows, _ in res.installed.reservations if dom == h.domain]
            self.assertEqual(got, [want])
        install.release(self.net, res.installed)
        self.assertAlmostEqual(self.net.total_free(), before, places=6)

    def test_advertised_path_fails_when_crossing_is_full(self):
        h = next(h for h in self.rt.hops if h.kind == "pathlet")
        _, u = self.net.to_local(h.u_global)
        _, v = self.net.to_local(h.v_global)
        rows = list(self.pub.crossing(h.domain, h.seq, u, v, h.variant))
        g = self.net.domains[h.domain].graph
        r0 = rows[0]
        g.reserve([r0], float(g.edge_attr[r0, A_BW_FREE]))
        res = install.attempt(self.net, self.rt, self.req, mode="advertised_path",
                              crossing=self.pub.crossing)
        self.assertFalse(res.ok)
        self.assertEqual(res.cause, "bandwidth")

    def test_end_to_end_ignores_per_domain_promise(self):
        i = next(i for i, h in enumerate(self.rt.hops) if h.kind == "pathlet")
        tight = replace(self.rt, hops=self.rt.hops[:i]
                        + [replace(self.rt.hops[i], delay_ms=1e-6)] + self.rt.hops[i + 1:])
        self.assertEqual(install.attempt(self.net, tight, self.req).cause, "delay_promise")
        res = install.attempt(self.net, tight, self.req, mode="end_to_end")
        self.assertTrue(res.ok, res.reason)
        self.assertLessEqual(res.installed.true_delay, self.req.d_max + 1e-9)
        install.release(self.net, res.installed)

    def test_modes_run_end_to_end(self):
        for mode in install.INSTALLER_MODES:
            r = run(installer=mode, policy=dict(level="pathlet"))
            self.assertEqual(r.post_install_violations, 0)
            self.assertEqual(r.offered, 240)


class Triggers(unittest.TestCase):

    def _adv(self, bw, util, delay=10.0, loss=0.001):
        p = pathlet.Pathlet(0, 1, 2, delay, bw, loss, 1, "mesh", 0)
        return pathlet.Advertisement(0, 1, "mesh", [p], util={(1, 2, 0): util})

    def test_band_edges(self):
        pub = ledger.Publisher(fresh_net(), ledger.AdvertisementPolicy(trigger_mode="band"))
        same = pub._band_changed(self._adv(50.0, 0.10), self._adv(30.0, 0.45))
        self.assertFalse(same)
        self.assertTrue(pub._band_changed(self._adv(50.0, 0.45), self._adv(30.0, 0.55)))
        self.assertTrue(pub._band_changed(self._adv(5.0, 0.95), self._adv(0.0, 1.0)))
        self.assertTrue(pub._band_changed(self._adv(0.0, 1.0), self._adv(5.0, 0.95)))

    def test_band_and_drift_delay_runs(self):
        base = run(policy=dict(level="mesh_eligible"))
        band = run(policy=dict(level="mesh_eligible", trigger_mode="band"))
        self.assertGreater(band.pub_trigger_updates, 0)
        self.assertNotEqual(band.pub_updates, base.pub_updates)
        dd = run(policy=dict(level="mesh_eligible", drift_delay=0.0))
        self.assertGreaterEqual(dd.pub_trigger_updates, base.pub_trigger_updates)

    def test_delay_drift_detects_same_bandwidth_change(self):
        pol = ledger.AdvertisementPolicy(drift_delay=0.10)
        pub = ledger.Publisher(fresh_net(), pol)
        self.assertTrue(pub._delay_or_loss_moved(self._adv(50.0, 0.1, delay=10.0),
                                                 self._adv(50.0, 0.1, delay=12.0)))
        self.assertFalse(pub._delay_or_loss_moved(self._adv(50.0, 0.1, delay=10.0),
                                                  self._adv(50.0, 0.1, delay=10.5)))

    def test_unknown_mode_rejected(self):
        pub = ledger.Publisher(fresh_net(), ledger.AdvertisementPolicy(trigger_mode="drift"))
        pub.bootstrap(0.0)
        with self.assertRaises(ValueError):
            pub.step(1.0)


class FreshReference(unittest.TestCase):

    def test_zero_age_and_counts(self):
        r = run(fresh_view=True, policy=dict(level="mesh"))
        self.assertEqual(r.mean_age, 0.0)
        self.assertEqual(r.offered, 240)
        self.assertEqual(r.post_install_violations, 0)
        self.assertGreater(r.fresh_view_time_s, 0.0)

    def test_rejected_combinations(self):
        for kw in (dict(no_ledger=True), dict(installer="advertised_path")):
            with self.assertRaises(ValueError):
                run(fresh_view=True, **kw)


class Search(unittest.TestCase):

    def test_flag_matches_direct_call(self):
        net = fresh_net()
        pub = ledger.Publisher(net, ledger.AdvertisementPolicy(level="pathlet", q=3))
        pub.bootstrap(0.0)
        vg = routing.ViewGraph(net, pub.ledger.view(0.0, list(range(12))))
        req = experiment.make_requests(net, short_cfg(), np.random.default_rng(SEED + 10_000))[33]
        aware = routing.enumerate_routes(net, vg, req, k=8, bandwidth_dominance=True)
        self.assertEqual(len(aware), 4)
        r_base = run(policy=dict(level="pathlet"))
        r_aware = run(bandwidth_dominance=True, policy=dict(level="pathlet"))
        self.assertNotEqual((r_base.blocked, r_base.setup_failures),
                            (r_aware.blocked, r_aware.setup_failures))

    def test_max_domains_bounds_routes(self):
        net = fresh_net()
        pub = ledger.Publisher(net, ledger.AdvertisementPolicy(level="mesh"))
        pub.bootstrap(0.0)
        vg = routing.ViewGraph(net, pub.ledger.view(0.0, list(range(12))))
        for req in experiment.make_requests(net, short_cfg(), np.random.default_rng(1))[:40]:
            for cap in (3, 4):
                for r in routing.enumerate_routes(net, vg, req, k=8, max_domains=cap):
                    self.assertLessEqual(len(r.domains), cap)


class Topologies(unittest.TestCase):

    def test_named_and_scaled(self):
        net = fresh_net(spec=rev4.topology_spec("usnet24"))
        self.assertEqual(net.n_domains, 24)
        self.assertEqual(len(net.links), 43)
        self.assertTrue(net.connected())
        for name, n in (("net24", 24), ("net48", 48)):
            net = fresh_net(spec=rev4.topology_spec(name))
            self.assertEqual(net.n_domains, n)
            self.assertTrue(net.connected())
        with self.assertRaises(ValueError):
            fresh_net(spec=dict(rev4.topology_spec("usnet24"), domains=12))


class Runner(unittest.TestCase):

    def test_refuses_rev2_and_overwrite(self):
        saved = dict(rev4.OPTIONS)
        try:
            rev4.OPTIONS["out"] = str(ROOT / "runs" / "paperb_rev2")
            with self.assertRaises(SystemExit):
                rev4._out_path("x.json")
            rev4.OPTIONS["out"] = str(ROOT / "runs" / "paperb_rev2" / "sub")
            with self.assertRaises(SystemExit):
                rev4._out_path("x.json")
            with tempfile.TemporaryDirectory() as tmp:
                rev4.OPTIONS["out"] = tmp
                rev4.save_json("a.json", {"results": {}})
                with self.assertRaises(FileExistsError):
                    rev4.save_json("a.json", {"results": {}})
                meta = json.loads((Path(tmp) / "a.json").read_text())["meta"]
                self.assertIn("gtnq/interdomain/ledger.py", meta["sha256"])
        finally:
            rev4.OPTIONS.clear()
            rev4.OPTIONS.update(saved)

    def test_task_defaults_are_old_behaviour(self):
        t = rev4.make_task("k", "advertised_shortest", 70000, LINK)
        self.assertEqual(t["run_cfg"]["installer"], "per_domain_promise")
        self.assertFalse(t["run_cfg"]["bandwidth_dominance"])
        self.assertFalse(t["run_cfg"]["fresh_view"])
        self.assertEqual(t["run_cfg"]["max_domains"], 6)
        self.assertEqual(t["run_cfg"]["arrival_rate"], 1.0)
        self.assertIsNone(t["policy"]["drift_delay"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
