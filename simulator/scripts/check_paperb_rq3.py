from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import paperb_rev4_data as d
import run_paperb_rev4 as runner

BASE = d.REV4 / "rq3_replay"
SEEDS = d.WORLDS
DESIGN = [("P3_3D", "pathlet3", "3D"), ("P3_2D", "pathlet3", "2D"),
          ("WIDE_3D", "mesh_widest", "3D")]
FIELDS = ("offered", "admitted", "blocked", "attempted", "no_candidate",
          "setup_exhausted", "setup_failures", "attempts_total",
          "crankback_installs", "pub_bytes")


def read(path):
    return json.loads(path.read_text())


def check_hashes(name, root, count):
    lines = (BASE / name).read_text().splitlines()
    assert len(lines) == count
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == digest, rel


def values(rows, field="blocked"):
    return np.array([r[field] for r in rows], dtype=int)


def stats(n):
    assert len(n) == 20
    a = np.array(n) / 16.
    return dict(net_count=int(np.sum(n)), mean_pp=float(a.mean()),
                BCa95=list(d.bca(a, statistic=np.mean)),
                below_zero=int((a < 0).sum()), zero=int((a == 0).sum()),
                above_zero=int((a > 0).sum()), p_signflip=d.sign_flip_p(a))


def policies(root, out, worlds):
    tasks, checked, rows = [], [], {}
    protocol = read(root / "one" / "protocol.json")
    assert protocol["sources"] == d.plan_hashes()
    assert runner.source_fingerprints() == d.source_hashes()
    links = runner.rv.load_link_cfg()
    changed = {}
    for seed in SEEDS:
        for label, tag, dim in DESIGN:
            key = f"{tag}_{dim}"
            tasks.append(runner.make_task(key, d.SHORT, seed, links, period=40.,
                         max_attempts=1, bandwidth_dominance=dim == "3D", **runner._sum(tag)))
            f = root / "one" / f"{key}_{seed}.json"
            r = read(f)
            assert r["method"] == d.SHORT and r["seed"] == seed and d.validate(r), f
            assert r["offered"] == 1600 and r["attempts_total"] == r["attempted"], f
            assert r["crankback_installs"] == 0 and len(r["cand_len_hist"]) <= 9, f
            cached = read(root / "r1policies" / f"{tag}_{seed}.json")
            assert (cached["tag"], cached["seed"]) == (tag, seed)
            assert cached[dim] == {k: r[k] for k in FIELDS}, f
            if label == "P3_3D":
                idx = cached["first_changed_index_including_warmup"]
                if idx is not None:
                    assert 0 <= idx < 2000
                    changed[str(seed)] = idx
            checked.append(f.name)
            rows.setdefault(label + "_R1", []).append(r)
    assert protocol["tasks"] == json.loads(json.dumps(tasks))
    out["diverged_P3_first_choices_R1"] = changed
    out["full_runner_matches_10_fields"] = sorted(checked)
    for label, tag, dim in DESIGN:
        rows[label + "_R3"] = d.s2rows(tag, search="aware" if dim == "3D" else "baseline")
    for key, records in rows.items():
        assert [r["seed"] for r in records] == SEEDS
        for r, world in zip(records, worlds):
            assert r["offered"] == 1600 and r["declined_voluntary"] == 0
            assert r["blocked"] == (r["no_candidate"] + r["setup_exhausted"]) == (
                r["no_candidate"] + r["setup_failures"] - r["crankback_installs"])
            assert r["admitted"] + r["blocked"] == 1600
            world[key] = r["blocked"]
        out[key] = {k: sum(r[k] for r in records) for k in FIELDS}
        out[key]["block_pct"] = out[key]["blocked"] / 320.
    b = {k: values(v) for k, v in rows.items()}
    for a, c in [("P3_3D", "P3_2D"), ("WIDE_3D", "P3_3D")]:
        key = a + "_minus_" + c
        g1 = b[a + "_R1"] - b[c + "_R1"]
        g3 = b[a + "_R3"] - b[c + "_R3"]
        out[key + "_R1"] = stats(g1)
        out[key + "_R3"] = stats(g3)
        out[key + "_R3_minus_R1"] = stats(g3 - g1)
    for label, _, _ in DESIGN:
        out[label + "_R3_minus_R1"] = stats(b[label + "_R3"] - b[label + "_R1"])
    a, c = rows["P3_3D_R3"], rows["P3_2D_R3"]
    delta = {k: values(a, k) - values(c, k) for k in FIELDS}
    delta["admitted_on_first"] = delta["admitted"] - delta["crankback_installs"]
    out["P3_3D_minus_2D_R3_components"] = {k: stats(delta[k]) for k in (
        "no_candidate", "setup_failures", "crankback_installs", "admitted_on_first",
        "setup_exhausted", "blocked")}
    return a


def common_state(root, out, worlds, live):
    rows, wins = [], Counter()
    for seed, world, original in zip(SEEDS, worlds, live):
        raw = read(root / "shadow" / f"{seed}.json")
        r = Counter(raw["counts"])
        assert seed == raw["seed"]
        assert all(original[k] == r[k] for k in FIELDS if k != "blocked"), seed
        assert 0 <= r["empty_diff"] <= r["first_diff"] <= r["top3_diff"] <= r["list_diff"] <= 1600
        for cap in (1, 2, 3):
            h = f"r{cap}_"
            assert sum(r[h + k] for k in ("both", "neither", "3Donly", "2Donly")) == 1600
            if cap > 1:
                prev = f"r{cap-1}_"
                for side in ("3Donly", "2Donly"):
                    assert r[h + "both"] + r[h + side] >= r[prev + "both"] + r[prev + side]
        assert r["r1_both"] == r["admitted"] - r["crankback_installs"]
        assert r["r3_3Donly"] + r["r3_both"] == r["admitted"]
        assert r["r3_2Donly"] + r["r3_both"] == r["shadow_admitted"]
        events = raw["events"]
        ids = [e["request_index"] for e in events]
        assert ids == sorted(set(ids)) and all(400 <= idx < 2000 for idx in ids)
        assert len(ids) == r["r3_3Donly"] + r["r3_2Donly"]
        for side in ("3D", "2D"):
            sub = [e for e in events if e["only"] == side]
            assert len(sub) == r["r3_" + side + "only"]
            assert sum(e["same_border_sequence_as_own_first"] for e in sub) == (
                r[side + "only_same_border_sequence_as_own_first"])
            assert all(e["loser_first"] == "delay_promise" and e["successful_attempt"] in (2, 3)
                       for e in sub)
            assert r[side + "only_loser_first_delay_promise"] == len(sub)
            wins.update(f"{side}_{e['successful_attempt']}" for e in sub)
        rows.append(r)
    names = sorted(set().union(*rows))
    out["shadow"] = {k: sum(r[k] for r in rows) for k in names}
    out["shadow_discordant_attempts"] = dict(wins)
    for world, r in zip(worlds, rows):
        world.update({"shadow_" + k: r[k] for k in names})
    for cap in (1, 2, 3):
        gain = values(rows, f"r{cap}_3Donly") - values(rows, f"r{cap}_2Donly")
        out[f"shadow_3D_minus_2D_admitted_R{cap}"] = stats(gain)

    def ratio(a, b, axis=-1):
        return 100 * a.sum(axis) / b.sum(axis)

    for side in ("3D", "2D"):
        a = values(rows, side + "only_same_border_sequence_as_own_first")
        b = values(rows, "r3_" + side + "only")
        ci = d.bca(a, b, statistic=ratio) if (b > 0).sum() >= 15 else (None, None)
        out[side + "_same_border_sequence_fraction_percent"] = [float(ratio(a, b)), *ci]


def candidate_caps(root, out):
    def study3(tag, m, r):
        return d.cell("s3", f"s3|{tag}|M{m}|R{r}|{d.SHORT}")

    counts = {}
    for tag in ("node", "star", "mesh", "mesh_eligible"):
        for cap in (1, 3):
            a, b = [values(study3(tag, m, cap)) for m in (8, 64)]
            assert np.array_equal(a, b), (tag, cap)
            counts[f"{tag}_R{cap}"] = int(a.sum())
    out["M8_and_M64_blocked"] = counts
    records = [ast.literal_eval(line) for line in (root / "node_replay.txt").read_text().splitlines()]
    assert [t[0] for t in records] == SEEDS
    examples, totals = {}, Counter()
    for (seed, tag, r, example), saved in zip(records, study3("node", 64, 3)):
        assert tag == "node"
        for k in ("admitted", "setup_failures", "attempts_total", "attempted", "pub_bytes"):
            assert r[k] == saved[k], (seed, k)
        assert r.get("over8", 0) == sum(saved["cand_len_hist"][9:])
        assert (example is not None) == bool(r.get("diff3", 0))
        if example:
            idx, short, long = example
            assert 400 <= idx < 2000 and len(short) == len(long) == 3
            examples[str(seed)] = dict(request_index=idx, M8=short, M64=long)
        totals.update(r)
    out["NODE_R3"] = dict(over8=totals["over8"], diff1=totals["diff1"],
                          diff3=totals["diff3"], worlds_changed=len(examples),
                          first_example_by_world=examples)


def search_counts(out):
    fields = ["blocked", "setup_failures", "attempted", "admitted"]
    diffs = dict.fromkeys(["blocked", "attempts_total", "cand_len_hist"], 0)
    total = 0
    for tag in ("mesh", "mesh_eligible", "mesh_widest"):
        a, b = d.s2rows(tag), d.s2rows(tag, search="baseline")
        for k in fields:
            assert np.array_equal(values(a, k), values(b, k)), (tag, k)
        for regime in d.STRESS:
            a, b = [d.s5rows(regime, tag, search=search) for search in ("aware", "baseline")]
            for x, y in zip(a, b):
                total += 1
                for k in diffs:
                    diffs[k] += int(x[k] != y[k])
                if tag == "mesh_eligible" and regime == "heavy_load" and x["seed"] == 70001:
                    out["heavy_load_ELIG_70001_blocked"] = {"3D": x["blocked"], "2D": y["blocked"]}
    out["one_entry"] = dict(equal_primary_fields=fields, stress_cells=total, stress_differences=diffs)
    out["P3_3D_minus_2D_R3_by_ranker_pp"] = {
        rank: float((values(d.s2rows("pathlet3", rank))
                   - values(d.s2rows("pathlet3", rank, search="baseline"))).mean() / 16)
        for rank in d.RANKERS}
    wide, mesh = values(d.s2rows("mesh_widest")), values(d.s2rows("mesh"))
    out["WIDE_minus_MESH_3D_R3"] = stats(wide - mesh)


def calculate(root=BASE):
    check_hashes("inputs.sha256", d.ROOT, 5)
    check_hashes("records.sha256", BASE, 124)
    assert (d.BOOT_DRAWS, d.BOOT_SEED) == (200000, 20261220)
    out, worlds = {}, [dict(seed=s) for s in SEEDS]
    live = policies(root, out, worlds)
    common_state(root, out, worlds, live)
    candidate_caps(root, out)
    search_counts(out)
    for script in ("witnesses", "promises"):
        observed = subprocess.check_output([sys.executable, "-B", str(BASE / (script + ".py"))],
                                           cwd=d.ROOT, text=True)
        assert observed == (BASE / (script + ".txt")).read_text(), script
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(worlds[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(worlds)
    return out, buf.getvalue()


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rerun", type=Path, default=BASE, help="fresh simulation output directory")
    ap.add_argument("--export", type=Path, help="also write results to a new directory")
    args = ap.parse_args()
    out, table = calculate(args.rerun)
    if args.export:
        args.export.mkdir(exist_ok=False, parents=True)
        (args.export / "replay_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        (args.export / "replay_worlds.csv").write_text(table)
    expected = read(BASE / "replay_summary.json")
    if expected != out:
        diff = sorted(k for k in set(out) | set(expected) if expected.get(k) != out.get(k))
        raise SystemExit(f"RQ3 summary mismatch: {diff}")
    assert table == (BASE / "replay_worlds.csv").read_text(), "RQ3 world table mismatch"
    print("RQ3 verified: 60 R=1 trajectories, 600 matched counters, 20 P3 and 20 NODE replays,"
          " 480 stress comparisons, paired intervals and deterministic examples.")


if __name__ == "__main__":
    main()
