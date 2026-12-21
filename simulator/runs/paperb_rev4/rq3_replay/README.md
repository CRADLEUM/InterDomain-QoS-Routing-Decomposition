# RQ3 supplementary experiments • 21 December 2026

These analyses followed the planned Revision 4 experiments. They reuse the 20 primary worlds (70000–70019). They are exploratory and outside the seven planned comparisons. The original simulation source, inputs and analysis plan remain unchanged.

## Verify the archived results

From the extracted `simulator/` directory, use the project environment (Linux, Python 3.14.4, NumPy 2.3.5, SciPy 1.16.3, PyYAML 6.0.3). The following command reads the study records directly. It needs no manuscript files and runs only the two small deterministic examples.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scripts/check_paperb_rq3.py
```

The checker validates the simulator hashes against the plan, reconstructs the 60 one-attempt task specifications and verifies the SHA-256 digests of five earlier result files (`inputs.sha256`, relative to `simulator/`) and 124 supplementary records (`records.sha256`, relative to this folder). It checks the counts against the original logs, reconstructs both summary files and tests the recorded examples. To save the recomputed summary in a fresh directory, append `--export /path/to/new-directory`. Leave Python assertions enabled.

## Read the results

- `replay_summary.json` holds the aggregates, paired estimates, marginal intervals and descriptive sign-flip results. In `replay_worlds.csv`, columns ending in R1 or R3 count blocked offers on separate policy trajectories. Columns beginning with shadow count outcomes on common states. In both cases 16 requests per world equal one percentage point.
- `one/` contains the task configuration and all 60 **standard-runner** one-attempt records. These are the source of the policy estimates. The design crosses 20 worlds with PATHLET(3) under 2D and 3D pruning, plus WIDE-1 under 3D. Each policy runs from an empty network with a 400-arrival warm-up and 1,600 scored offers. For three attempts, the baseline 2D records come from Revision 2 Study 2 and the aware 3D records from Revision 4 Study 2. The treatment difference in each world is computed before resampling, including for the change from one to three attempts. Positive policy differences mean more blocked offers for the first named policy.
- `r1policies/` is a cross-check. The shorter simulation compares the two PATHLET(3) first choices from warm-up onward. If they ever differ, it reruns 2D separately from the start. Otherwise identical first choices determine identical transitions. All ten shared counts agree with the standard runner in all 60 policy-world pairs.
- `shadow/` contains 20 replays at M = 8 with PATHLET(3) and three attempts. The 2D installer runs first on the current 3D state. Its reservation is released and all internal edge attributes and peering free capacities must be restored before executing the persistent 3D decision. Nine live totals per world must agree with the archived 3D runs. The shorter attempt limits truncate these same lists on the same states. Here positive differences mean **additional 3D admissions**. The request-level events cover all 369 offers with different final admission outcomes at three attempts. Indices are zero-based and include warm-up. Equality of ordered hop types, endpoints and peering link IDs ignores the variant and does not establish equality of the private interior paths.
- `node_replay.txt` records one tuple per world for Study 3 NODE at M = 64, R = 3. On each scored state with more than eight candidates, the M = 8 search runs on the identical state. The tuple contains the seed, policy, counters and first top-three disagreement, if any, with the request index and the two delay lists in ms. Omitted difference counters equal zero. The checker matches five policy totals and the count above eight against each archived candidate histogram. The count of changed lists does not indicate how many third candidates were attempted.
- `witnesses.py` tests eight small advertised graphs, including tied labels and an upstream bottleneck. `promises.py` uses the simulator's actual publisher, search and installers in a three-domain example. Their outputs are recorded in the corresponding text files.

The replay scripts skip the read-only physical probe and unrelated telemetry. They reuse a domain summary only for identical internal link attributes on that same domain and apply the publication sequence when needed. The route generator already orders candidates by advertised delay. They support count comparisons only. No inference about elapsed time follows from these scripts.

Intervals use 200,000 paired BCa resamples of the 20 worlds, seed 20261220. The border-sequence percentage is a ratio of pooled counts recomputed within each paired resample. The checker omits this interval for a side with positive denominators in fewer than 15 worlds, since some samples may have no eligible requests. For constant paired differences it reports the observed value twice. Sign-flip results are two-sided and unadjusted in these exploratory analyses.

## Run new simulations

These commands take considerably longer than verification. Run from `simulator/`. They write only to a new temporary directory. The first three generators accept worker counts. The NODE replay uses four workers.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
SRC=runs/paperb_rev4/rq3_replay
OUT=$(mktemp -d)
python3 -B "$SRC/retry_audit.py" --out "$OUT/one" --workers 4
python3 -B "$SRC/one_replay.py" "$OUT/r1policies" 4
python3 -B "$SRC/shadow.py" "$OUT/shadow" 3
python3 -B "$SRC/node_replay.py" > "$OUT/node_replay.txt"
python3 -B scripts/check_paperb_rq3.py --rerun "$OUT" --export "$OUT/recomputed"
```

The last command reads fresh counts and compares the numerical summaries with the archived results. The original file hashes are checked against the archived records only, since elapsed times in fresh full runs vary.
