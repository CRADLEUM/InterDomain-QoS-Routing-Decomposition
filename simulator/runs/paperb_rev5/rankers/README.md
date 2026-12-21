# Single-attempt runs under max-margin ranking

These runs are exploratory. They were added after Experiments A, B and C
and follow no prospective protocol. They use the 20 original worlds
(70000 to 70019), which had already been studied.

Study 2 compares six ranking rules with up to three reservation
attempts. `single_attempt.json` repeats WIDE-1 (`mesh_widest`) and
PATHLET(3) (`pathlet3`) under max-margin ranking
(`max_advertised_margin`) with one attempt and with three. All other
settings are those of Study 2: 3D search, M = 8, the per-domain promise
installer, symmetric drift 0.25, timer 40, commit delay 2, uniform
20-unit demand and a 300 ms delay bound.

The file maps `max_advertised_margin|Lc2.0|R<attempts>|<summary>` to one
record per world, keyed by seed. Records have the fields of the Study 2
records. Elapsed-time fields are omitted and undefined values are stored
as null.

The 40 three-attempt records must reproduce the Study 2 records in
`runs/paperb_rev4/a01_study2_aware/`. This shows that the new runs
differ from Study 2 only in the attempt limit. The 40 one-attempt
records are new. The matching one-attempt records under
advertised-shortest ranking are in `runs/paperb_rev4/rq3_replay/one/`.

Run from the simulator directory, with assertions enabled:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scripts/check_rev5_rankers.py
python3 -B scripts/run_rev5_rankers.py --out fresh_rankers.json --workers 8
```

The first command checks the accounting of each record, compares the
three-attempt records with Study 2 and prints the paired contrasts with
marginal 95% BCa intervals over the 20 worlds. The second reruns all 80
trajectories, which takes one to two CPU hours.
