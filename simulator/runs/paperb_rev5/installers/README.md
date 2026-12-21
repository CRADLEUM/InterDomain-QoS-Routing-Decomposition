# Single-attempt runs under the alternative installers

These runs are exploratory. They were added after Experiments A, B and C
and follow no prospective protocol. They use the 20 original worlds
(70000 to 70019), which had already been studied.

Study 7 compares three installers with up to three reservation attempts.
`single_attempt.json` repeats WIDE-1 (`mesh_widest`) and PATHLET(3)
(`pathlet3`) under the publisher-pinned installer (`advertised_path`)
and the end-to-end installer (`end_to_end`) with one attempt and with
three. All other settings are those of Study 7: 3D search, M = 8,
advertised-shortest ranking, symmetric drift 0.25, timer 40, commit
delay 2, uniform 20-unit demand and a 300 ms delay bound.

The file maps `installer|Lc2.0|R<attempts>|<summary>` to one record per
world, keyed by seed. Records have the fields of the Study 7 records.
Elapsed-time fields are omitted and undefined values are stored as null.

The 80 three-attempt records must reproduce the Study 7 records in
`runs/paperb_rev4/a06_c2_installer/`. This shows that the new runs differ
from Study 7 only in the attempt limit. The 80 one-attempt records are
new. The matching one-attempt records for the default installer are in
`runs/paperb_rev4/rq3_replay/one/`.

Run from the simulator directory, with assertions enabled:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scripts/check_rev5_installers.py
python3 -B scripts/run_rev5_installers.py --out fresh_installers.json --workers 8
```

The first command checks the accounting of each record, compares the
three-attempt records with Study 7 and prints the paired contrasts with
marginal 95% BCa intervals over the 20 worlds. The second reruns all 160
trajectories, which takes several CPU hours.
