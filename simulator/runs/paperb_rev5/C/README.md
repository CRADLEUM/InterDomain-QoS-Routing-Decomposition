# Experiment C

The local protocol `PLAN_C.md` in the parent directory fixes the design,
the two tests and their order. It was written after Experiments A and B
were complete and before any Experiment C world was generated. Each of
40 new worlds supplies a network, 2,000 external offers and initial timer
phases to all 16 cells: two summaries (wide, p3), two attempt limits
(R = 1 and 3) and four commit delays (0, 0.5, 2 and 10 time units).
Search is 3D with M = 8. Each cell evolves its own reservations and
publication history. The first 400 arrivals are warm-up. Inference uses
the 40 paired worlds. No topology, traffic stream or timer schedule of
Experiment C occurs in Experiment A or B.

## Records

The files world_00.json through world_39.json contain one record per
world, with the same input digests, counters and event digits as in
Experiment A. Rows identify the commit delay, the summary and the attempt
limit R. Each events string holds 1,600 scored outcomes in order.

| Digit | Interpretation |
|---|---|
| 0 | No advertised candidate |
| 1, 2 or 3 | Blocked after the indicated number of failed attempts |
| 5, 6 or 7 | Admitted on the first, second or third attempt, respectively |

## One program per commit delay

The driver builds four programs. Each is `validation_native.cpp` with one
constant replaced: the commit delay in the line that queues a submitted
record for time now + 2. At commit delay 2 the copy equals the source
byte for byte. A queued record becomes visible at the first arrival at
or after its time. With commit delay 0 it is visible at the arrival at
which it is submitted. Initial records are visible at time zero.

## Implementation check

The driver runs these checks before it simulates any Experiment C world,
and stops if one fails.

- `parity.json` lists 280 trajectories on previously studied worlds for
  which the compiled programs reproduced all 12 counters of the Python
  simulator: 80 at commit delay 2 (the matching records of Experiment A's
  check), 80 each at commit delays 0 and 0.5 on worlds 70000 to 70019, and
  40 at commit delay 10 on worlds 70000 to 70009.
- `python_reference.json` holds the 200 Python reference trajectories at
  commit delays 0, 0.5 and 10. `scripts/validation_c_reference.py`
  regenerates them.
- The driver's copy of the world generator and the unchanged program
  reproduced the inputs, counters and event strings of the 160 3D, M = 8
  trajectories of Experiment A, and the input digests of the first world
  of Experiment B.

The reference runs use worlds that were already studied. They check the
implementation. They are not tests of the hypotheses. The run followed
the protocol without deviation.

## Verification and rerun

Run commands from the simulator directory. Keep assertions enabled.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scripts/validation_c.py --check runs/paperb_rev5/C
python3 -B scripts/validation_c_analysis.py
python3 -B scripts/validation_c.py --out fresh_C --reference runs/paperb_rev5/C/python_reference.json --workers 6
```

The first command needs no compiler. It rebuilds every input, checks the
stored counters against the event strings and the reference records, and
checks that the inputs are new. The second recomputes the two CSV files
and the table. The third repeats the implementation check and the whole
grid into a new directory.
