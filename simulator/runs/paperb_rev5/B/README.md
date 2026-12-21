# Experiment B · Reproducing the publication-budget comparison

The 20 numbered JSON files contain one independent world apiece. Each
holds 80 trajectories in order of demand, delay, summary and byte ceiling.
The protocol is in the parent directory's PLAN.md. Its prospective role
is local to this study. The pilot seeds are separate from A and B.

## Read a row

- `world` is the B index, from 0 to 19. The same numeric index in A uses
  a different random stream. `inputs` contains hashes of the topology,
  endpoints and times, bandwidth sequence and timer initialization.
- `demand` is uniform (20) or mixed (10, 20, 40 with probabilities 0.4,
  0.4, 0.2). The traffic process is identical within a world except for
  the requested bandwidth and the specified maximum delay in milliseconds.
- `summary` values elig, wide, p2, fastwide and p3 correspond to ELIG-1,
  WIDE-1, PATHLET(2), FASTWIDE with threshold 20, and PATHLET(3).
- `budget_kib` is the ceiling for the 1,600 scored offers across 12
  domains. `pub_bytes` is actual modeled volume summed across publishers
  without receiver fan-out. Divide by 1,024 to obtain KiB.
- `pub_period_updates` and `pub_trigger_updates` count paid timer and
  drift publications. The timer has priority if both are due. The
  timer resets only after payment. The bootstrap is free. Ads in the
  two-unit commit queue remain in order when a new ad is deferred.
- `budget.spent` and `budget.warm_bytes` list scored and warm-up bytes per
  domain respectively. `initial_credit` records balances before processing
  the first scored offer and `credit` gives final balances. `ticks` counts
  all 2,000 arrivals. A deferred publication may appear on successive
  due checks. `skipped_timer` and `skipped_drift` count such checks during
  scoring. `blocked_by_quota` is their subset exceeding the window cap,
  including checks also unaffordable at the current token balance.
- `events` contains one digit per scored offer in arrival order. For B,
  digit 0 means no candidate. Digits 1, 2 and 3 indicate exhaustion after
  that many attempts. Digits 4, 5 and 6 indicate admission on attempts
  1, 2 and 3. Thus the B encoding is three times the admission indicator
  plus attempts. A uses four times the indicator plus attempts.
- `blocked` sums `no_candidate` and `setup_exhausted`. `attempted`
  counts requests reaching setup. `attempts_total` includes retries.
  `setup_failures` counts requests with a failed first attempt, including
  eventual successes. `requested_bt` sums requested bandwidth times
  requested duration. `denied_bt` sums the same quantity for blocked
  offers. `by_class` repeats these statistics by demand size. Compute the
  denial fraction within each world before taking a mean across worlds.
  Offered requests within each world share evolving resource state.

## Reproduce from the simulator root

Use Python, NumPy, PyYAML and a C++17 compiler available as g++. The grid
and pilot commands create output in a separate path. The verify command
only reads the indicated outputs, regenerates the paired input streams
and recomputes the reported outcomes from the event strings.

```sh
python3 -B scripts/validation_b.py --mode pilot --workers 8 --out fresh_B
python3 -B scripts/validation_b.py --mode grid --workers 8 --out fresh_B
python3 -B scripts/validation_b.py --mode verify --out fresh_B
```

The pilot command compares the compiled implementation against the Python
pathlet, routing and setup code with an independent publication-budget
implementation. It checks 10 trajectories spanning all five summaries
at both ceilings. `pilot_matches.json` gives the pilot inputs, counters,
number of matched scored decisions and a digest including the decisions.
The verify command does not run new routing simulations. To check the
compiled simulations themselves, regenerate into a fresh path and
compare the numbered files.

The budget experiment varies both sustained refill and window cap.
All summaries have equal allowances within a setting. Actual transmitted
bytes depend on the summary, drift and the resulting traffic history.
A comparison therefore measures policy performance under a shared pacing
and spending rule. It cannot isolate the effect of entry count alone or
impose identical realized publication volumes.

