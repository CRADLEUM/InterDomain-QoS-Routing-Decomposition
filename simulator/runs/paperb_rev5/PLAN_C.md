# Experiment C protocol: commit delay and the retry effect

Written on 21 December 2026, 12:57 EST. This local plan adds a third experiment to
the protocol in PLAN.md. It changes nothing in Experiments A and B.
It is not a public preregistration.

## What was known when this plan was written

The outcomes of Experiments A and B were known. So were the original
20-world studies, including Study 4, which varies the commit delay for
MESH and ELIG-1 only. No outcome for WIDE-1 or PATHLET(3) at a commit
delay other than 2 had been seen on any world. Python reference runs at
commit delays 0 and 0.5 on the 20 original worlds were in progress for
an implementation check. Their results had not been written or read.
No world of Experiment C had been generated.

## Question

Every retry result so far uses a commit delay of 2 time units. Does the
retry effect of Experiment A depend on the commit delay?

## Design

Use 40 new worlds. Draw them as in PLAN.md, with study identifier C=3
and world indices 0 to 39: NumPy SeedSequence with master entropy
12044820261221, the study identifier, the world index, and seven
independent child streams for interiors, peering, endpoints, arrivals,
holding times, demand and publication timers. Use the primary topology
model (12 domains, 30 nodes each, 4 border routers, ring and eight
chord draws), the original resource generation, advertised-shortest
ranking, the per-domain promise installer, symmetric drift 0.25, timer
40 with the original staggering, domain limit 6, rate 1 and mean
holding time 60. Every request asks for 20 units with a 300 ms bound.
Run 2,000 offers and exclude the first 400 as warm-up.

Cross two summaries (WIDE-1, P3), two attempt limits (R=1 and 3) and
four commit delays (0, 0.5, 2 and 10 time units). Hold bandwidth-aware
(3D) search and M=8 fixed. This gives 16 trajectories per world and
640 in total. Use common inputs within each world, independent policy
evolution and no look-ahead.

A record submitted at time s is used by decisions at arrival times
tau >= s + L, where L is the commit delay. With L=0 it is used at the
arrival at which it is submitted. Initial records are visible at time
zero for every L.

An offer is blocked if no candidate exists or if all attempted
reservations fail. Pair by world, never by arrival.

## Estimands and tests

Let b be the percentage of scored offers blocked. For attempt limit r
and commit delay L define

    g(r, L) = b(P3, r, L) - b(WIDE-1, r, L)
    I(L)    = g(1, L) - g(3, L).

I(L) is the primary statistic of Experiment A, taken at commit delay L.

Primary statistic: the mean over the 40 worlds of I(2) - I(0). Expect a
positive value: retries favour P3 more when records commit later. A
positive estimate with a two-sided sign-flip p below 0.05 supports the
prediction.

Second test, in a fixed sequence: the mean of I(0.5) - I(0). Expect a
positive value. Test it at 0.05 only if the primary test passes.
Otherwise report it descriptively.

No equivalence margin or claim of equality is planned. An interval for
I(0) that includes zero does not show that the retry effect is absent.

Report descriptively, at every commit delay: blocking in the four
cells, g(1, L), g(3, L) and I(L) with marginal intervals, the two
blocking stages, the conditional first-attempt failure rate, attempts
per offer and publication bytes. Report I(10) - I(2) descriptively.
Describe support at the four sampled delays only. Do not interpolate
and do not infer a monotone response. The cells at L=2 repeat the 3D,
M=8 design of Experiment A on new worlds. Report I(2) next to the
Experiment A estimate. Preserve contrary results.

## Estimation and integrity

As in PLAN.md. Report arithmetic means and marginal paired 95% BCa
bootstrap intervals over worlds (200,000 resamples, deterministic seed
20261221 reset for each contrast). Sign-flip tests assume symmetric
differences under the null. Use 199,999 random assignments plus the
observed one (seed 20261221, two-sided absolute mean, include ties).
Work with integer counts. No tests on pooled requests.

Check completeness, unique keys, common inputs within a world, event
conservation and plausible ranges. Check that no topology, traffic
stream or timer schedule of Experiment C occurs in Experiment A or B.
Rerun missing or corrupt cells under the same protocol. No optional
stopping, exclusions or outcome-driven changes of estimand. Archive
full cell results, the analysis code and an account of any deviation.

## Implementation check before the grid

Use the compiled program of Experiments A and B. Its source queues a
submitted record for time now + 2. Build one program per commit delay
by replacing that constant, and nothing else, in a copy of the source.
At L=2 the copy must equal the source byte for byte.

Before any Experiment C world is simulated, compare the compiled
program with the Python reference on previously studied worlds, for
WIDE-1 and P3 under 3D search, M=8 and R=1 and 3:

- L=2: the 80 matching reference trajectories of Experiment A's check;
- L=0 and L=0.5: the 20 original worlds (80 trajectories each);
- L=10: original worlds 70000 to 70009 (40 trajectories).

All 12 counters must agree on every trajectory. If they do not, correct
the compiled build, record the correction, and repeat the comparison
before running the grid. The Python reference defines the model.
These reference runs use worlds that were already studied. They are
implementation checks, not tests of the hypotheses above.
