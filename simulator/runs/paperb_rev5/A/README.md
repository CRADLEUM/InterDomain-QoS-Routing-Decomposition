# Experiment A

The local protocol in the parent directory fixes the two contrasts, their
testing order, and the dimensions of each experiment. Each of 40 new worlds
supplies a network, 2,000 external offers and initial timer phases to all 16
cells. Each cell evolves its own reservations and publication history. The
first 400 arrivals are warm-up. Inference uses the 40 paired worlds. There
are 64,000 scored offers per cell and 1,024,000 decisions across all cells,
with inputs reused within world.

## Records

The files world_00.json through world_39.json contain one record per world.
Each identifies its topology, traffic, bandwidth and timer streams by digest.
The encoded_sha256 field hashes the complete input serialized for the native
runner before adding the policy-specific settings. Rows identify the summary
(wide or p3), search (2D or 3D), candidate cap M (8 or 64) and attempt cap R
(1 or 3). Each row includes 1,600 scored outcomes in order in the events
string. Each digit is four times the admission indicator plus the number of
attempts used.

| Digit | Interpretation |
|---|---|
| 0 | No advertised candidate |
| 1, 2 or 3 | Blocked after the indicated number of failed attempts |
| 5, 6 or 7 | Admitted on the first, second or third attempt, respectively |

The events string omits the warm-up. The capped search stops after M
completions and then sorts by full advertised delay, including egress.
Changing M can change the first few entries. Event comparisons across
policies or caps include all later consequences of earlier decisions.
They do not isolate the effect of a single reranking on identical state.

## Native specialization

The validation driver compiles validation_native.cpp with validation_pub.hpp
using C++17, disabling fast math and fused contraction. Python supplies
the complete topology, request stream and initial publication schedule.
The executable draws no random numbers. Each trajectory starts from a clean
network. The external offer stream and timer phases are independent of
admission outcomes.

The driver implements the 12-domain, simple-route design with shortest
advertised delay ranking and the per-domain delay promise. For each interior
search the existing simulator uses a local loss bound of 1 minus 10 to the
power minus 12. The driver verifies from the input that even the largest edge
loss cost multiplied by 29 falls below this bound. Positive delays then
permit shortest paths with loss cost breaking delay ties. An assertion
rejects ambiguous equal-delay, equal-cost best prefixes. The end-to-end
loss limit is still enforced at search and installation. A simple route uses
disjoint resources across its domains, so successful reservations can be
committed together after checking every segment. Failed attempts change no
capacity. Updates to a domain's interior invalidate its cached summary.
The validation records omit the unrestricted physical feasibility probe,
which has no effect on these routing decisions, and elapsed-time metrics.

## Verification and rerun

Run commands from the simulator directory with Python, NumPy and PyYAML.
The original run used Python 3.14.4, NumPy 2.3.5 and g++ 15.2 on Linux.
The runner uses the fork multiprocessing context. Keep assertions enabled.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scripts/validation_a.py --check runs/paperb_rev5/A
python3 -B runs/paperb_rev5/A/check_inputs.py
python3 -B runs/paperb_rev5/A/check_m64.py --check runs/paperb_rev5/A/m64_pilots.json
python3 -B scripts/validation_a.py --out fresh_A --workers 6
```

The first command verifies stored counters, input fingerprints, balanced
cells and event identities. The second independently recreates the random
stream split for all 60 A and B input sets. It uses the same underlying
graph generator and border selector but samples peering, endpoints, demand,
arrival and holding times outside the common wrapper. The third reruns two
full M=64 pilot trajectories using the Python publisher, routing and
installation functions. These pilots compare every scored admission and
attempt count and the three publication counters against native execution.
The final command runs all M=8 reference checks followed by the entire A grid.
It requires a new destination directory.

The parity.json record covers 140 earlier M=8 trajectories on the original
20 worlds. Each world contributes four three-attempt cells (two summaries
by two searches) and three one-attempt cells (P3 under both searches and
WIDE-1 under 3D). The references come from the original 2D Study 2,
revision 4 aware Study 2, and the follow-up one-attempt logs. The native
driver reproduced 12 counters per trajectory, 1,680 comparisons in all.

| Fields | Meaning in the scored window |
|---|---|
| offered, admitted, blocked | Requests arriving, succeeding or failing |
| attempted, no_candidate | Requests reaching setup or rejected before setup |
| setup_exhausted | Requests for which all attempted candidates failed |
| setup_failures | Requests failing on the first attempt, including later successes |
| attempts_total | All reservation attempts including retries |
| crankback_installs | Requests admitted after the first attempt |
| pub_bytes | Modeled publication bytes |
| pub_period_updates, pub_trigger_updates | Timer and event publications |

The M=64 pilots exercise P3 under 3D with three attempts and WIDE-1 under
2D with one attempt. Their output includes digests of the event pairs.
The checks cover the validation configurations. They do not establish
general equivalence of all possible simulator extensions.
