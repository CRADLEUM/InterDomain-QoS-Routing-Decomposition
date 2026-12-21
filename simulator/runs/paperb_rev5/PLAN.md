# Independent validation protocol • 21 December 2026

This prospective local plan supplements the original plan in paperb_rev4.
It is neither a public preregistration nor a declaration that the original
20 worlds were unseen. The single-attempt and replay results in those
worlds informed the new hypotheses. No A or B outcome was available
when this plan was written. Retain this text and its digest. Log any
exceptions or changes separately with reasons, including implementation fixes.

## Common design

Use NumPy SeedSequence with master entropy 12044820261221, a study
identifier (A=1, B=2, pilot=0), world index starting at zero and
independent child streams for interiors, peering, endpoints, arrivals,
holding times, demand and publication timers. Use the original primary
topology model (12 domains, 30 nodes each, 4 border routers, ring and
eight chord draws (invalid pairs skipped)), original resource generation and ranker (advertised
shortest), per-domain promise installer, symmetric drift 0.25, timer
40 with original staggering, commit lag 2, domain limit 6, rate 1, mean
holding time 60. Run 2,000 offers and exclude the first 400 as warm-up.
Use common inputs within each world, independent policy evolution and
no look-ahead. Log input fingerprints. Share computations only for
identical state and decisions. An offer is blocked if no candidate
exists or if all attempted reservations fail. Use separate per-world
counts for each stage. Pair by world, never by arrival. Simulations
test generalization to new draws of the same model.

## A • confirmatory test

40 new worlds by two summaries (WIDE-1, P3), two searches (2D, 3D),
two candidate limits (M=8 and 64), two attempt limits (R=1 and 3).
All 640 trajectories use uniform bandwidth 20 and 300 ms. Let b be
the percentage of scored offers blocked. At M=8 and 3D define
g(r)=b(P3,r)-b(WIDE-1,r). The sole primary statistic is the mean
of g(1)-g(3) across the 40 worlds. Expect a positive value. A positive
estimate and two-sided sign-flip p below 0.05 support the prediction.
No equivalence margin or claim of equality is planned.

At M=8 define s(r)=b(P3,2D,r)-b(P3,3D,r). The mechanism contrast
s(3)-s(1) is expected to be positive. Test it at 0.05 only if the
primary test passes (fixed sequence), otherwise report descriptively.
Report gaps at both retry limits, stage counts, setup burden and bytes.
Report the M=64 analogues and all remaining cells descriptively,
including changes when M increases. Preserve contrary results.

## B • operating conditions under publication limits

Use 20 additional worlds distinct from A. Pair four maximum delays
(100, 150, 200 and 300 ms), two traffic mixes (20 or 10/20/40 with
probabilities 0.4/0.4/0.2 and expected demand 20), five summaries
(ELIG-1, WIDE-1, P2, FASTWIDE with threshold 20, P3) and two ceilings
(600 and 1,800 KiB across the 12 domains per 1,600 scored offers).
Total 1,600 trajectories. Hold 3D, M=8 and R=3 fixed. Hold endpoint
pairs, interarrival and holding times fixed across mixes. Use the same
demand draw at each delay. No calibration on B. The ceilings bracket
the earlier ELIG-1 publication volume and are both below the earlier
primary P3 volume.

Each domain starts warm-up with a full 1,536-byte token bucket after
initialization. Refill by 32 or 96 bytes per offered request up to
capacity. Enforce per-domain caps of 12,800/38,400 bytes during
warm-up and 51,200/153,600 bytes during scoring. Carry balances
across warm-up. Bootstrap is excluded. A due full publication that
cannot be paid is deferred without changing the last advertisement
or resetting its timer. Reevaluate on the next offer. Count unpaid
checks and actual bytes. Unused allowance is permitted. These are
equal ceilings with pacing, not equal realized costs.

Report means of world-level blocking and denied bandwidth-time
(sum of blocked demand times requested duration divided by the
corresponding sum offered), including by demand class. Report bytes,
attempts and the two blocking stages. The two preselected comparisons
are P3 against WIDE-1 and ELIG-1 in each of 16 settings (comparator
minus P3 blocking). Use a single Holm family of 32 two-sided tests
at 0.05. Look for changes of sign between sampled delay limits and
identify adjacent settings with opposite estimated signs. Describe
support at the observed points only. Do not interpolate a threshold
or infer monotonicity. Report P2 and FASTWIDE and other comparisons
descriptively, preserving cases where the proposed method loses.

## Estimation and integrity

Report arithmetic means and marginal paired 95% BCa bootstrap intervals
over worlds (200,000 resamples, deterministic seed 20261221 reset for
each contrast). For constant differences report the observed value
and flag the absence of bootstrap variation. Sign-flip tests assume
symmetric differences under the null. Use all 2^20 assignments in B
and 199,999 random assignments plus the observed one in A (seed
20261221, two-sided absolute mean, include ties). Work with integer
counts where denominators agree. No tests on pooled requests.
Check completeness, unique keys, common inputs, event conservation,
budget compliance and plausible ranges. Rerun missing or corrupt
cells under the same protocol. No optional stopping, exclusions or
outcome-driven changes of estimand. Archive full cell results,
analysis code and an account of any deviations.
