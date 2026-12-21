# Historical revision 4 plan

Distribution copy with local paths and workflow references edited. The dated notes below retain the historical interpretation. See the current article for the final claims.

**Status: Approved on 20 Dec 2026 (drafted 21:15 EST), as drafted, with
all seven Section 0 items accepted.** From the first primary-world run on, nothing
in it changes without a dated note at the end that says what changed and why.

No primary world (70000 to 70019) has been run with any rev4 option. The only
rev4 runs so far are the regression runs at default settings (which reproduce
the delivered logs), the load calibration on pilot worlds 60000 to 60004, and the
timing runs on pilot world 60000. Section 9 lists everything seen so far.

## 0. Decisions fixed for the runs

1. `fastwide` beta = 20 units (the uniform demand size).
2. Band-trigger edges at 50, 75, 90 and 100% utilisation.
3. Bigger internetworks run at arrival rates calibrated on pilot worlds so MESH
   blocking matches the 12-domain world (about 25%); domain caps 6/8/10/8.
   USNET peering is the "realistic" topology. It is a published backbone graph, not
   an AS-level graph with business relationships.
4. Studies 1 and 4 are also rerun under the aware search, so the whole paper uses one
   search. 
5. The confirmatory family and Holm adjustment in Section 5.
6. The stop-and-report thresholds in Section 7.
7. The B2 rule's delay threshold (`drift_delay` = 0.25).

## 1. Code and settings

Runner: `scripts/run_paperb_rev4.py`. Every run uses `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1` and Python 3.14.4 / NumPy 2.3.5 / PyYAML 6.0.3.
Finished JSON files are stored in `simulator/runs/paperb_rev4/`.

Source files (sha256). Each output file records the same hashes in `meta.sha256`.
An output whose hashes differ from this table is not used.

| File | sha256 |
|---|---|
| `configs/base.yaml` | `30803fd6b5e04d1584c99d0655c3e350bcad368cba416148dcb8044db0938f8d` |
| `gtnq/graph.py` | `6860b3fe6de431aa5dfac7af52d982b2a33ccc79b16f9a16059f620cad2058a9` |
| `gtnq/interdomain/__init__.py` | `e12d44d80a816425f2a726c516107bd562a92c7433caa17801fc0f9c85bbe245` |
| `gtnq/interdomain/agent.py` | `95fcffa3839069599a9ebabaa5ac1986b858cbe47d8c00988a43cdcec4187227` |
| `gtnq/interdomain/baselines.py` | `893011399c8357a0b678d610e5df4827fce5a38a88b291df68a86d67caa59305` |
| `gtnq/interdomain/experiment.py` | `8a1122b60f09aee979c3f9f09ecd629c74c1586ca71aa445c23513e895fe16aa` |
| `gtnq/interdomain/install.py` | `c0880f3fc841a961e16a11a00fa7990230b3e51619e50abe098232138aef86e1` |
| `gtnq/interdomain/internetwork.py` | `21aa290afc59aef044f62957396589ef76841d05fad6f055e51011f0c720333d` |
| `gtnq/interdomain/ledger.py` | `309181c34eca8d3dceb84d157b507d7ca8b76ab3f79dfe0123922a3c51a4a4e8` |
| `gtnq/interdomain/pathlet.py` | `a8a2677c07d13c06864e7666f9c5868b4e36f8fb8f700af9bbbb58e0ef2e6ff3` |
| `gtnq/interdomain/reward.py` | `ea20c8ee8163e4ac78f12199e4db5879fa352b61b0fe6fd07e5a488962c44ab2` |
| `gtnq/interdomain/routing.py` | `803e8cf923763787b05bdf73161ae66ad6433de1c015797b05d3bef2f2ecf07b` |
| `gtnq/interdomain/train.py` | `59d89dd4ca23ab62a2a42e6cfddd673a30e1fad1c6386ac948a6d71d1cd29ebe` |
| `gtnq/interdomain/trust.py` | `017d73d75de253b99d8481ff2f844c0dc619c92ba365aa0ba160c6ad9ef8b0ef` |
| `gtnq/oracle.py` | `f0c71ee4be71d7b1f8c3ca392fa491b0e50dc24d8600ec520830a911361dc45a` |
| `gtnq/qos.py` | `7ed7b0caf02382151db9586618c99a93c4e60579e65c3faf098b97fbcb25d844` |
| `scripts/run_paperb_rev2.py` | `6ee5f8889c2fb4263e0aeeba54946a03b0919ad05308ac48acbcc02fe4ada65b` |
| `scripts/run_paperb_rev4.py` | `79511e5c614870099fcbd8718bfba136948a1bf78df980820c56bba43d7b6b5f` |

Fixed settings, unchanged from the delivered study unless named: 12 Waxman domains
of 30 nodes, 4 border nodes, ring plus 8 chords; 2,000 arrivals with the first 400 as
warm-up (1,600 scored); arrival rate 1.0; mean holding time 60; uniform demand 20
units; d_max 300; K = 8 candidates; R = 3 attempts; T_adv = 40; trigger
`drift_symmetric` with theta = 0.25; L_c = 2; staggered timers with period spread
0.3.

New settings (fixed here):
- `fastwide` beta = 20.
- Band trigger edges (0.5, 0.75, 0.9, 1.0).
- Provisioned load: arrival rate **0.40** (pilot worlds: MESH blocking 2.69%; 0.35
  gave 1.62% and 0.45 gave 4.40%). Rule: refine on pilot worlds until MESH blocking
  (aware search, advertised-shortest) lies in [2, 3]%.
- Bigger internetworks: arrival rates net12 1.0, net24 **1.4**, usnet24
  **1.4**, net48 **1.95**, so pilot-world MESH blocking matches the 12-domain value
  (24.96%) within 2 pp (25.96%, 25.25%, 25.22%). Domain caps 6, 8, 8 and 10. The
  reason for the rule: at equal arrival rate, 48 domains blocked 2.4% (pilot world
  60000), and at equal load per domain 54.6%, because routes get longer as the
  number of domains grows. Neither holds load fixed, so blocking is matched instead.
- net12 in the topology study is the Study 2 world with another name. Its cells must
  equal the aware Study 2 cells exactly. That is a built-in reproducibility check.

**The bandwidth-aware search is the primary search.** The abstract, highlights and
conclusion lead with aware-search numbers, whatever they show (A6). The baseline
search is reported as a sensitivity result.

## 2. Worlds

All 20 primary worlds, 70000 to 70019, for every arm, including Study 5 (B4).
Pilot worlds 60000 to 60004 are used only for calibration and timing.

Disclosure for the paper: the primary worlds are the same 20 worlds as the delivered
study. Under the aware search, PTH3 and WIDE were already run on worlds 70000 to
70009 (pruning control). All other aware-search arms, all `fastwide` arms and all
C-study arms are new on these worlds.

## 3. Arms

`search` is aware unless stated. Counts are trajectories (arm x world).

| # | Run (`--study`) | What | Trajectories |
|---|---|---|---|
| 1 | `study2` | B1: 8 summaries x 6 rankers, drift_symmetric; timer_only and drift_drop_only controls | 1,440 |
| 2 | `fastwide` | C7 on the Study 2 and Study 5 settings (6 + 3 rankers; 8 stress settings x 2 rankers) | 500 |
| 3 | `study5 --robustness-worlds 20` | B1/B4: 8 stress settings, MESH/ELIG/WIDE/PTH3, 20 worlds | 2,160 |
| 4 | `study3` | B1: budgets M x R, NODE/STAR/MESH/ELIG | 800 |
| 5 | `c1` | Trigger study: ELIG and PTH3, mixed demand {10, 20, 40}, 2 rankers; timer, drift_symmetric, band, drift_drop_only (labelled a misconfiguration) at T = 10 to 320; drift thresholds 0.10/0.50/0.75 at T = 320 | 2,400 |
| 6 | `c2` | Installer: NODE/STAR/MESH/WIDE/PTH3/fastwide x 3 installers x 2 rankers | 720 |
| 7 | `c5` | Legal-route fresh-state reference: 9 summaries x 2 rankers | 360 |
| 8 | `c6load` | Provisioned load (rate 0.40): MESH/ELIG/WIDE/PTH3/fastwide x 2 rankers | 200 |
| 9 | `c6topo` | net12/net24/net48/usnet24 x MESH/ELIG/WIDE/PTH3/fastwide x 2 rankers | 800 |
| 10 | `study1`, `study4` | B1 for the remaining studies | 2,740 |
| 11 | `study5 --robustness-worlds 20 --search baseline` | Baseline-search sensitivity, extended from 10 to 20 worlds. Worlds 70000 to 70009 must reproduce the delivered logs. | 2,160 |
| 12 | `fastwide --search baseline` | Baseline-search sensitivity for `fastwide` | 500 |
| | | **Total** | **14,780** |
| 13 | conditional (Section 6) | Study 2 drift_symmetric arms and `fastwide` with `--drift-delay 0.25` | about 1,080 |

The baseline-search Studies 2 and 3 already exist on 20 worlds (`runs/paperb_rev2/`).
They are used as delivered.

Order: 1 and 2 first (the headline numbers and the stop rule), then 3 to 12. The
estimated time is 4.5 to 5.5 hours on 62 workers, from pilot timings (30 to 235 s per
trajectory; 48 domains are the slowest).

## 4. Metrics

Primary: **blocking**, blocked over all offered (one denominator for every method), in
percent.

Secondary, all already in the logs:
- first-attempt failures per offer, and conditional first-attempt failure (per attempted request);
- no-candidate share; exhausted share; attempts per offer;
- publications and KiB per world (scored window);
- setup failures by cause (B2), first attempt and all attempts;
- candidate-list length distribution (m1);
- route and domain ages.

The Phase 0 caveat: `route_source_age` and `route_eta_mean` now divide by transit
first choices, not by attempted requests. They are not compared with rev2 values
without rescaling.

## 5. Statistics

- Sampling unit: one world. Every contrast is paired by world, on identical requests,
  with one common denominator.
- Point estimate: mean over the 20 worlds of the world-level difference (pp).
- Interval: 95% BCa bootstrap over worlds (`scipy.stats.bootstrap`, `method="BCa"`,
  200,000 resamples, seed 20261220).
- Test: exact two-sided sign-flip test on the mean world difference, over all 2^20
  sign patterns. The smallest possible p is 2/2^20 = 1.9 x 10^-6; that is stated in
  the paper.
- The ELIG recovery ratio R = (B_MESH - B_ELIG) / (B_MESH - B_PTH3) uses blocked
  counts summed over worlds (delivered value 96.2%), with a BCa interval from
  resampling worlds. It has no test.

**Confirmatory family.** Study 2 setting, aware search, advertised-shortest
ranker, 20 worlds. Holm adjustment over these seven:

| ID | Contrast | Metric |
|---|---|---|
| H1 | PTH3 - MESH | blocking |
| H2 | ELIG - MESH | blocking |
| H3 | fastwide - PTH3 | blocking |
| H4 | fastwide - WIDE | blocking |
| H5 | fastwide - PTH3 | KiB per world |
| H6 | fastwide - PTH3, mixed_discrete (Study 5) | blocking |
| H7 | fastwide - PTH3, mixed_continuous (Study 5) | blocking |

Plus R with its interval (A6, F1).

**Pre-specified secondary results** (BCa interval and sign-flip p, no adjustment,
labelled secondary):
- Search sensitivity: aware minus baseline blocking per summary (Study 2) and per
  stress setting (Study 5); R under the baseline search (from the delivered logs).
- WIDE - PTH3 in each of the 8 stress settings (Holm within these eight), and the
  mixed-demand gains PTH3 - ELIG and fastwide - ELIG.
- H1 to H4 under the max-margin ranker.
- Study 3: M64 - M8 and R3 - R1 under the aware search; candidate-list lengths.
- C1, for ELIG and PTH3, mixed demand, advertised-shortest: (a) timer T320 - T10, to
  show the period can matter in this setting (rule 4, M1); (b) band - drift_symmetric
  at T40, for blocking and KiB; (c) drift_drop_only - drift_symmetric at T40, the cost
  of the misconfiguration; (d) drift_symmetric theta 0.75 - 0.25 at T320. Plus the
  blocking against KiB frontier.
- C2: WIDE - PTH3 and fastwide - PTH3 under each installer; NODE - MESH and
  STAR - MESH under `end_to_end`.
- C5: per summary, controller - fresh view (the cost of staleness under the same
  routing rules), and fresh view - fresh-state oracle (the cost of the summary,
  route rules and greedy choice).
- C6: H1 to H4 at the provisioned load and on net24, net48 and usnet24.
- Byte ratio fastwide/PTH3 and WIDE/PTH3 both overall and at equal update counts
  (timer_only arms) (m5).

Everything else is exploratory and labelled so in the text and abstract (A9).

## 6. The B2 rule

From the aware Study 2 run (advertised-shortest, drift_symmetric), for each summary,
compute the share of first-attempt failures with cause `delay_promise`. If any share
exceeds 10%, run arm 13 (`--drift-delay 0.25`) and report both sets of
numbers. The primary numbers stay those without the delay term.

## 7. Stop and report

After arms 1 and 2, before rewriting the title, abstract or conclusion, report to the
research team if any of these holds:
- R is below 80% (delivered: 96.2%);
- H1 is not negative with an interval that excludes zero;
- the winner of WIDE vs PTH3 changes, relative to the delivered paper, in two or more
  of the eight stress settings (checked after arm 3).

The runs continue meanwhile; only the rewriting waits.

## 8. Analysis outputs

`scripts/analyze_paperb_rev4.py` prints every number the text uses. Every printed number
is then added to `check_paperb_tables.py`, `check_paperb_evidence.py` or
`check_paperb_figures.py` before it enters the paper. Also in Phase 4: MSER-5 on
`pilot_convergence.json` (m7).

## 9. What has been seen before this plan

- World 70000 under default settings only (the regression; identical to the logs).
- Four delivered pruning-control trajectories, rerun to check the B1 flag (identical).
- Pilot world 60000, one trajectory per new arm type, for timing. It printed blocking
  as a sanity check, among them `fastwide` 3.7%, PTH3 4.2% and MESH 23.4% (aware
  search, Study 2 setting). This is one pilot world and it is not used in any result.
- Pilot worlds 60000 to 60004: MESH blocking at the calibration rates (Section 1).

Files: `runs/paperb_rev4/pilot/` and `runs/paperb_rev4/regression/`.

## 10. Notes after approval

(Dated entries only.)

- 20 Dec 2026: approved as drafted. Launch order: arms 1 and 2, then 3 to 12 in
  table order. Output under `runs/paperb_rev4/<arm>/`.
- 20 Dec 2026, 22:25: arms 1 and 2 finished. The B2 rule fired: the delay-promise
  share of first-attempt failures is 78.7 to 99.3% per summary (34.0% for WIDE).
  Arm 13 is queued after arm 12 as Section 6 requires
  (`scripts/launch_rev4_arm13.sh`, 1,080 trajectories). This follows the plan; it
  is not a change to it. No stop condition has been met so far (Section 7; the
  WIDE vs PTH3 check waits for arm 3).
- 21 Dec 2026, 02:30: arms 3 to 12 finished (all exit 0; arm 11 reproduces the
  delivered Study 5 on worlds 70000 to 70009, 1,080 of 1,080 trajectories). The STOP
  RULE FIRED: the WIDE vs PTH3 winner flips in 2 of 8 stress settings (light_load,
  heavy_load). Rewriting of the title, abstract and conclusion waits for review.
  Arm 13 continues. Outputs: `runs/paperb_rev4/headline_after_arm12.txt`,
  `stress_wide_vs_pth3.txt`.
- 21 Dec 2026, 02:50: arm 13 finished; the delay term changes no summary's blocking
  by more than 0.16 pp (`arm13_drift_delay.txt`).
- 21 Dec 2026: the project lead reviewed the stop-rule report and chose the proposed
  framing. The title question stays. The answer becomes: under the aware search one
  widest entry per pair (WIDE) matches three pathlets at about 12% of the bytes;
  pathlets clearly pay off only under tight delay bounds and in the USNET interior;
  the search matters more than the summary; fastwide is reported as a negative
  result. The statistics and arms are unchanged.
