# Inter-Domain QoS Routing under Stale, Aggregated State — Replication Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25405093.svg)](https://doi.org/10.5281/zenodo.25405093)

Code, configurations, trained 10-seed Double-DQN checkpoints, exact pure-NumPy
checkpoint evaluator, and complete JSON logs behind every table and figure in:

> M. K. Uludag, M. Karakus, E. Guler, F. Ayaz, K. Nahrstedt, and S. Uludag,
> **"Inter-Domain QoS Routing under Stale, Aggregated Pathlet State: Decomposing
> Topology Aggregation, Ledger Commit Delay, and Learned Selection,"** 2026.

Companion single-domain study archive:
[`CRADLEUM/Online-QoS-Routing-Decomposition`](https://github.com/CRADLEUM/Online-QoS-Routing-Decomposition)
([DOI: 10.5281/zenodo.25405128](https://doi.org/10.5281/zenodo.25405128))

## Summary of Findings

1. **Staleness channel inversion (E5):** Under `mesh` aggregation across 12
   domains (10 seeds, 200 requests/seed), sweeping refresh period $T_{\mathrm{adv}} \in [10, 320]$
   raises measured post-commit age from `5.2` to `26.4` simulation time units
   and increases advertised-shortest blocking from `0.1700` to `0.1925`, even as
   conditional first-attempt setup failure *falls* from `0.0971` to `0.0679`
   because declined no-candidate requests climb from `0.0860` to `0.1430`.
2. **Stateless rules beat both 64-route retries and Double-DQN:** Under the same
   8-candidate generator, `max_advertised_margin` cuts blocking to `0.1455`–`0.1620`,
   while `age_aware_rule` achieves the lowest setup failure at every period $\ge 20$
   (`0.0404` at period 40; `0.0347` at period 160). Despite a verified `2.16%`
   within-request reward signal, the 115,042-parameter Double-DQN scorer blocks
   `0.1780` (`0.0642` setup failure) at period 40 — losing to both stateless
   rules (`+0.0255`, 95% CI `[+0.0025, +0.0480]`) at `2.0x` median compute time
   (`13.94 ms` vs. `6.95 ms`).
3. **Aggregation fidelity dominates ranking:** Moving from `node` (`0.5160`) to
   `mesh` (`0.1720`) to `pathlet(3)` (`0.1135`, or `0.1055` with margin ranking)
   recovers `0.40` in blocking without inflating setup failures.
4. **Hidden commit-latency cost (Section 6b):** Sweeping modelled commit latency
   $L_c \in [0, 100]$ leaves post-bootstrap commit-dated age nearly flat
   (`17.71`–`19.18`) while true source age reaches `117.71`, the ledger's
   dissemination share reaches `85.9%`, and `age_aware_rule` setup failures
   surge `16.7x` (`0.0136` to `0.2261`).
5. **Local failure-counting reputation fails against capacity inflation (E7):**
   Across four offered loads ($\bar{h} \in \{60,90,120,150\}$) and both fixed
   and adaptive $2\times$ misreporters, adding local reputation produces paired
   blocking differences in `[-0.0085, +0.0050]` with every 95% CI spanning zero.

## Repository Layout

```text
simulator/
  gtnq/          Shared graph/oracle/stats core, encoder, and interdomain/ package
  configs/       base.yaml (shared link-attribute ladder)
  scripts/       run_paperb_e5.py, run_paperb_e7.py, run_paperb_ledger.py,
                 train_interdomain.py, diag_signal_interdomain.py,
                 selfcheck_interdomain.py, eval_paperb_numpy.py,
                 run_paperb_parallel.py, make_figures.py
runs/
  train/               10 trained Double-DQN checkpoints (s0..s9/best.pt, history.json, logs)
  diag_signal.json     Pre-registered reward-signal diagnostic
  e5/                  Fixed-volatility E5 JSONs (p10..p320) + E5_FULL_AGGREGATE.txt
  agg/                 Fixed-volatility aggregation JSONs (node/star/mesh/pathlet) + AGG_AGGREGATE.txt
  e7/                  8-cell E7 misreporter JSONs (fixed/adaptive x d60..d150) + E7_FULL_AGGREGATE.txt
  ledger_sweep.json    Same-record + post-bootstrap commit-latency sweep
  paperb_complete.json Complete 10-seed learned-scorer E5, agg, ablations, q4, and timing
```

## Quick Verification (CPU only, no PyTorch required)

```bash
pip install -r requirements.txt
python3 simulator/scripts/selfcheck_interdomain.py
python3 simulator/scripts/eval_paperb_numpy.py --verify
python3 simulator/scripts/run_paperb_e5.py --aggregate runs/e5
python3 simulator/scripts/run_paperb_e7.py --aggregate runs/e7
python3 simulator/scripts/make_figures.py
```

`eval_paperb_numpy.py --verify` loads `runs/train/s0/best.pt` in pure NumPy and
verifies exact numerical agreement (`< 1e-4`) against PyTorch's validation
checkpoint record in `runs/train/s0/history.json`.

## Acknowledgements

Supported in part by TÜBİTAK project 120E448. Released under the MIT License.
