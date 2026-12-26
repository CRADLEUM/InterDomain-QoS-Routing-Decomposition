# When Do More Pathlets Help? Search, Retries and Stale State in QoS Routing for Multi-Domain SDN

Replication archive, version 2.0.3 (26 December 2026), for the article of
this title by M. K. Uludag, M. Karakus, E. Guler, F. Ayaz, K. Nahrstedt
and S. Uludag. The DOI of this version is 10.5281/zenodo.25665463. The DOI
of all versions is 10.5281/zenodo.25405092. This version carries the new title
of the article. The simulation programs, the run records and the numerical
results are the same as in version 2.0.2. The programs that compare the
article with the records match the text of the article of 26 December 2026.
Version 1.0.0 holds earlier experiments that the article does not use.

The archive holds the records of all runs behind the article, the plans that
were written before the planned runs, and the programs that recompute the
numerical results. The runs are the original studies, the exploratory retry
runs and Experiments A, B and C on new worlds. The manuscript and the
correspondence are distributed separately. Programs and data are under the
MIT License (`LICENSE`). `CITATION.cff` gives the citation.

## Verify a fresh extraction

Use Linux and CPython 3.14.4 with NumPy 2.3.5, SciPy 1.16.3 and PyYAML
6.0.3. In a fresh virtual environment, run the commands below from the
directory that contains `verify.py`. Leave Python assertions enabled.

```sh
python3 -m pip install -r simulator/requirements.txt
python3 -B verify.py
```

Verification does not require a compiler or network access after the
dependencies are installed. Set `CHECK_WORKERS=1` to reduce concurrent
memory use. To check only the release files, use `sha256sum -c SHA256SUMS`.

The verifier checks the file digests, parses strict JSON, checks the
source hashes and accounting for 15,860 trajectory records,
recomputes the archived table cells and figure coordinates, and verifies
the exploratory replay. It compares two search rules against exhaustive
enumeration on 5,000 small fixed views. It reconstructs the validation
inputs, checks the stored decisions and costs and recomputes the new
paired analyses. This checks the numerical evidence from the archived
runs without re-simulating the full policy grid.

## Read the data

All paths below are relative to `simulator/`.

| Location | Evidence |
|---|---|
| `runs/paperb_rev2/` | Earlier baseline studies and the pilot convergence series. These include overlapping worlds. |
| `runs/paperb_rev4/PLAN.md` | Earlier plan, prior exposure, contrast family, reporting rule and dated decisions. |
| `runs/paperb_rev4/a01*` through `a13*` | Fifteen result files. The keys in `scripts/paperb_rev4_data.py` map analyses to files. Each entry in a setting's list contains the counts for one world. |
| `runs/paperb_rev4/pilot/` and `regression/` | Calibration, timing and default-option controls. |
| `runs/paperb_rev4/tables/` and `analysis/figs/` | The original numerical table rows and four editable figure sources. |
| `runs/paperb_rev4/rq3_replay/` | The exploratory one-attempt runs, same-state replay, examples and instructions. |
| `runs/paperb_rev5/PLAN.md` and `PLAN.sha256` | Protocol of Experiments A and B, written before their runs and kept byte for byte. |
| `runs/paperb_rev5/A/` | Forty paired worlds with 16 trajectories each. The parity records refer to earlier simulations, outside the 640 trajectories of the experiment. |
| `runs/paperb_rev5/B/` | Twenty other worlds with 80 trajectories each. The separate pilot comparison covers the five summaries and both ceilings. The B README defines the cost and per-class fields. |
| `runs/paperb_rev5/PLAN_C.md` and `PLAN_C.sha256` | Protocol of Experiment C, written after A and B were complete and before its own runs, and kept byte for byte. |
| `runs/paperb_rev5/C/` | Forty further worlds with 16 trajectories each, at four commit delays. The parity and Python reference records refer to earlier worlds, outside the 640 trajectories. |
| `runs/paperb_rev5/installers/` | Exploratory one-attempt runs under the two alternative installers on the 20 original worlds, with three-attempt reruns that reproduce Study 7. |
| `runs/paperb_rev5/rankers/` | Exploratory one-attempt runs under max-margin ranking on the 20 original worlds, with three-attempt reruns that reproduce Study 2. |
| `runs/paperb_rev5/analysis/` | Recomputed estimates, contrasts, marginal intervals, per-class statistics and table sources. |

The original studies share 20 worlds, numbered 70000–70019. The post hoc
retry study reuses those worlds. A, B and C use separate sets of new inputs
drawn from the same simulation model. Their indices each start at zero.
One world is the sampling unit. Each trajectory in A, B and C scores 1,600
offers after 400 warm-up arrivals. Each event digit gives the attempt
count plus an offset for an admitted request. The offset is **4 in A and C**
and **3 in B**. Zero always denotes no candidate. Each B budget is an
allowance for publication bytes with per-domain pacing. The actual bytes
spent may differ across policies.

## Rerun Experiments A, B and C

Use a Linux host with g++ supporting C++17. The drivers compile into
temporary directories. Use new destinations. Run the following from the
extracted `simulator/` directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
python3 -B scripts/validation_a.py --out "$out/A" --workers 6
python3 -B scripts/validation_a.py --check "$out/A"
python3 -B scripts/validation_b.py --out "$out/B" --mode pilot --workers 8
python3 -B scripts/validation_b.py --out "$out/B" --mode grid --workers 8
python3 -B scripts/validation_b.py --out "$out/B" --mode verify
python3 -B scripts/validation_c.py --out "$out/C" --reference runs/paperb_rev5/C/python_reference.json --workers 6
for file in "$out"/A/*.json "$out"/B/*.json "$out"/C/*.json; do
    cmp "$file" "runs/paperb_rev5/${file#"$out"/}" || exit 1
done
```

The Experiment C driver builds one program per commit delay. Each is the
A and B source with one constant replaced. Before it simulates a new
world it compares the programs with 280 Python reference trajectories
on earlier worlds and reproduces 160 Experiment A trajectories. To
regenerate the 200 Python reference trajectories at commit delays 0, 0.5
and 10 (several CPU hours), run
`python3 -B scripts/validation_c_reference.py --out "$out/reference.json"`
and compare the file with `runs/paperb_rev5/C/python_reference.json`.

The optional Python-to-native comparisons use the same compiler setup.
The first command compares candidate lists and installation outcomes on
pilot snapshots. The second compares complete high-capacity pilot runs.

```sh
python3 -B scripts/check_rev5_candidates.py
python3 -B runs/paperb_rev5/A/check_m64.py --check runs/paperb_rev5/A/m64_pilots.json
```

Use `python3 -B scripts/analyze_validation.py` to recompute and compare
the six CSV files under `runs/paperb_rev5/analysis/`. Use
`python3 -B scripts/validation_exhibits.py` to check the associated table
sources. The corresponding `--write` options regenerate these outputs in
place. Run them only in a working copy. To analyze a rerun instead,
replace the corresponding world JSON files in that working copy first.
Use `python3 -B scripts/validation_c_analysis.py` in the same way for the
two Experiment C CSV files and the Experiment C table.
Run `python3 -B scripts/validation_supplement.py --check` to compare the
supplement source with the checked analyses. Its TeX file is in the same
analysis directory. Compile it separately using a TeX installation.

## Earlier simulations

The original grid is considerably larger. In `simulator/`, use the
following sequence to launch the three groups of runs into a scratch
directory. Adjust the worker count for the available hardware. Simulation
times, creation dates and output directories vary between executions.

```sh
export OUT=$(mktemp -d)
export WORKERS=6
bash scripts/launch_rev4_grid.sh A
bash scripts/launch_rev4_grid.sh B
bash scripts/launch_rev4_arm13.sh
```

See `runs/paperb_rev4/rq3_replay/README.md` for the replay procedure.
The earlier option tests are available via
`python3 -B scripts/test_rev4_options.py`. The archive contains no measured
traffic or peering data.

## Match the author package

Extract the inner manuscript source ZIP into a sibling of `simulator/`
named `Elsevier-CompElecEng`. Copy the letter TeX file and `highlights.txt`
from the author package's `submission_items/` into that sibling. From
`simulator/` run the checks below. They compare selected prose, table
sources and figure source coordinates. The figure check also requires
the named figure PDFs to exist. Inspect their rendering separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scripts/check_paperb_tables.py
python3 -B scripts/check_paperb_evidence.py
python3 -B scripts/check_paperb_figures.py
python3 -B scripts/check_rev5_original.py --paper
python3 -B scripts/check_rev5_triggers.py
python3 -B scripts/check_rev5_installers.py --paper
python3 -B scripts/check_rev5_rankers.py --paper
python3 -B scripts/validation_exhibits.py --paper
python3 -B scripts/validation_c_analysis.py --paper
```

## Changes and provenance

Compared with version 1.0.0, the archive adds Experiments A, B and C, the
exploratory installer and ranking runs, an outcome code for every offer of
the new experiments, the C++ simulation source, the pilot and parity checks,
the numerical analysis, the figure sources and a standalone verifier. It
leaves out machine logs, binaries, editorial files and private notes.

- `SHA256SUMS` fingerprints the distributed files. The historical hashes
  under `provenance/` refer to the originals before export. Use the
  release manifest for checking a download.
- `provenance/normalization.tsv` records all JSON normalization. Undefined
  NaN fields in legacy files become JSON null. Absolute output locations
  in the command and option metadata become relative paths. The exporter
  verifies the parsed content after these changes. No finite numerical
  observation is changed.
- The distribution copy of the earlier plan removes local references,
  preserving its methodological choices, historical interpretation,
  source hashes and decision dates.
- The distributed program files carry no comments and no docstrings. The
  exporter removed them and checked each file. A Python file must keep
  the same syntax tree. The two C++ files keep every line number and
  must compile to the same program, byte for byte. The YAML
  configuration must parse to the same content and the two shell scripts
  to the same tokens. The executed code is therefore unchanged. The
  digests of the files before export are in
  `provenance/original-SHA256SUMS`.
- In four files under `gtnq/interdomain/` (`__init__.py`, `agent.py`,
  `baselines.py` and `reward.py`) comments were reworded after the
  earlier runs and before export. For these four the digests as run are
  the plan digests in `runs/paperb_rev4/SOURCE_EDITS.tsv`. The exporter
  rebuilds the earlier form of each file, checks its digest against the
  plan and checks that it has the same syntax tree, docstrings aside,
  as the file before export.
- `runs/paperb_rev4/SOURCE_EDITS.tsv` lists the 18 source files of the
  earlier plan with two digests: the one in the plan and in every
  output's `meta.sha256`, and the one of the distributed file. The
  verifier checks both. A rerun records the distributed digests.
- `runs/paperb_rev5/A/parity.json` and `runs/paperb_rev5/C/parity.json`
  name the digests of the distributed sources. A complete rerun of
  Experiments A and C with the distributed files wrote them. That rerun
  reproduced all 80 world files and every parity row byte for byte. The
  two original parity files differ from them only in the source digests.
- The input and record manifests under `rq3_replay/` refer to the exported
  files. The original manifests remain alongside the original file hashes
  in `provenance/`. Both are checked against their respective files during
  packaging.
