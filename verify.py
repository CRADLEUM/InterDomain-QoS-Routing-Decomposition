import hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
if not __debug__:
    raise SystemExit("Run with Python assertions enabled.")
base = Path(__file__).resolve().parent
sim = base / "simulator"
def no_constant(value):
    raise ValueError(value)
for line in (base/"SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    path = base / name
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==expected, name
    if name.endswith(".json"):
        json.loads(payload, parse_constant=no_constant)
print("Release digests and strict JSON parsing passed.", flush=True)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.path.insert(0, str(sim/"scripts"))
import paperb_rev4_data as d
import run_paperb_rev4 as runner
edits=[line.split("\t") for line in (sim/"runs/paperb_rev4/SOURCE_EDITS.tsv").read_text().splitlines()[1:]]
assert edits and all(d.plan_hashes()[f]==old!=new for f,old,new in edits)
assert runner.source_fingerprints()==d.source_hashes()
assert sum(len(rows) for arm in d.FILES for rows in d.load(arm).values())==15860
print("Simulation code and 15,860 records verified.", flush=True)
def run(job):
    script,*args=job
    print("Checking",script,flush=True)
    subprocess.run([sys.executable,"-B",script,*args],check=True,cwd=sim)
jobs=[
    ("scripts/check_paperb_tables.py","--stored"),
    ("scripts/check_paperb_figures.py","--sources-only"),
    ("scripts/check_paperb_rq3.py",),
    ("scripts/test_paperb_fixed_view.py",),
    ("scripts/check_rev5_original.py",),
    ("scripts/check_rev5_triggers.py","--data-only"),
    ("runs/paperb_rev5/A/check_inputs.py",),
    ("scripts/validation_a.py","--check","runs/paperb_rev5/A"),
    ("scripts/validation_b.py","--out","runs/paperb_rev5/B","--mode","verify"),
    ("scripts/analyze_validation.py",),
    ("scripts/validation_exhibits.py",),
    ("scripts/validation_c.py","--check","runs/paperb_rev5/C"),
    ("scripts/validation_c_analysis.py",),
    ("scripts/check_rev5_installers.py",),
    ("scripts/check_rev5_rankers.py",),
]
if (sim/"scripts/validation_supplement.py").is_file():
    jobs.append(("scripts/validation_supplement.py","--check"))
d.load.cache_clear()
with ThreadPoolExecutor(max_workers=int(os.environ.get("CHECK_WORKERS","2"))) as pool:
    list(pool.map(run,jobs))
print("Standalone numerical checks passed.")
