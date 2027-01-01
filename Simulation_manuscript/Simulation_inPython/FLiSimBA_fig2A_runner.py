"""Run the Figure 2A simulation grid automatically (Ma et al. 2025, FLiSimBA).

Grid: every P1 from (baseline - 0.1) to (pharmacology max + 0.1) in 0.01 steps,
x every photon count, x 3 conditions:
    sensor_only : autoF, afterpulse, background (and bg noise) off
    sensor_autoF: afterpulse, background (and bg noise) off
    final       : your base JSON as it is
Each cell = one call of the run_simulation.py with N_REPEATS histograms.

The P1 grid is anchored on baseline, so the baseline itself is a grid
column (that column is also Figure 2B). If the pharmacology max does not land
on the grid, it is run as well, in a separate "extra" folder, so the heatmaps
keep even 0.01 spacing.

Output layout (OUT_DIR):
    grid/<cell>/<timestamp>_photon_simulation/...   -> plot with FLiSimBA_fig2A.py OUT_DIR/grid
    extra/<cell>/<timestamp>_photon_simulation/...  -> P1 = max, if off-grid
    grid_plan.csv                                   -> every planned cell

Stop it any time with Ctrl+C (no new cells start; the ones running stop too)
and start it again: finished cells are skipped, unfinished ones are deleted
and redone. OUT_DIR remembers the inputs it was made with (run_inputs.json:
base JSON, IRF, autoF, bg noise, your simulation code, repeats). If any of
them changed, the runner stops instead of mixing old and new results; use a
new OUT_DIR then.

Usage (venv active):
    python FLiSimBA_fig2A_runner.py --plan          # print the grid, run nothing
    python FLiSimBA_fig2A_runner.py --estimate      # time a short run on this PC, print total CPU-hours
    python FLiSimBA_fig2A_runner.py --workers 6     # run everything
"""
import argparse
import hashlib
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

# CONFIG
SIM_DIR = Path(r"C:\Users\meyerwh\FLiSimBA\Simulation_manuscript\Simulation_inPython")
PRF_PATH = "C:\Users\meyerwh\FLiSimBA\Simulation_manuscript\Simulation_inPython\data\irf_125.mat"                  # -> irf_125.mat
AUTOF_PATH = "C:\Users\meyerwh\FLiSimBA\Simulation_manuscript\Simulation_inPython\data\autofluorescence_125.mat"   # -> autofluorescence_125.mat
BASE_JSON = "C:\Users\meyerwh\FLiSimBA\Simulation_manuscript\Simulation_inPython\data\flimda7_parameters.json"             # parameters json
OUT_DIR = Path(r"C:\Users\meyer\FLiSimBA_Fig2\runs")   # outside the git repo on purpose. 

# P1 (autofluorescence-corrected values, as they go in the JSON). PLACEHOLDERS.
BASELINE_P1 = 0.317750209 # Average of P1 baselines from pharmacology recordings
MAX_P1 = 0.317750209 + (0.427662022 - 0.317750209)          # baseline P1 + (P1 peak - P1 pre-pharma baseline)
P1_MARGIN = 0.10       # grid runs from baseline - margin to max + margin
P1_STEP = 0.01
P1_LIMITS = (0.05, 0.95)   # grid is clipped to this range

# Sensor photons per histogram (per 0.1 s window). CURRNETLY PLACEHOLDERS.
PHOTON_LOW = 147_915       # 0.5 x lowest intensity sensor recording per 0.1 s Rounded to the nearest photon.
PHOTON_HIGH = 1_123_955    # ~ 1.5 x the brightest mouse per 0.1 s. rounded to the nearest photon.
N_COUNTS = 12              # log-spaced between LOW and HIGH, rounded to 1000

N_REPEATS = 400
# END CONFIG

CONDITIONS = ["sensor_only", "sensor_autoF", "final"]
OFF_KEYS = {
    "sensor_only": {"autofluorescence_counts": 0, "afterpulse_ratio": 0,
                    "background_distribution": 0, "bg_noise_path": None},
    "sensor_autoF": {"afterpulse_ratio": 0, "background_distribution": 0,
                     "bg_noise_path": None},
    "final": {},
}
DONE_MARK = "CELL_DONE.txt"
INPUTS_FILE = "run_inputs.json"

# Runs run_simulation.main() with its own seed per cell, so every cell has
# independent noise and is reproducible.
_WRAPPER = r'''
import sys, random, numpy as np
seed = int(sys.argv[1]); sim_dir = sys.argv[2]
sys.argv = ["run_simulation.py"] + sys.argv[3:]
sys.path.insert(0, sim_dir)
random.seed(seed); np.random.seed(seed)
random.seed = lambda *a, **k: None
np.random.seed = lambda *a, **k: None
import run_simulation
run_simulation.main()
'''


def _resolve(path):
    p = Path(path)
    return p if p.is_absolute() else SIM_DIR / p


def p1_grid():
    lo, hi = P1_LIMITS
    k_lo = int(np.ceil(round((max(lo, BASELINE_P1 - P1_MARGIN) - BASELINE_P1) / P1_STEP, 6)))
    k_hi = int(np.floor(round((min(hi, MAX_P1 + P1_MARGIN) - BASELINE_P1) / P1_STEP, 6)))
    grid = np.round(BASELINE_P1 + P1_STEP * np.arange(k_lo, k_hi + 1), 4)
    extra = [] if np.any(np.isclose(grid, MAX_P1)) else [round(MAX_P1, 4)]
    return grid, extra


def photon_counts():
    return np.unique(np.round(np.geomspace(PHOTON_LOW, PHOTON_HIGH, N_COUNTS), -3).astype(int))


def cell_name(cond, p1, counts):
    return f"{cond}__P1_{p1:.4f}__N_{int(counts)}"


def cell_seed(cond, p1, counts):
    return zlib.crc32(cell_name(cond, p1, counts).encode()) & 0x7FFFFFFF


def make_params(base, cond, p1, counts):
    params = json.loads(json.dumps(base))
    p1 = round(float(p1), 4)
    p2 = round(1.0 - p1, 4)
    if p1 + p2 != 1:                      # run_simulation needs an exact sum of 1
        p2 = 1.0 - p1
    if p1 + p2 != 1:
        raise ValueError(f"P1={p1}: populations do not sum to exactly 1")
    params["sensor_parameters"][0]["population"] = p1
    params["sensor_parameters"][1]["population"] = p2
    params["sensor_counts"] = int(counts)
    for key, value in OFF_KEYS[cond].items():
        if value is None:
            params.pop(key, None)
        else:
            params[key] = value
    return params


def plan():
    grid, extra = p1_grid()
    counts = photon_counts()
    rows = [dict(group="grid", condition=c, sim_p1=p, sensor_counts=n)
            for c in CONDITIONS for n in counts for p in grid]
    rows += [dict(group="extra", condition=c, sim_p1=p, sensor_counts=n)
             for c in CONDITIONS for n in counts for p in extra]
    return pd.DataFrame(rows), grid, extra, counts


def run_cell(group, cond, p1, counts, base, n_repeats, out_dir):
    name = cell_name(cond, p1, counts)
    cell = out_dir / group / name
    if (cell / DONE_MARK).exists():
        return name, "skipped (done)"
    if cell.exists():
        shutil.rmtree(cell)            # unfinished from an earlier, stopped run
    cell.mkdir(parents=True)
    json_path = cell / f"{name}.json"
    json_path.write_text(json.dumps(make_params(base, cond, p1, counts), indent=2))
    wrapper = cell / "_run.py"
    wrapper.write_text(_WRAPPER)
    cmd = [sys.executable, str(wrapper), str(cell_seed(cond, p1, counts)), str(SIM_DIR),
           "--output", str(cell), "--prf_path", str(_resolve(PRF_PATH)),
           "--autofluorescence_path", str(_resolve(AUTOF_PATH)),
           "--simulation_parameters", str(json_path), "--num_repeats", str(n_repeats)]
    t = time.time()
    proc = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        (cell / "error.log").write_text(proc.stdout[-5000:] + "\n" + proc.stderr[-5000:])
        return name, f"FAILED (see {cell / 'error.log'})"
    raws = list(cell.glob("*_photon_simulation/raw_curves"))
    n_files = len(list(raws[0].glob("simulation_*.csv"))) if len(raws) == 1 else 0
    if n_files != n_repeats:
        return name, f"FAILED ({n_files} of {n_repeats} histograms)"
    json_path.unlink()       # run_simulation copied it into its own folder
    wrapper.unlink()
    (cell / DONE_MARK).write_text(f"seed {cell_seed(cond, p1, counts)}\n")
    return name, f"done in {time.time() - t:.0f} s"


def input_fingerprint():
    """Everything that changes a cell's result, so a resumed run never mixes
    results made with different inputs or code."""
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    base = json.loads(_resolve(BASE_JSON).read_text())
    files = {"base_json": _resolve(BASE_JSON), "prf": _resolve(PRF_PATH),
             "autofluorescence": _resolve(AUTOF_PATH),
             "run_simulation.py": SIM_DIR / "run_simulation.py",
             "photon_population.py": SIM_DIR / "lib" / "photon_population.py",
             "ideal_photon_population.py": SIM_DIR / "lib" / "ideal_photon_population.py"}
    if base.get("bg_noise_path"):
        files["bg_noise"] = _resolve(base["bg_noise_path"])
    fp = {k: sha(v) for k, v in files.items()}
    fp["n_repeats"] = N_REPEATS
    return fp


def check_inputs(out_dir):
    fp = input_fingerprint()
    f = out_dir / INPUTS_FILE
    if f.exists():
        old = json.loads(f.read_text())
        changed = sorted(k for k in set(fp) | set(old) if fp.get(k) != old.get(k))
        if changed:
            sys.exit(f"{out_dir} holds results made with different inputs "
                     f"(changed: {', '.join(changed)}).\n"
                     "Set a new OUT_DIR (or delete the old one) so results are not mixed.")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(fp, indent=2))


def estimate(base, workers):
    """Time a short run at the highest photon count and scale (time ~ photons)."""
    df, *_ = plan()
    n_top = int(df.sensor_counts.max())
    tmp = OUT_DIR / "_estimate"
    shutil.rmtree(tmp, ignore_errors=True)
    t = time.time()
    _, status = run_cell("x", "final", float(df.sim_p1.iloc[0]), n_top, base, 5, tmp)
    sec = time.time() - t
    shutil.rmtree(tmp, ignore_errors=True)
    if not status.startswith("done"):
        sys.exit(f"Test run {status}")
    per_photon = sec / (5 * n_top)        # includes start-up, so slightly pessimistic
    cpu_h = per_photon * N_REPEATS * df.sensor_counts.sum() / 3600
    print(f"Test: 5 repeats at {n_top:,} photons took {sec:.0f} s")
    print(f"Estimated total: {cpu_h:.0f} CPU-hours = about {cpu_h / workers:.0f} h with {workers} workers")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="cells run at the same time (default: CPU cores - 1)")
    ap.add_argument("--plan", action="store_true", help="print the grid and exit")
    ap.add_argument("--estimate", action="store_true", help="time a short run and estimate the total")
    args = ap.parse_args()

    df, grid, extra, counts = plan()
    print(f"P1 grid ({len(grid)}): {grid[0]:.4f} to {grid[-1]:.4f} in {P1_STEP} steps"
          f"{'; extra P1 ' + str(extra) if extra else ''}")
    print(f"Photon counts ({len(counts)}): {', '.join(f'{c:,}' for c in counts)}")
    print(f"{len(df)} cells x {N_REPEATS} repeats")
    if args.plan:
        return

    base = json.loads(_resolve(BASE_JSON).read_text())
    if base.get("bg_noise_path") and not _resolve(base["bg_noise_path"]).exists():
        sys.exit(f"bg_noise_path in {BASE_JSON} does not exist: {base['bg_noise_path']}")
    if args.estimate:
        estimate(base, args.workers)
        return

    check_inputs(OUT_DIR)
    df.to_csv(OUT_DIR / "grid_plan.csv", index=False)
    # Largest photon counts first, so the slow cells don't all land at the end
    df = df.sort_values("sensor_counts", ascending=False)
    pool = cf.ThreadPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(run_cell, r.group, r.condition, r.sim_p1, r.sensor_counts,
                           base, N_REPEATS, OUT_DIR) for r in df.itertuples()]
    failed = 0
    try:
        # Wait in 1 s slices so Ctrl+C is noticed promptly (also on Windows)
        pending, i = set(futures), 0
        while pending:
            done, pending = cf.wait(pending, timeout=1, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                i += 1
                name, status = fut.result()
                failed += status.startswith("FAILED")
                print(f"[{i}/{len(futures)}] {name}: {status}", flush=True)
    except KeyboardInterrupt:
        # Ctrl+C: start no new cells. Cells that were running stop too (Ctrl+C
        # reaches their simulations) and are redone on the next start.
        print("\nStopping: no new cells will start. Run again to resume.", flush=True)
        pool.shutdown(wait=False, cancel_futures=True)
        os._exit(1)
    pool.shutdown()
    print(f"Finished, {failed} failed. Plot with: python FLiSimBA_fig2A.py \"{OUT_DIR / 'grid'}\"")

if __name__ == "__main__":
    main()
