"""Plot Figure 2A of Ma et al. 2025 (eLife, FLiSimBA) from the sim.

How runs are recognised: every folder named *_photon_simulation under RUNS_DIR
is one run. The script reads the parameter JSON that run_simulation.py copies into 
that folder, and takes:
    P1            = sensor_parameters[0].population
    photon count  = sensor_counts
    condition     = sensor_only  if autofluorescence_counts == 0
                    sensor_autoF if autoF > 0 and afterpulse_ratio == 0 and
                                    background_distribution == 0
                    final        otherwise (autoF + afterpulse + background,
                                    plus bg noise if bg_noise_path is set)


Fitted P1 and empirical lifetime are computed here from raw_curves/*.csv,
inside the Figure 2 window, as the paper's Methods describe for
Figure 2.

Usage (with venv active):
    python FLiSimBA_fig2A.py       uses RUNS_DIR below
    python FLiSimBA_fig2A.py C:\\  or give the folder

Outputs (in OUT_DIR): fig2A_fitted_P1.png/.svg, fig2A_empirical_lifetime.png/.svg,
fig2A_summary.csv (mean and SD per cell), fig2A_runs.csv (which folder went
into which cell). Each run folder also gets fig2A_metrics.csv (per-histogram
values).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#CONFIG
RUNS_DIR = Path(r"") # Folder that contains run_simulation.py output folders

OUT_DIR = Path(r"") # Where the figures and summary go


PRF_PATH = Path(r"") # IRF used for the fit (the same as --prf_path)

FIT_TAUS = (2.14, 0.69) # update to new values! # Fixed taus for the fit (same as run_simulation.py line 127): (long, short).
 # Fitted P1 = fraction of the long tau.

WINDOW_NS = (1.8, 11.5) # t0 - .3, t0 + 8.0  # Figure 2 window (ns), for both the fit and the empirical lifetime.
# END CONFIG
CMAP = "viridis"

CONDITIONS = ["sensor_only", "sensor_autoF", "final"]
CONDITION_LABELS = {"sensor_only": "Sensor only",
                    "sensor_autoF": "Sensor + autoF",
                    "final": "Final simulated data"}
CONDITION_COLORS = {"sensor_only": "#F28E1C", 
                    "sensor_autoF": "#5BC8DC", 
                    "final": "#B44FA0"} # hunted the colors
METRICS_FILE = "fig2A_metrics.csv"


# runs
def classify(params):
    autof = params.get("autofluorescence_counts", 0)
    ap = params.get("afterpulse_ratio", 0)
    bg = params.get("background_distribution", 0)
    if autof == 0:
        if ap or bg or params.get("bg_noise_path"):
            print("  warning: run has no autoF but has afterpulse/background; "
                  "counted as sensor_only")
        return "sensor_only"
    if ap == 0 and bg == 0:
        return "sensor_autoF"
    return "final"


def find_runs(runs_dir):
    rows = []
    for folder in sorted(runs_dir.rglob("*_photon_simulation")):
        if not folder.is_dir():
            continue
        jsons = list(folder.glob("*.json"))
        raw = folder / "raw_curves"
        if len(jsons) != 1 or not raw.is_dir():
            print(f"  skipped {folder} (needs exactly one .json and a raw_curves folder)")
            continue
        params = json.loads(jsons[0].read_text())
        rows.append(dict(folder=str(folder),
                         condition=classify(params),
                         sim_p1=round(float(params["sensor_parameters"][0]["population"]), 4),
                         sensor_counts=int(params["sensor_counts"]),
                         n_files=len(list(raw.glob("simulation_*.csv")))))
    if not rows:
        sys.exit(f"No *_photon_simulation folders found under {runs_dir}")
    runs = pd.DataFrame(rows)
    # Same cell run more than once: keep the newest folder (names start with a timestamp)
    runs["name"] = runs.folder.map(lambda f: Path(f).name)
    runs = runs.sort_values("name")
    dup = runs.duplicated(["condition", "sim_p1", "sensor_counts"], keep="last")
    for _, r in runs[dup].iterrows():
        print(f"  duplicate cell, older run ignored: {r.folder}")
    return runs[~dup].drop(columns="name")


# metrics
def _window_index(time_ns):
    lo, hi = WINDOW_NS
    eps = 1e-6
    return np.where((time_ns >= lo - eps) & (time_ns < hi - eps))[0]


def empirical_lifetime(hists, time_ns):
    """Mean photon arrival time inside the window, with the window's first
    channel as time 0 (same convention as run_simulation's calc_empirical_lifetime)."""
    idx = _window_index(time_ns)
    t = time_ns[idx] - time_ns[idx[0]]
    c = hists[:, idx]
    return (c * t).sum(axis=1) / c.sum(axis=1)


def _design_matrix(time_ns, irf):
    """Columns: exp(long tau) * IRF, exp(short tau) * IRF, constant.
    Same model as photon_population.exp_model / const_model (circular FFT
    convolution over the full period), with SHG fixed at 0 as in your edit."""
    def conv(x):
        return np.real(np.fft.ifft(np.fft.fft(x) * np.fft.fft(irf)))
    cols = [conv(np.exp(-time_ns / tau)) for tau in FIT_TAUS]
    cols.append(np.ones_like(time_ns))
    return np.column_stack(cols)


def fitted_p1(hists, time_ns, irf):
    """Weighted least-squares fit with taus fixed, inside the window.
    With taus fixed and SHG = 0 the model is linear in (amp1, amp2, y0), so it
    is solved exactly (non-negative), with the weights your code's fit uses
    (1/sqrt(max(count, 1)), 1 for empty channels)."""
    from scipy.optimize import nnls
    idx = _window_index(time_ns)
    A = _design_matrix(time_ns, irf)[idx]
    out = np.empty(len(hists))
    for i, h in enumerate(hists):
        y = h[idx]
        w = np.where(y > 0, 1 / np.sqrt(np.maximum(y, 1)), 1.0)
        coef, _ = nnls(A * w[:, None], y * w)
        out[i] = coef[0] / (coef[0] + coef[1]) if coef[0] + coef[1] > 0 else np.nan
    return out


def load_irf():
    import scipy.io
    return np.asarray(scipy.io.loadmat(PRF_PATH)["prf"]).ravel().astype(float)


def run_metrics(folder, irf):
    """Per-histogram fitted P1 and empirical lifetime for one run (cached)."""
    folder = Path(folder)
    files = sorted((folder / "raw_curves").glob("simulation_*.csv"),
                   key=lambda f: int(f.stem.split("_")[1]))
    cache = folder / METRICS_FILE
    settings = f"{FIT_TAUS}|{WINDOW_NS}|{PRF_PATH}"
    if cache.exists():
        m = pd.read_csv(cache)
        if len(m) == len(files) and (m["settings"] == settings).all():
            return m
    first = pd.read_csv(files[0])
    time_ns = first["time_channel"].to_numpy(dtype=float)
    hists = np.stack([pd.read_csv(f)["counts"].to_numpy(dtype=float) for f in files])
    if len(irf) != hists.shape[1]:
        sys.exit(f"IRF has {len(irf)} bins but histograms in {folder} have {hists.shape[1]}")
    m = pd.DataFrame({"histogram": [f.stem for f in files],
                      "fitted_p1": fitted_p1(hists, time_ns, irf),
                      "emp_lifetime": empirical_lifetime(hists, time_ns),
                      "total_photons": hists.sum(axis=1),
                      "settings": settings})
    m.to_csv(cache, index=False)
    return m


def summarize(runs):
    irf = load_irf()
    rows = []
    for i, r in enumerate(runs.itertuples(), 1):
        print(f"[{i}/{len(runs)}] {r.condition} P1={r.sim_p1} N={r.sensor_counts}", flush=True)
        m = run_metrics(r.folder, irf)
        rows.append(dict(condition=r.condition, sim_p1=r.sim_p1, sensor_counts=r.sensor_counts,
                         n=len(m),
                         fitted_p1_mean=m.fitted_p1.mean(), fitted_p1_sd=m.fitted_p1.std(ddof=1),
                         emp_lifetime_mean=m.emp_lifetime.mean(), emp_lifetime_sd=m.emp_lifetime.std(ddof=1),
                         total_photons_mean=m.total_photons.mean()))
    return pd.DataFrame(rows).sort_values(["condition", "sensor_counts", "sim_p1"])

def write_graphpad(df, out_dir):
    """GraphPad Prism grouped tables (data format "Mean, SD, N"): one CSV per
    metric per simulated P1, rows = sensor photon count, and for each
    condition three columns: Mean, SD, N."""
    gp = out_dir / "graphpad"
    gp.mkdir(exist_ok=True)
    for col, name in [("fitted_p1", "fitted_P1"), ("emp_lifetime", "empirical_lifetime")]:
        for p1 in np.sort(df.sim_p1.unique()):
            sub = df[df.sim_p1 == p1]
            table = pd.DataFrame({"Sensor photons": np.sort(sub.sensor_counts.unique())})
            for cond in CONDITIONS:
                c = sub[sub.condition == cond].set_index("sensor_counts")
                label = CONDITION_LABELS[cond]
                table[f"{label} Mean"] = table["Sensor photons"].map(c[f"{col}_mean"])
                table[f"{label} SD"] = table["Sensor photons"].map(c[f"{col}_sd"])
                table[f"{label} N"] = table["Sensor photons"].map(c["n"]).astype("Int64")
            table.to_csv(gp / f"{name}_P1-{p1:.4f}.csv", index=False)
    print(f"Saved GraphPad tables in {gp}")

# plotting
def _counts_label(n):
    return f"{n / 1e5:.3g}"


def plot(df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p1s = np.sort(df.sim_p1.unique())
    counts = np.sort(df.sensor_counts.unique())
    n_min, n_max = int(df.n.min()), int(df.n.max())
    n_text = f"n = {n_min}" if n_min == n_max else f"n = {n_min}-{n_max}"

    for cond in CONDITIONS:
        k = (df.condition == cond).sum()
        if k < len(p1s) * len(counts):
            print(f"  note: {cond} has {k} of {len(p1s) * len(counts)} cells; missing cells are blank")

    metrics = [("fitted_p1_mean", "Fitted $P_1$", "fig2A_fitted_P1"),
               ("emp_lifetime_mean", "Empirical lifetime (ns)", "fig2A_empirical_lifetime")]
    for col, label, fname in metrics:
        grids = {}
        for cond in CONDITIONS:
            sub = df[df.condition == cond].pivot(index="sensor_counts", columns="sim_p1", values=col)
            grids[cond] = sub.reindex(index=counts, columns=p1s).to_numpy(dtype=float)
        vmin = np.nanmin([np.nanmin(g) if np.isfinite(g).any() else np.nan for g in grids.values()])
        vmax = np.nanmax([np.nanmax(g) if np.isfinite(g).any() else np.nan for g in grids.values()])

        fig = plt.figure(figsize=(12, 3.8))
        gs = fig.add_gridspec(1, 4, width_ratios=[0.06, 1, 1, 1], wspace=0.35)
        for j, cond in enumerate(CONDITIONS):
            ax = fig.add_subplot(gs[0, j + 1])
            im = ax.imshow(np.ma.masked_invalid(grids[cond]), origin="lower", aspect="auto",
                           cmap=CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
            xt = np.arange(0, len(p1s), max(1, len(p1s) // 4))
            ax.set_xticks(xt, [f"{p1s[k]:g}" for k in xt], rotation=45)
            yt = np.arange(0, len(counts), max(1, len(counts) // 4))
            ax.set_yticks(yt, [_counts_label(counts[k]) for k in yt])
            ax.set_xlabel("Simulated $P_1$")
            ax.set_ylabel("Photons (x10$^5$)")
            ax.set_title(CONDITION_LABELS[cond], color=CONDITION_COLORS[cond])
        cax = fig.add_subplot(gs[0, 0])
        fig.colorbar(im, cax=cax)
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("left")
        cax.set_ylabel(label)
        fig.text(0.99, -0.16, f"Simulated data, {n_text} histograms per cell; "
                 f"window {WINDOW_NS[0]}-{WINDOW_NS[1]} ns", ha="right", fontsize=8, color="0.4")
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"{fname}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_dir / (fname + '.png')} (+ .svg)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", nargs="?", default=str(RUNS_DIR),
                    help="folder holding the *_photon_simulation output folders")
    ap.add_argument("--out", default=str(OUT_DIR), help="where figures and CSVs go")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = find_runs(Path(args.runs_dir))
    runs.to_csv(out_dir / "fig2A_runs.csv", index=False)
    print(runs.groupby("condition").size().to_string())
    df = summarize(runs)
    df.to_csv(out_dir / "fig2A_summary.csv", index=False)
    plot(df, out_dir)
    print(f"Saved {out_dir / 'fig2A_summary.csv'} and fig2A_runs.csv")


if __name__ == "__main__":
    main()