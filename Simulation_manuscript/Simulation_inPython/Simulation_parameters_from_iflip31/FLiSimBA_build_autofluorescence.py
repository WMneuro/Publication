"""Build the autofluorescence .mat file for FLiSimBA from the sham recordings.

Uses the same manifest and settings as FLiSimBA_param_finder.py. For each sham
it takes the decay with the _BG00n light already subtracted, removes the flat
background that is left, then averages sessions within each mouse and mice together.
Only the processed files are needed.
"""

import matplotlib.pyplot as plt
import numpy as np
from iflip3 import fit_target
from lutaslab_photometry.lifetime_workflows import (
    load_processed_lifetime_session, read_lifetime_manifest)
from lutaslab_photometry.session_manifest import filter_manifest_sessions
from scipy.io import savemat

# Keep these the same as in FLiSimBA_param_finder.py
MANIFEST = r""   # the sham manifest (SHAM_MANIFEST in param_finder)
DATA_ROOT = r"Z:\Photometry"
SHAM = {"group": "Sham", "condition": "Baseline"}
AFTERPULSE = 0.03

RAW_BINS = 126   # bins in the .iFLiP3 files
N_BINS = 125     # bins in one 12.5 ns laser period (80 MHz)
OUTPUT = "autofluorescence_125.mat"
PLOT = "autofluorescence_125.png"


def background_free(row, session):
    """Photons per sample without the _BG00n light, and the flat photons per bin left over.

    The processed file already stores the decay after the BG00n and
    afterpulse subtraction, so the raw files are not needed.
    """
    fit, qc = session.metadata["lifetime_fit"], session.metadata["lifetime_fit_qc"]
    raw = session.continuous["raw_intensity"].values
    decay = np.array(qc["full_aggregate_decay"])
    total = decay.sum() / raw.size / (1 - AFTERPULSE)   # adds the afterpulse back
    removed = raw.mean() - total
    if removed < 0.001 * raw.mean():
        raise ValueError(f"{row['mouse']} {row['date']} run {row['run']}: no _BG00n file was "
                         "subtracted. Fill in background_path and preprocess again.")
    # Fit the flat part on the whole recording, which is steadier than per sample
    window = np.array(qc["aggregate_decay"])
    target = fit_target(
        np.array(qc["lifetime_time_ns"]), window[:, None], lifetimes=fit["lifetimes_ns"],
        t0=fit["t0_ns"], irf_sigma=fit["irf_sigma_ns"], pulse_interval=12.5,
        fit_background=True, weighting="none" if (window < 0).any() else "poisson")
    flat = target.fitted_background_counts[0] / window.size / raw.size
    return total, removed, flat, decay / raw.size


def autofluorescence_shape(row):
    """Return the time axis and the background-free sham histogram, summing to 1."""
    session, _ = load_processed_lifetime_session("iflip3", row, DATA_ROOT)
    total, removed, flat, counts = background_free(row, session)
    if counts.size != RAW_BINS:
        raise ValueError(f"{row['mouse']} has {counts.size} bins, expected {RAW_BINS}")
    time = np.array(session.metadata["lifetime_fit_qc"]["full_lifetime_time_ns"])
    # The last bin starts at 12.5 ns, which is time 0 of the next laser pulse
    print(f"Last bin: {counts[-1]:.1f} photons per sample, bin before it: {counts[-2]:.1f}")
    counts[0] += counts[-1]
    shape = counts[:N_BINS] - flat
    print(f"{row['mouse']} {row['date']} run {row['run']}: {total:.0f} photons per sample "
          f"after removing {removed:.0f} with _BG00n, {flat * N_BINS / total:.0%} flat "
          f"background, peak at {time[shape.argmax()]:.1f} ns")
    if shape.sum() <= 0:
        raise ValueError(f"{row['mouse']}: the background is larger than the signal")
    return time[:N_BINS], shape / shape.sum()


rows = filter_manifest_sessions(read_lifetime_manifest("iflip3", MANIFEST), **SHAM)
by_mouse = {}
for row in rows:
    time, shape = autofluorescence_shape(row)
    by_mouse.setdefault(row["mouse"], []).append(shape)

mouse_shapes = {mouse: np.mean(shapes, axis=0) for mouse, shapes in by_mouse.items()}
average = np.mean(list(mouse_shapes.values()), axis=0)

# Noise leaves some bins just below zero, and the simulation needs values >= 0
negative = abs(average[average < 0].sum())
average = np.clip(average, 0, None)
average /= average.sum()
print(f"Set {negative:.2%} of the signal to zero (negative bins)")

# "Autofluroescence" is misspelled on purpose: FLiSimBA looks for this exact name
savemat(OUTPUT, {"Autofluroescence_distribution": average.reshape(1, N_BINS)})
print(f"Saved {OUTPUT} from {len(rows)} sessions, {len(by_mouse)} mice")

for mouse, shape in mouse_shapes.items():
    plt.plot(time, shape, lw=1, alpha=0.6, label=mouse)
plt.plot(time, average, "k", lw=2, label="average (saved)")
plt.xlabel("Time (ns)")
plt.ylabel("Fraction of photons")
plt.title("Sham autofluorescence, _BG00n and flat background removed")
plt.legend()
plt.savefig(PLOT, dpi=150)
print(f"Saved {PLOT}")