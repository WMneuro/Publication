"""Build the autofluorescence .mat file for FLiSimBA from the sham recordings.

Uses the same manifest and settings as FLiSimBA_param_finder.py. For each sham
it sums the raw .iFLiP3 histogram and removes the flat background, then averages
sessions within each mouse and mice together. Raw and processed files are both needed.
"""

import matplotlib.pyplot as plt
import numpy as np
from iflip3 import read_iflip3
from lutaslab_photometry.lifetime_workflows import (
    load_processed_lifetime_session, read_lifetime_manifest)
from lutaslab_photometry.lifetime_workflows import _iflip3_paths as iflip3_paths
from lutaslab_photometry.session_manifest import filter_manifest_sessions
from scipy.io import savemat

# Keep these the same as in FLiSimBA_param_finder.py
MANIFEST = r""
DATA_ROOT = r"Z:\Photometry"
SHAM = {"group": "Sham", "condition": "Baseline"}
AFTERPULSE = 0.03

N_BINS = 126
OUTPUT = "autofluorescence_126.mat"
PLOT = "autofluorescence_126.png"


def flat_fraction(row):
    """Share of a sham's photons that are flat background (same math as param_finder)."""
    session, _ = load_processed_lifetime_session("iflip3", row, DATA_ROOT)
    lo, hi = session.metadata["lifetime_fit"]["fit_window_ns"]
    fit_bins = round((hi - lo) / 0.1)
    total = np.nanmean(session.continuous["raw_intensity"].values)
    flat = np.nanmean(
        session.continuous["fitted_flat_background_counts_afterpulse_only"].values)
    y0 = flat / fit_bins + AFTERPULSE * total / N_BINS
    return y0 * N_BINS / total


def autofluorescence_shape(row):
    """Return the time axis and the background-free sham histogram, summing to 1."""
    recording = read_iflip3(iflip3_paths(row, DATA_ROOT)["source_path"])
    counts = recording.data[:, :, 0].sum(axis=1).astype(float)
    if counts.size != N_BINS:
        raise ValueError(f"{recording.path} has {counts.size} bins, expected {N_BINS}")
    flat = flat_fraction(row)
    print(f"{row['mouse']} {row['date']} run {row['run']}: {counts.sum():.0f} photons, "
          f"{flat:.0%} flat background, peak at {recording.lifetime_time[counts.argmax()]:.1f} ns")
    if flat >= 1:
        raise ValueError(f"{recording.path}: the flat background is larger than the signal")
    shape = counts - flat * counts.sum() / N_BINS
    return recording.lifetime_time, shape / shape.sum()


rows = filter_manifest_sessions(read_lifetime_manifest("iflip3", MANIFEST), **SHAM)
by_mouse = {}
for row in rows:
    time, shape = autofluorescence_shape(row)
    by_mouse.setdefault(row["mouse"], []).append(shape)

mouse_shapes = {mouse: np.mean(shapes, axis=0) for mouse, shapes in by_mouse.items()}
average = np.mean(list(mouse_shapes.values()), axis=0)

# the simulation needs values >= 0
negative = abs(average[average < 0].sum())
average = np.clip(average, 0, None)
average /= average.sum()
print(f"Set {negative:.2%} of the signal to zero (negative bins)")

# "Autofluroescence" is misspelled on purpose
savemat(OUTPUT, {"Autofluroescence_distribution": average.reshape(1, N_BINS)})
print(f"Saved {OUTPUT} from {len(rows)} sessions, {len(by_mouse)} mice")

for mouse, shape in mouse_shapes.items():
    plt.plot(time, shape, lw=1, alpha=0.6, label=mouse)
plt.plot(time, average, "k", lw=2, label="average (saved)")
plt.xlabel("Time (ns)")
plt.ylabel("Fraction of photons")
plt.title("Sham autofluorescence, flat background removed")
plt.legend()
plt.savefig(PLOT, dpi=150)
print(f"Saved {PLOT}")