import numpy as np
from lutaslab_photometry.lifetime_workflows import (
    load_processed_lifetime_session, read_lifetime_manifest)
from lutaslab_photometry.session_manifest import filter_manifest_sessions

SENSOR_MANIFEST = r""   # NAc sensor sessions
SHAM_MANIFEST = r""     # NAc sham sessions
DATA_ROOT = r"Z:\Photometry"
SENSOR = {"group": "FLIMDA0.7", "condition": "Baseline"}   # Use only NAc for now, group is sensor or sham, condition is pharmacology
SHAM = {"group": "Sham", "condition": "Baseline"}
AFTERPULSE = 0.03

def summarize(row):
    session, _ = load_processed_lifetime_session("iflip3", row, DATA_ROOT)
    fit = session.metadata["lifetime_fit"]
    mean = lambda name: np.nanmean(session.continuous[name].values)
    lo, hi = fit["fit_window_ns"]
    n_bins = round((hi - lo) / 0.1)
    total = mean("raw_intensity")
    flat = mean("fitted_flat_background_counts_afterpulse_only") / n_bins
    return {
        "mouse": row["mouse"],
        "short_tau": fit["lifetimes_ns"][0],
        "long_tau": fit["lifetimes_ns"][1],
        "t0": fit.get("t0_ns", fit.get("reference_t0_ns")),
        "sigma": fit["irf_sigma_ns"],
        "P1": mean("long_preexponential_fraction"),
        "total": total,
        "y0": flat + AFTERPULSE * total / 126,
    }

def mouse_means(manifest, selection):
    """Average the sessions within each mouse."""
    rows = filter_manifest_sessions(
        read_lifetime_manifest("iflip3", manifest), **selection)
    sessions = [summarize(row) for row in rows]
    for s in sessions:
        print(s)
    mice = sorted({s["mouse"] for s in sessions})
    keys = [k for k in sessions[0] if k != "mouse"]
    return {m: {k: np.mean([s[k] for s in sessions if s["mouse"] == m]) for k in keys}
            for m in mice}

def group_mean(by_mouse):
    """Average across mice, so each mouse counts equally."""
    mice = list(by_mouse.values())
    return {k: np.mean([m[k] for m in mice]) for k in mice[0]}

sensor_mice = mouse_means(SENSOR_MANIFEST, SENSOR)
sensor = group_mean(sensor_mice)
sham = group_mean(mouse_means(SHAM_MANIFEST, SHAM))
background = sham["y0"] * 125

print("long tau, short tau:", sensor["long_tau"], sensor["short_tau"])
print("P1:", sensor["P1"])
print("t0, sigma:", sensor["t0"], sensor["sigma"])
print("INITIAL_Y0:", sham["y0"])
print("background_distribution:", round(background))
print("autofluorescence_counts:", round(sham["total"] - background))
print("sensor_counts:", round((sensor["total"] - sham["total"]) / (1 + AFTERPULSE)))

# Spread across sensor mice: sets the photon and P1 ranges to simulate
print("\nPer sensor mouse:")
photons = {}
for mouse, m in sensor_mice.items():
    photons[mouse] = (m["total"] - sham["total"]) / (1 + AFTERPULSE)
    print(f"{mouse}: sensor_counts {photons[mouse]:.0f}, P1 {m['P1']:.3f}")
p1 = [m["P1"] for m in sensor_mice.values()]
print(f"sensor_counts range: {min(photons.values()):.0f} to {max(photons.values()):.0f}")
print(f"P1 range: {min(p1):.3f} to {max(p1):.3f}")
