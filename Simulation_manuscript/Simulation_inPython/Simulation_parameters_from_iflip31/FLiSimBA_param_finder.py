import numpy as np
from iflip3 import fit_global, fit_target, periodic_exgaussian_basis, read_iflip3
from lutaslab_photometry.lifetime_workflows import _iflip3_paths as iflip3_paths
from lutaslab_photometry.lifetime_workflows import (
    load_processed_lifetime_session, read_lifetime_manifest)
from lutaslab_photometry.session_manifest import filter_manifest_sessions
from scipy.io import savemat

SENSOR_MANIFEST = r""   # NAc sensor sessions, preprocessed with the shared calibration
SHAM_MANIFEST = r""     # NAc sham sessions, preprocessed with their own fits
DATA_ROOT = r"Z:\Photometry"
SENSOR = {"group": "FLIMDA0.7", "condition": "Baseline"}   # Use only NAc for now, group is sensor or sham, condition is pharmacology
SHAM = {"group": "Sham", "condition": "Baseline"}
AFTERPULSE = 0.03
BG_OUTPUT = "bg_noise_125.mat"   # average _BG00n histogram, used for photon noise

def background_free(row, session):
    """Photons per sample without the _BG00n light, and the flat photons per bin left over.

    The processed file already stores the decay after the _BG00n and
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

def summarize(row):
    session, _ = load_processed_lifetime_session("iflip3", row, DATA_ROOT)
    fit = session.metadata["lifetime_fit"]
    total, removed, flat, _ = background_free(row, session)
    return {
        "mouse": row["mouse"],
        "short_tau": fit["lifetimes_ns"][0],
        "long_tau": fit["lifetimes_ns"][1],
        "t0": fit["t0_ns"],
        "sigma": fit["irf_sigma_ns"],
        "P1": np.nanmean(session.continuous["long_preexponential_fraction"].values),
        "total": total,         # photons per sample after _BG00n subtraction
        "BG_removed": removed,  # photons per sample the _BG00n file took out
        "y0": flat + AFTERPULSE * total / 126,
    }

def corrected_fit(sensor_rows, sham_rows):
    """Refit the sensor after subtracting the sham decay, sharing the lifetimes and IRF.

    Returns the short and long tau, t0, sigma and P1 without autofluorescence.
    """
    def decays(rows):
        by_mouse, info = {}, []
        for row in rows:
            session, _ = load_processed_lifetime_session("iflip3", row, DATA_ROOT)
            decay = background_free(row, session)[3]
            by_mouse.setdefault(row["mouse"], []).append(decay)
            info.append((row["mouse"], decay, session.metadata["lifetime_fit"],
                         np.array(session.metadata["lifetime_fit_qc"]["full_lifetime_time_ns"])))
        return np.mean([np.mean(d, axis=0) for d in by_mouse.values()], axis=0), info

    sham_decay, _ = decays(sham_rows)
    _, sessions = decays(sensor_rows)
    times, curves = [], []
    for _, decay, fit, time in sessions:
        use = (time >= fit["t0_ns"] - 0.3) & (time <= fit["t0_ns"] + 8.0)
        sensor_only = (decay - sham_decay)[use]
        times.append(time[use])
        curves.append((sensor_only / sensor_only.sum())[:, None])
    first = sessions[0][2]
    result = fit_global(
        times[0], curves, pulse_interval=12.5, initial_lifetimes=first["lifetimes_ns"],
        initial_t0=[fit["t0_ns"] for _, _, fit, _ in sessions],
        initial_sigma=first["irf_sigma_ns"], shared_sigma=True, include_background=True,
        weighting="none", max_nfev=250, recording_times=times)
    if not result.success:
        raise RuntimeError(f"The corrected fit did not converge: {result.message}")
    by_mouse = {}
    for (mouse, *_), time, recording in zip(sessions, times, result.recordings):
        areas = [periodic_exgaussian_basis(time, tau, recording.t0, recording.irf_sigma,
                                           12.5).sum() for tau in result.lifetimes]
        short, long = recording.component_counts[0] / areas
        by_mouse.setdefault(mouse, []).append((long / (short + long), recording.t0))
    mice = {mouse: np.mean(values, axis=0) for mouse, values in by_mouse.items()}
    p1, t0 = np.mean(list(mice.values()), axis=0)
    return (*result.lifetimes, t0, result.recordings[0].irf_sigma, p1,
            {mouse: values[0] for mouse, values in mice.items()})

def save_background(rows):
    """Average the sensor sessions' _BG00n histograms, in photons per sample."""
    by_mouse = {}
    for row in rows:
        recording = read_iflip3(iflip3_paths(row, DATA_ROOT)["background_path"])
        counts = recording.data[:, :, 0].mean(axis=1).astype(float)
        counts[0] += counts[-1]   # the last bin belongs to the next laser pulse
        by_mouse.setdefault(row["mouse"], []).append(counts[:125])
    average = np.mean([np.mean(c, axis=0) for c in by_mouse.values()], axis=0)
    savemat(BG_OUTPUT, {"bg": average.reshape(1, 125)})
    print(f"Saved {BG_OUTPUT}: {average.sum():.0f} photons per sample")

def manifest_rows(manifest, selection):
    return filter_manifest_sessions(read_lifetime_manifest("iflip3", manifest), **selection)

def mouse_means(manifest, selection):
    """Average the sessions within each mouse."""
    sessions = [summarize(row) for row in manifest_rows(manifest, selection)]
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
background = sham["y0"] * 125   # 12.5 ns laser period / 0.1 ns bins

sensor_rows = manifest_rows(SENSOR_MANIFEST, SENSOR)
short_tau, long_tau, t0, sigma, true_p1, mouse_p1 = corrected_fit(
    sensor_rows, manifest_rows(SHAM_MANIFEST, SHAM))
save_background(sensor_rows)
true_p1 = round(true_p1, 4)

print("\nFor run_simulation.py line 123 (the fit, autofluorescence not removed):")
print("p1_tau, p2_tau:", sensor["long_tau"], sensor["short_tau"])
print("measured P1, for reference only:", sensor["P1"])
print("\nFor the JSON sensor_parameters (autofluorescence removed):")
print(f"tau {long_tau:.4f}, population {true_p1}")
print(f"tau {short_tau:.4f}, population {round(1 - true_p1, 4)}")
print("\nFor build_prf:")
print(f"t0, sigma = {t0:.4f}, {sigma:.4f}")
print("\nPhoton counts and starting background, per sample:")
print("INITIAL_Y0:", sham["y0"])
print("background_distribution:", round(background))
print("autofluorescence_counts:", round(sham["total"] - background))
print("sensor_counts:", round((sensor["total"] - sham["total"]) / (1 + AFTERPULSE)))

# Spread across sensor mice: sets the photon and P1 ranges to simulate
print("\nPer sensor mouse:")
photons = {}
for mouse, m in sensor_mice.items():
    photons[mouse] = (m["total"] - sham["total"]) / (1 + AFTERPULSE)
    print(f"{mouse}: sensor_counts {photons[mouse]:.0f}, measured P1 {m['P1']:.3f}, corrected P1 {mouse_p1[mouse]:.3f}")
p1 = list(mouse_p1.values())
print(f"sensor_counts range: {min(photons.values()):.0f} to {max(photons.values()):.0f}")
print(f"Corrected P1 range: {min(p1):.3f} to {max(p1):.3f}")