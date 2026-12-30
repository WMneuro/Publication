"""Find the P1 to put in the FLiSimBA JSON.

The measured P1 is pulled away from the sensor's own P1 by autofluorescence. This
builds the histogram FLiSimBA would simulate, fits it the way
the iflip3 python code fits recordings, and adjusts P1 until the fit gives the measured value.
"""

import numpy as np
from iflip3 import fit_target, periodic_exgaussian_basis
from scipy.io import loadmat
from scipy.optimize import brentq

# Copy these from the FLiSimBA_param_finder.py output
MEASURED_P1 = [0.00]   # one or more values, e.g. baseline, drug floor, drug ceiling
LONG_TAU = 0.00
SHORT_TAU = 0.00
T0 = 0.00
SIGMA = 0.00
SENSOR_COUNTS = 0
AUTOFLUORESCENCE_COUNTS = 0
BACKGROUND_DISTRIBUTION = 0

# Made by the two build scripts
IRF_FILE = "irf_125.mat"
AUTOFLUORESCENCE_FILE = "autofluorescence_125.mat"

AFTERPULSE = 0.03
FIT_WINDOW = (-0.3, 8.0)   # ns around T0 ("digiflim")
N_BINS = 125               # 0.1 ns bins in one 12.5 ns laser period

if min(MEASURED_P1 + [LONG_TAU, SHORT_TAU, T0, SIGMA, SENSOR_COUNTS]) <= 0:
    raise SystemExit("Fill in the values at the top of the script first.")
time = np.arange(N_BINS) * 0.1
irf = loadmat(IRF_FILE)["prf"].ravel()
autofluorescence = loadmat(AUTOFLUORESCENCE_FILE)["Autofluroescence_distribution"].ravel()
for name, curve in ((IRF_FILE, irf), (AUTOFLUORESCENCE_FILE, autofluorescence)):
    if curve.size != N_BINS:
        raise SystemExit(f"{name} has {curve.size} bins, expected {N_BINS}")


def simulated_histogram(p1, autofluorescence_counts=AUTOFLUORESCENCE_COUNTS):
    """Average histogram FLiSimBA produces for this P1."""
    long_time = np.arange(2 * N_BINS) * 0.1
    decay = p1 * np.exp(-long_time / LONG_TAU) + (1 - p1) * np.exp(-long_time / SHORT_TAU)
    blurred = np.convolve(decay, irf)
    # Late photons wrap around into the next laser period
    wrapped = np.bincount(np.arange(blurred.size) % N_BINS, weights=blurred)
    sensor = SENSOR_COUNTS * wrapped / wrapped.sum()
    flat = (AFTERPULSE * SENSOR_COUNTS + BACKGROUND_DISTRIBUTION) / N_BINS
    return (sensor + autofluorescence_counts * autofluorescence / autofluorescence.sum()
            + flat)


def fitted_p1(p1, autofluorescence_counts=AUTOFLUORESCENCE_COUNTS):
    """P1 the lab's fit reports for that histogram."""
    use = (time >= T0 + FIT_WINDOW[0]) & (time <= T0 + FIT_WINDOW[1])
    target = fit_target(
        time[use], simulated_histogram(p1, autofluorescence_counts)[use][:, None],
        lifetimes=[SHORT_TAU, LONG_TAU], t0=T0, irf_sigma=SIGMA, pulse_interval=12.5,
        fit_background=True, weighting="none")
    # Turn photon counts into amplitudes, as long_preexponential_fraction does
    short, long = target.component_counts[0] / [window_area(SHORT_TAU, use),
                                                window_area(LONG_TAU, use)]
    return long / (short + long)


def window_area(tau, use):
    """Photons in the fit window for a decay of amplitude 1."""
    return periodic_exgaussian_basis(time[use], tau, T0, SIGMA, 12.5).sum()


# With no autofluorescence, the fit should give back the P1 that went in
check = fitted_p1(0.5, autofluorescence_counts=0)
print(f"IRF check: P1 0.500 without autofluorescence comes back as {check:.3f}")
if abs(check - 0.5) > 0.03:
    raise SystemExit(f"{IRF_FILE} does not line up with T0 and SIGMA. Rebuild it first.")

low, high = fitted_p1(0.001), fitted_p1(0.999)
print(f"Measured P1 can only be between {low:.3f} and {high:.3f} with these settings\n")
for measured in MEASURED_P1:
    if not low < measured < high:
        print(f"Measured {measured:.3f}: no JSON value can produce this")
        continue
    p1 = round(brentq(lambda p: fitted_p1(p) - measured, 0.001, 0.999), 4)
    print(f"Measured {measured:.3f} -> JSON population: {p1:.4f} (long tau), "
          f"{round(1 - p1, 4):.4f} (short tau)   check: fit gives {fitted_p1(p1):.3f}")
