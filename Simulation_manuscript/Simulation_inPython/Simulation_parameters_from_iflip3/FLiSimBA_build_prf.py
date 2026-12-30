import math
import numpy as np
from scipy.io import savemat


t0, sigma = 0.0, 0.00 # add after running the param_finder script.
# 125 bins of 0.1 ns.
edges = np.arange(126) * 0.1 - 0.1
cdf = np.array([0.5 * (1 + math.erf((e - t0) / (sigma * math.sqrt(2)))) for e in edges])
irf = np.diff(cdf)
irf = irf / irf.sum()
savemat("irf_125.mat", {"prf": irf.reshape(1, 125)})
print("Saved irf_125.mat")