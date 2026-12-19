"""common.py -- seeds, error laws, power calibration, binomial verdict."""
import zlib
from pathlib import Path
import numpy as np
from scipy import stats, optimize

SEED = 598
ALPHA = 0.05
ROOT = Path(__file__).resolve().parent                 # repository root (scripts and data sit together)
RESULTS = str(ROOT / "results")
Path(RESULTS).mkdir(exist_ok=True)


def rng_for(*parts):
    """Independent stream per cell, stable across runs and run order."""
    key = zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)
    return np.random.default_rng([SEED, key])


def errors(law, n, R, rng):
    """n x R matrix of i.i.d. (hence exchangeable) errors."""
    if law == "gaussian":
        return rng.standard_normal((n, R))
    if law == "t2":
        return rng.standard_t(2, size=(n, R))
    if law == "t1" or law == "cauchy":
        return rng.standard_cauchy((n, R))
    if law == "lognormal":                       # centred and scaled to variance 1
        return (np.exp(rng.standard_normal((n, R))) - np.exp(0.5)) / np.sqrt((np.e - 1) * np.e)
    raise ValueError(law)


def ols_power(b, zz, df, alpha=ALPHA, sigma=1.0):
    """Exact power of the two-sided t-test for Gaussian errors (noncentral t)."""
    c = stats.t.ppf(1 - alpha / 2, df)
    lam = b * np.sqrt(zz) / sigma
    upper = stats.nct.sf(c, df, lam)
    lower = stats.nct.cdf(-c, df, lam)          # negligible for large lam; scipy can return nan there
    if not np.isfinite(upper):
        raise FloatingPointError(f"noncentral t upper tail not finite (df={df}, lam={lam})")
    return float(upper + np.nan_to_num(lower, nan=0.0))


def calibrate_b(zz, df, target, alpha=ALPHA):
    hi = 0.01
    while ols_power(hi, zz, df, alpha) < target:
        hi *= 2
    return optimize.brentq(lambda b: ols_power(b, zz, df, alpha) - target, 0.0, hi, xtol=1e-10)


def mc_se(r, R):
    return float(np.sqrt(r * (1 - r) / R))


def binom_exceeds(k, R, alpha=ALPHA, level=0.05):
    """One-sided binomial test of H: rate <= alpha. Returns (p-value, exceeds?)."""
    pv = float(stats.binom.sf(k - 1, R, alpha))
    return pv, pv < level
