"""Shared helpers of Chapter 15 (Volume 2): weekly ILI series, Fourier regression (negative binomial), benchmarks, interval coverage, surveillance thresholds."""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
HERE = Path(__file__).resolve().parent
TRAIN_END = 364
def load():
    d = pd.read_csv(HERE / "data/ili_weekly.csv"); t = pd.read_csv(HERE / "data/ili_truth.csv"); return d, t
def design(d, K=2, shift=True, holiday=True):
    X = pd.DataFrame({"const": 1.0, "t": d.week.to_numpy() / 52.0}, index=d.index)
    for k in range(1, K + 1): X["s%d" % k] = np.sin(2 * np.pi * k * d.week.to_numpy() / 52.18); X["c%d" % k] = np.cos(2 * np.pi * k * d.week.to_numpy() / 52.18)
    if holiday: X["hol"] = d.holiday_week.to_numpy(); X["post"] = (d.week_of_year.to_numpy() == 2).astype(float)
    if shift: X["shift"] = (d.week.to_numpy() >= 313).astype(float)
    return X
def fit_nb(d, X, alpha=None):
    """Negative binomial regression with the dispersion alpha estimated by a Poisson fit and the Pearson statistic (quasi two-step), then a NB2 GLM."""
    p = sm.GLM(d.visits, X, family=sm.families.Poisson()).fit(); mu = p.mu; a = max(((d.visits - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-6) if alpha is None else alpha
    return sm.GLM(d.visits, X, family=sm.families.NegativeBinomial(alpha=a)).fit(), a
def nb_interval(mu, alpha, level):
    n = 1 / alpha; pr = n / (n + mu); lo = stats.nbinom.ppf((1 - level) / 2, n, pr); hi = stats.nbinom.ppf(1 - (1 - level) / 2, n, pr); return lo, hi
def mase(y, f, y_train, m=52):
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m])); return np.mean(np.abs(y - f)) / scale
