"""Shared helpers of Chapter 13 (Volume 2): data, standardization (g-formula) by logistic regression, Mantel-Haenszel, E-value."""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
HERE = Path(__file__).resolve().parent
def load():
    return pd.read_csv(HERE / "data/pneumonia_cohort.csv"), pd.read_csv(HERE / "data/pneumonia_truth.csv")
def gformula(d, formula, treat="steroid", out="death"):
    """Fit a logistic outcome model; return the standardized risk difference, risk ratio and the two standardized risks (everyone treated vs nobody treated)."""
    m = smf.logit(formula, d).fit(disp=0); d1 = d.copy(); d1[treat] = 1; d0 = d.copy(); d0[treat] = 0
    r1 = m.predict(d1).mean(); r0 = m.predict(d0).mean(); return r1 - r0, r1 / r0, r1, r0, m
def boot_ci(d, fn, B=500, seed=3):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B): vals.append(fn(d.iloc[rng.integers(0, len(d), len(d))]))
    v = np.array(vals); return np.percentile(v, [2.5, 97.5]), v
def mantel_haenszel_rr(d, strata, treat="steroid", out="death"):
    num = den = 0.0
    for _, g in d.groupby(strata):
        a = ((g[treat] == 1) & (g[out] == 1)).sum(); n1 = (g[treat] == 1).sum(); c = ((g[treat] == 0) & (g[out] == 1)).sum(); n0 = (g[treat] == 0).sum(); N = len(g)
        num += a * n0 / N; den += c * n1 / N
    return num / den
def evalue(rr):
    rr = 1 / rr if rr < 1 else rr; return rr + np.sqrt(rr * (rr - 1))
