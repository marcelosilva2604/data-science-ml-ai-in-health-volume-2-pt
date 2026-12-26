"""Shared helpers of Chapter 16 (Volume 2): propensity scores, balance, matching, weighting, doubly robust estimation, difference-in-differences."""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
HERE = Path(__file__).resolve().parent
COV = ["age", "smoker", "hypertension", "bmi", "first_visit", "insured"]
PSF = "program ~ age + smoker + hypertension + bmi + first_visit + insured"
def load():
    return pd.read_csv(HERE / "data/patients.csv"), pd.read_csv(HERE / "data/patients_truth.csv")
def add_ps(d, formula=PSF):
    m = smf.logit(formula, d).fit(disp=0); out = d.copy(); out["ps"] = m.predict(d); out["lps"] = np.log(out.ps / (1 - out.ps)); return out, m
def smd(d, col, w=None, group="program"):
    w = np.ones(len(d)) if w is None else np.asarray(w, float); a = d[group].to_numpy() == 1
    def wm(x, ww): return np.sum(ww * x) / np.sum(ww)
    def wv(x, ww): m = wm(x, ww); return np.sum(ww * (x - m) ** 2) / np.sum(ww)
    x = d[col].to_numpy(float); m1, m0 = wm(x[a], w[a]), wm(x[~a], w[~a]); s = np.sqrt((wv(x[a], w[a]) + wv(x[~a], w[~a])) / 2); return (m1 - m0) / s
def balance(d, w=None): return {c: smd(d, c, w) for c in COV}
def iptw_ate(d, stabilized=True, trunc=None):
    ps = d.ps.to_numpy(); a = d.program.to_numpy(); w = np.where(a == 1, 1 / ps, 1 / (1 - ps))
    if stabilized: w = np.where(a == 1, a.mean() / ps, (1 - a.mean()) / (1 - ps))
    if trunc is not None: lo, hi = np.percentile(w, [trunc, 100 - trunc]); w = np.clip(w, lo, hi)
    y = d.birth_weight.to_numpy(); return np.sum(w[a == 1] * y[a == 1]) / np.sum(w[a == 1]) - np.sum(w[a == 0] * y[a == 0]) / np.sum(w[a == 0]), w
def iptw_att(d):
    ps = d.ps.to_numpy(); a = d.program.to_numpy(); w = np.where(a == 1, 1.0, ps / (1 - ps)); y = d.birth_weight.to_numpy()
    return np.sum(w[a == 1] * y[a == 1]) / np.sum(w[a == 1]) - np.sum(w[a == 0] * y[a == 0]) / np.sum(w[a == 0]), w
def match_att(d, caliper_sd=0.2, seed=0):
    """1:1 nearest-neighbor matching on the logit of the propensity score, without replacement, treated in random order, with a caliper of caliper_sd standard deviations of the logit."""
    rng = np.random.default_rng(seed); t = d[d.program == 1]; c = d[d.program == 0]; cal = caliper_sd * d.lps.std(); order = rng.permutation(len(t)); avail = np.ones(len(c), bool); cl = c.lps.to_numpy(); pairs = []
    for i in order:
        dist = np.abs(cl - t.lps.iloc[i]); dist[~avail] = np.inf; j = int(np.argmin(dist))
        if dist[j] <= cal: avail[j] = False; pairs.append((t.index[i], c.index[j]))
    ti = [p[0] for p in pairs]; ci = [p[1] for p in pairs]; return pairs, d.loc[ti].birth_weight.mean() - d.loc[ci].birth_weight.mean(), pd.concat([d.loc[ti], d.loc[ci]])
def aipw_ate(d):
    """Augmented IPW: outcome models by arm + propensity score."""
    m1 = smf.ols("birth_weight ~ age + smoker + hypertension + bmi + first_visit + insured", d[d.program == 1]).fit(); m0 = smf.ols("birth_weight ~ age + smoker + hypertension + bmi + first_visit + insured", d[d.program == 0]).fit()
    mu1, mu0 = m1.predict(d), m0.predict(d); a = d.program.to_numpy(); y = d.birth_weight.to_numpy(); ps = d.ps.to_numpy()
    return np.mean(mu1 - mu0 + a * (y - mu1) / ps - (1 - a) * (y - mu0) / (1 - ps))
def regression_ate(d):
    m = smf.ols("birth_weight ~ program + age + smoker + hypertension + bmi + first_visit + insured", d).fit(); return m.params["program"], m
def boot(d, fn, B=200, seed=5):
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        s = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True); v.append(fn(s))
    v = np.array(v); return np.percentile(v, [2.5, 97.5]), v.std(ddof=1)
