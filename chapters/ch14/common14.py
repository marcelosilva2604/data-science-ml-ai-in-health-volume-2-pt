"""Shared helpers of Chapter 12 (Volume 2): survey data, weights, estimators, variance by linearization and replication."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent
def load():
    d = pd.read_csv(HERE / "data/survey_children.csv"); tot = pd.read_csv(HERE / "data/population_totals.csv"); truth = pd.read_csv(HERE / "data/population_truth.csv", index_col=0); return d, tot, truth
def nr_adjust(d, w_col="w_design", cells=("stratum", "urban")):
    """Weighting-class nonresponse adjustment: weights of responders are inflated by (sum of design weights of all sampled)/(sum of design weights of responders) in each cell."""
    out = d.copy(); out["w_nr"] = np.nan
    for key, g in d.groupby(list(cells)):
        f = g[w_col].sum() / g.loc[g.responded == 1, w_col].sum(); out.loc[g.index[g.responded == 1], "w_nr"] = g.loc[g.responded == 1, w_col] * f
    return out
def poststratify(r, tot, w_col="w_nr"):
    """Post-stratification to known counts of children by region x urban."""
    out = r.copy(); out["w_ps"] = out[w_col]
    for _, t in tot.iterrows():
        m = (out.stratum == t.region) & (out.urban == t.urban) & (out.responded == 1); out.loc[m, "w_ps"] = out.loc[m, w_col] * t.children / out.loc[m, w_col].sum()
    return out
def rake(r, tot, w_col="w_nr", iters=50):
    out = r.copy(); w = out[w_col].to_numpy().copy(); resp = (out.responded == 1).to_numpy(); mr = tot.groupby("region").children.sum(); mu = tot.groupby("urban").children.sum()
    for _ in range(iters):
        for v, targ in (("stratum", mr), ("urban", mu)):
            for lev, tv in targ.items():
                m = resp & (out[v].to_numpy() == lev); w[m] *= tv / w[m].sum()
    out["w_rake"] = np.where(resp, w, np.nan); return out
def ratio_est(y, x, w): return (w * y).sum() / (w * x).sum()
def lin_var_ratio(d, y, x, w):
    """Linearization variance of the ratio of weighted totals, stratified, PSUs as ultimate clusters (with-replacement approximation, no fpc)."""
    r = (w * y).sum() / (w * x).sum(); X = (w * x).sum(); e = w * (y - r * x) / X; df = pd.DataFrame({"s": d.stratum.values, "p": d.psu_id.values, "e": e}); z = df.groupby(["s", "p"]).e.sum().reset_index(); v = 0.0; nps = 0
    for s, g in z.groupby("s"): n = len(g); v += n / (n - 1) * ((g.e - g.e.mean()) ** 2).sum(); nps += n
    return r, v, nps - z.s.nunique()
def lin_var_total(d, y, w):
    z = pd.DataFrame({"s": d.stratum.values, "p": d.psu_id.values, "z": w * y}).groupby(["s", "p"]).z.sum().reset_index(); v = 0.0
    for s, g in z.groupby("s"): n = len(g); v += n / (n - 1) * ((g.z - g.z.mean()) ** 2).sum()
    return (w * y).sum(), v
