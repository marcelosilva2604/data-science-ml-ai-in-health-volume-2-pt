"""Repeated-sampling evaluation for Chapter 12: draw 500 surveys from the finite population (known by construction) with the same design and nonresponse model, and compare estimators. Seed 15."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from common14 import *
pop = pd.read_csv(HERE / "data/population_children.csv.gz"); _, tot, truth = load(); T = pop.vaccinated.mean()
psu = pop.groupby("psu").agg(region=("region", "first"), urban=("urban", "first"), size=("vaccinated", "size")).reset_index(); idx = pop.groupby("psu").indices; rng = np.random.default_rng(15)
expit = lambda x: 1 / (1 + np.exp(-x)); M = psu.groupby("region").size()
def one():
    parts = []
    for h in range(1, 6):
        sel = rng.choice(psu.psu[psu.region == h].values, 24, replace=False)
        for p in sel:
            take = rng.choice(idx[p], 15, replace=False); s = pop.iloc[take].copy(); s["n_psu_region"] = M[h]; s["psu_size"] = len(idx[p]); parts.append(s)
    sm = pd.concat(parts, ignore_index=True); sm["w_design"] = (sm.n_psu_region / 24) * (sm.psu_size / 15)
    pr = expit(1.35 + 0.15 * (sm.region - 3) - 0.55 * sm.urban + 0.30 * (sm.mother_edu - 2.5)); sm["responded"] = (rng.random(len(sm)) < pr).astype(int); sm = sm.rename(columns={"psu": "psu_id"}); sm["stratum"] = sm.region
    sm.loc[sm.responded == 0, "vaccinated"] = np.nan; return sm
R = {k: [] for k in ("unw", "design", "ps")}; cov = {k: 0 for k in R}; B = 500
for b in range(B):
    d = one(); r = d[d.responded == 1]; a = nr_adjust(d); p = poststratify(a, tot); rp = p[p.responded == 1]
    R["unw"].append(r.vaccinated.mean())
    for k, df_, w in (("design", r, "w_design"), ("ps", rp, "w_ps")):
        e, v, dfree = lin_var_ratio(df_, df_.vaccinated.to_numpy(), np.ones(len(df_)), df_[w].to_numpy()); R[k].append(e); cov[k] += abs(e - T) <= 1.96 * np.sqrt(v)
    # unweighted with the simple-random-sample se
    e = R["unw"][-1]; cov["unw"] += abs(e - T) <= 1.96 * np.sqrt(e * (1 - e) / len(r))
print("population coverage %.4f ; %d surveys" % (T, B))
for k, lab in (("unw", "unweighted mean, SRS standard error"), ("design", "design weights, linearization"), ("ps", "nonresponse + post-stratification, linearization")):
    x = np.array(R[k]); print("  %-52s mean %.4f bias %+.4f sd %.4f rmse %.4f coverage of 95%% interval %.3f" % (lab, x.mean(), x.mean() - T, x.std(ddof=1), np.sqrt(((x - T) ** 2).mean()), cov[k] / B))
