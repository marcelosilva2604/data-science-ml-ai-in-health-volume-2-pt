"""Repeated-trial simulation for the longitudinal chapter: bias of complete-case, LOCF, GEE (independence), random-slope mixed model, and MMRM (unstructured) for the program effect at month 24.
Usage: python3 sim_ch11.py START COUNT  -> data/sim_START.csv (60 trials of 420 children in total, run as four processes)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
import generate_data as G
from common11 import *
start, count = int(sys.argv[1]), int(sys.argv[2]); rows = []
for r in range(start, start + count):
  try:
        rng = np.random.default_rng(3000 + r); arm, age, male, atopy, y, exac, obs = G.simulate(rng, 420)
        p = pd.DataFrame({"patient_id": np.arange(1, 421), "program": arm, "age": age, "male": male, "atopy": atopy}); recs = [(i + 1, G.MONTHS[j], y[i, j], int(exac[i, j])) for i in range(420) for j in range(G.J) if obs[i, j]]
        v = pd.DataFrame(recs, columns=["patient_id", "month", "fev1", "exacerbation"]).merge(p, on="patient_id"); v["j"] = (v.month // 3).astype(int); v["age9"] = v.age - 9
        w = v.pivot(index="patient_id", columns="month", values="fev1").join(p.set_index("patient_id")[["program"]]); c = w[w[24].notna()]; dc = c.groupby("program")[24].mean(); cc = dc[1] - dc[0]
        lo = w[list(G.MONTHS)].ffill(axis=1)[24].groupby(w.program).mean(); locf = lo[1] - lo[0]
        g = smf.gee("fev1 ~ month * program + age9 + male + atopy", groups="patient_id", data=v, cov_struct=sm.cov_struct.Independence()).fit(); gee = 24 * g.params["month:program"] + g.params["program"]
        mm = smf.mixedlm("fev1 ~ month * program + age9 + male + atopy", v, groups=v["patient_id"], re_formula="~month").fit(reml=True, method="powell"); mix = 24 * mm.params["month:program"] + mm.params["program"]
        un = fit_mmrm(v, "un"); rows.append((r, cc, locf, gee, mix, un["beta"][J + 7], np.sqrt(un["cov"][J + 7, J + 7])))
        pd.DataFrame(rows, columns=["rep", "complete_case", "locf", "gee_independence", "mixed_slope", "mmrm_un", "mmrm_un_se"]).to_csv("data/sim_%d.csv" % start, index=False)

  except Exception as e:
    print('rep', r, 'failed', e)
