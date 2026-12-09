"""Repeated-trial simulation for Chapter 16: model-based versus robust standard errors of the Andersen-Gill program effect, 300 trials of 800 patients."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from common16 import *
import generate_data as G
rows = []
for r in range(300):
    rng = np.random.default_rng(1000 + r); cv = G.covariates(rng, 800); fu = rng.integers(365, 731, 800); death, ev, z = G.simulate(rng, cv, fu)
    p = cv.copy(); p.insert(0, "patient_id", np.arange(1, 801)); p["end_day"] = np.where(np.isnan(death), fu, death).astype(int); p["died"] = (~np.isnan(death)).astype(int); p["age10"] = (p.age - 70) / 10
    a = pd.DataFrame({"patient_id": ev.i + 1, "day": ev.day}); c = counting(p, a); b, se, rse = robust_cox(c)
    rows.append((b[0], se[0], rse[0]))
s = pd.DataFrame(rows, columns=["b", "se_model", "se_robust"]); print(s.describe().round(4).to_string())
for nm in ("se_model", "se_robust"):
    cov = ((s.b - 1.96 * s[nm] <= s.b.mean()) & (s.b + 1.96 * s[nm] >= s.b.mean())).mean(); print(nm, "mean", round(s[nm].mean(), 4), "empirical SD", round(s.b.std(), 4), "coverage of the mean estimate", round(cov, 3))
print("mean HR", np.exp(s.b.mean()), "constructed conditional 0.72")
