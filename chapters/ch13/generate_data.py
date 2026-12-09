"""Chapter 11 (Volume 2): synthetic chronic kidney disease cohort with planted missing data. Seed 13. Run from any directory.
Case: 1,500 adults with chronic kidney disease followed for two years; outcome = annual change in eGFR (mL/min/1.73 m2 per year, negative = decline);
exposure of interest = log urinary albumin-to-creatinine ratio (log ACR, mg/g) at baseline, which is not measured in every patient.
Complete data (the truth, known by construction):
  age ~ N(62, 12) clipped to 25-90; male ~ Bernoulli(0.55); diabetes ~ Bernoulli(expit(-0.9 + 0.03 (age-62)));
  sbp ~ N(132 + 0.3 (age-62) + 4 diabetes, 16); egfr0 ~ N(52 - 0.35 (age-62) - 4 diabetes, 15) clipped to 15-89;
  log_acr ~ N(3.2 + 0.9 diabetes + 0.015 (sbp-132) - 0.012 (egfr0-52), 0.8^2);
  slope = -1.0 - 0.60 (log_acr - 3.2) - 0.020 (age-62) - 0.50 diabetes - 0.010 (sbp-132) + 0.020 (egfr0-52) + N(0, 1.6^2).
The planted coefficient of log ACR is -0.60 per log unit.
Missing log ACR (three incomplete copies of the same complete file):
  mcar: every patient has probability 0.35 of a missing ACR;
  mar : the probability depends on observed variables only (lower for diabetics and for older age, higher for higher eGFR, and it depends on the OUTCOME: lower when the decline is steeper);
  mnar: the probability depends on the hidden ACR itself (normal, low values are more often not recorded).
Missing OUTCOME (a fourth file, mnaro): the annual change in eGFR is missing with a probability that rises with the steepness of the decline itself (patients who decline faster leave follow-up),
  logit p = -1.2 - 0.55 (slope + 1.0); ACR and the other covariates are complete.
A fourth file, mar3, hides three variables at once (log_acr, sbp, egfr0) under MAR, for chained equations.
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
expit = lambda x: 1 / (1 + np.exp(-x))

def complete(rng, n=1500):
    age = np.clip(rng.normal(62, 12, n), 25, 90); male = rng.binomial(1, 0.55, n)
    diab = rng.binomial(1, expit(-0.9 + 0.03 * (age - 62)))
    sbp = rng.normal(132 + 0.3 * (age - 62) + 4 * diab, 16); egfr0 = np.clip(rng.normal(52 - 0.35 * (age - 62) - 4 * diab, 15), 15, 89)
    lacr = rng.normal(3.2 + 0.9 * diab + 0.015 * (sbp - 132) - 0.012 * (egfr0 - 52), 0.8)
    slope = -1.0 - 0.60 * (lacr - 3.2) - 0.020 * (age - 62) - 0.50 * diab - 0.010 * (sbp - 132) + 0.020 * (egfr0 - 52) + rng.normal(0, 1.6, n)
    return pd.DataFrame({"age": np.round(age, 1), "male": male, "diabetes": diab, "sbp": np.round(sbp), "egfr0": np.round(egfr0, 1), "log_acr": np.round(lacr, 3), "slope": np.round(slope, 2)})

def p_mar(d): return expit(-0.45 - 0.9 * d.diabetes - 0.02 * (d.age - 62) + 0.03 * (d.egfr0 - 52) + 0.55 * (d.slope + 1.0))
def p_mnar(d): return expit(-0.65 - 0.85 * (d.log_acr - 3.2))
def impose(d, kind, rng):
    p = {"mcar": np.full(len(d), 0.35), "mar": p_mar(d), "mnar": p_mnar(d)}[kind]
    out = d.copy(); out.loc[rng.random(len(d)) < p, "log_acr"] = np.nan; return out
def impose_outcome(d, rng):
    out = d.copy(); out.loc[rng.random(len(d)) < expit(-1.2 - 0.55 * (d.slope + 1.0)), "slope"] = np.nan; return out

if __name__ == "__main__":
    rng = np.random.default_rng(13); d = complete(rng); (HERE / "data").mkdir(exist_ok=True)
    d.insert(0, "patient_id", np.arange(1, len(d) + 1)); d.to_csv(HERE / "data/ckd_complete.csv", index=False)
    for kind in ("mcar", "mar", "mnar"):
        o = impose(d, kind, np.random.default_rng({"mcar": 1, "mar": 2, "mnar": 3}[kind])); o.to_csv(HERE / f"data/ckd_{kind}.csv", index=False); print(kind, round(o.log_acr.isna().mean(), 3))
    o = impose_outcome(d, np.random.default_rng(9)); o.to_csv(HERE / "data/ckd_mnaro.csv", index=False); print("mnaro missing slope", round(o.slope.isna().mean(), 3))
    r = np.random.default_rng(4); o = d.copy(); pm = expit(-0.5 - 0.5 * (d.diabetes) + 0.5 * (d.slope + 1.0) + 0.02 * (d.age - 62))
    for col, shift in (("log_acr", 0.0), ("sbp", -0.4), ("egfr0", -0.8)):
        pcol = expit(np.log(pm / (1 - pm)) + shift - 0.3 * (col == "sbp") * 0); o.loc[r.random(len(d)) < pcol * 0.85, col] = np.nan
    o.to_csv(HERE / "data/ckd_mar3.csv", index=False); print("mar3 missing", o[["log_acr", "sbp", "egfr0"]].isna().mean().round(3).to_dict())
    print(d.describe().round(2).T[["mean", "std", "min", "max"]])
