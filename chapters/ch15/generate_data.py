"""Chapter 15 (Volume 2): synthetic cohort of adults hospitalized with pneumonia; early corticosteroid (exposure) and 30-day death (outcome). Seed 16. Run from any directory.
The data are generated from a known causal structure, with both potential outcomes (known by construction):
  z  = severity score at admission (standardized), age, diabetes, comorbidity count (0-3), u = frailty (UNMEASURED, N(0,1)), correlated with age.
  A  = early corticosteroid: logit = -0.30 + 1.30 z - 0.02 (age - 68) - 0.50 u - 0.25 diabetes   (the sicker are treated more; the older, the frail, and patients with diabetes less)
  M  = mechanical ventilation within 72 hours (mediator): logit = -2.20 + 0.90 z + 0.02 (age - 68) - 0.70 A   (the drug lowers the need for ventilation)
  Y  = death by 30 days: logit = -2.40 + 1.00 z + 0.040 (age - 68) + 0.70 u + 0.35 comorbidity + 0.30 diabetes - 0.25 A + 1.30 M   (so the total effect of A is the direct -0.25 plus the path through M)
  delirium = delirium during the hospital stay (collider of A and u; it does not affect death): logit = -2.60 + 0.90 z + 0.80 A + 1.30 u
Potential outcomes: M(a), Y(a) = Y(a, M(a)) with the same uniform draws; the true average causal effect (risk difference of death) is the mean of Y(1) - Y(0) in the 6,000 patients.
Files: pneumonia_cohort.csv (what an analyst sees: z, age, diabetes, comorb, steroid, ventilation, delirium, death; frailty u is NOT included), pneumonia_truth.csv (u, Y0, Y1, M0, M1: known by construction).
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
expit = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(16); n = 6000
age = np.clip(np.round(rng.normal(68, 14, n)), 25, 98); u = 0.5 * (age - 68) / 14 + np.sqrt(1 - 0.25) * rng.normal(size=n); z = rng.normal(size=n)
diab = (rng.random(n) < expit(-1.0 + 0.02 * (age - 68))).astype(int); comorb = np.clip(rng.poisson(0.7 + 0.4 * diab + 0.01 * (age - 68), n), 0, 3)
A = (rng.random(n) < expit(-0.30 + 1.30 * z - 0.02 * (age - 68) - 0.50 * u - 0.25 * diab)).astype(int)
uM = rng.random(n); uY = rng.random(n)
M = {a: (uM < expit(-2.2 + 0.9 * z + 0.02 * (age - 68) - 0.7 * a)).astype(int) for a in (0, 1)}
Y = {a: (uY < expit(-2.4 + 1.0 * z + 0.04 * (age - 68) + 0.7 * u + 0.35 * comorb + 0.30 * diab - 0.25 * a + 1.3 * M[a])).astype(int) for a in (0, 1)}
Aobs = A; Mobs = np.where(A == 1, M[1], M[0]); Yobs = np.where(A == 1, Y[1], Y[0])
delirium = (rng.random(n) < expit(-2.6 + 0.9 * z + 0.8 * A + 1.3 * u)).astype(int)
ids = np.arange(1, n + 1)
obs = pd.DataFrame({"patient_id": ids, "severity": np.round(z, 3), "age": age.astype(int), "diabetes": diab, "comorbidity": comorb, "steroid": Aobs, "ventilation": Mobs, "delirium": delirium, "death": Yobs})
tru = pd.DataFrame({"patient_id": ids, "frailty": np.round(u, 3), "death_if_untreated": Y[0], "death_if_treated": Y[1], "ventilation_if_untreated": M[0], "ventilation_if_treated": M[1]})
(HERE / "data").mkdir(exist_ok=True); obs.to_csv(HERE / "data/pneumonia_cohort.csv", index=False); tru.to_csv(HERE / "data/pneumonia_truth.csv", index=False)
print("treated", Aobs.mean().round(3), "death", Yobs.mean().round(3), "crude RD", (Yobs[Aobs == 1].mean() - Yobs[Aobs == 0].mean()).round(4))
print("TRUE ATE risk difference", (Y[1] - Y[0]).mean().round(4), "risks", Y[1].mean().round(4), Y[0].mean().round(4), "ATT", (Y[1] - Y[0])[A == 1].mean().round(4), "direct RD (M fixed at M(0))")
print("ventilation if treated/untreated", M[1].mean().round(3), M[0].mean().round(3), "delirium", delirium.mean().round(3))
