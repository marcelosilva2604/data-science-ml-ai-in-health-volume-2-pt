"""Chapter 14 (Volume 2): synthetic evaluation of a community health worker (CHW) program for type 2 diabetes in a network of 40 clinics. Seed 17. Run from any directory.
Two files built from the same story, with the true effect known by construction:
 (1) patients.csv: 5,000 patients (125 per clinic). Covariates: age, female, diabetes duration (years), BMI, insured, baseline HbA1c (%). Enrollment in the CHW program A depends on baseline HbA1c, duration, age, insurance, BMI
     (logit -0.80 + 1.10 (hba1c0 - 8) + 0.03 (duration - 8) - 0.015 (age - 58) + 0.40 insured + 0.03 (bmi - 31) + clinic effect). HbA1c at 12 months:
     Y(a) = 2.2 + 0.72 hba1c0 + 0.006 (age - 58) + 0.010 (bmi - 31) + tau_i a + e, with tau_i = -0.40 - 0.18 (hba1c0 - 8) (more benefit with higher baseline) and e ~ N(0, 0.9^2), the same e under both a.
     The true average effect is the mean of tau_i (known by construction). No unmeasured confounder: ignorability holds given the covariates, so propensity score methods can work.
 (2) clinic_panel.csv and clinic_panel_trend.csv: 40 clinics x 24 months, mean HbA1c of the clinic; 20 clinics start a clinic-level CHW program in month 13 (treated clinics have a higher level at baseline);
     true effect -0.35 in the treated clinics after month 12. clinic_panel.csv has parallel trends; clinic_panel_trend.csv adds an extra downward trend of -0.012 per month in the treated clinics (a violation).
Files: patients.csv (what an analyst sees), patients_truth.csv (Y0, Y1, tau: by construction), clinic_panel.csv, clinic_panel_trend.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
expit = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(17); n_cl, per = 40, 125; n = n_cl * per
clinic = np.repeat(np.arange(1, n_cl + 1), per); ceff = rng.normal(0, 0.25, n_cl)[clinic - 1]
age = np.clip(np.round(rng.normal(58, 11, n)), 25, 90); female = (rng.random(n) < 0.55).astype(int); dur = np.clip(np.round(rng.gamma(3.0, 3.0, n)), 0, 35); bmi = np.round(np.clip(rng.normal(31, 5, n), 18, 55), 1); insured = (rng.random(n) < expit(0.6 + 0.02 * (age - 58))).astype(int)
h0 = np.clip(np.round(7.4 + 0.035 * dur + 0.3 * ceff + rng.gamma(2.0, 0.55, n), 1), 5.8, 14.0)
A = (rng.random(n) < expit(-0.80 + 1.10 * (h0 - 8) + 0.03 * (dur - 8) - 0.015 * (age - 58) + 0.40 * insured + 0.03 * (bmi - 31) + ceff)).astype(int)
e = rng.normal(0, 0.9, n); tau = -0.40 - 0.18 * (h0 - 8); base = 2.2 + 0.72 * h0 + 0.006 * (age - 58) + 0.010 * (bmi - 31) + e
Y0 = np.round(base, 2); Y1 = np.round(base + tau, 2); Yobs = np.where(A == 1, Y1, Y0)
ids = np.arange(1, n + 1)
pd.DataFrame({"patient_id": ids, "clinic": clinic, "age": age.astype(int), "female": female, "duration": dur.astype(int), "bmi": bmi, "insured": insured, "hba1c0": h0, "program": A, "hba1c12": Yobs}).to_csv(HERE / "data/patients.csv", index=False)
pd.DataFrame({"patient_id": ids, "hba1c12_if_untreated": Y0, "hba1c12_if_treated": Y1, "effect": np.round(Y1 - Y0, 3)}).to_csv(HERE / "data/patients_truth.csv", index=False)
# clinic panel
rng2 = np.random.default_rng(18); treated = np.zeros(n_cl, int); treated[rng2.choice(n_cl, 20, replace=False)] = 1
level = 8.0 + 0.35 * treated + rng2.normal(0, 0.25, n_cl); season = rng2.normal(0, 1, 1)[0]
rows = []; rows2 = []
for c in range(n_cl):
    for t in range(1, 25):
        shock = rng2.normal(0, 0.10); base = level[c] - 0.010 * t + 0.08 * np.sin(2 * np.pi * t / 12) + shock; post = int(t >= 13 and treated[c] == 1)
        rows.append((c + 1, t, treated[c], int(t >= 13), post, round(base - 0.35 * post, 3), 120)); rows2.append((c + 1, t, treated[c], int(t >= 13), post, round(base - 0.35 * post - 0.012 * t * treated[c], 3), 120))
cols = ["clinic", "month", "treated_clinic", "after", "program_on", "mean_hba1c", "patients"]
pd.DataFrame(rows, columns=cols).to_csv(HERE / "data/clinic_panel.csv", index=False); pd.DataFrame(rows2, columns=cols).to_csv(HERE / "data/clinic_panel_trend.csv", index=False)
print("enrolled", A.mean().round(3), "crude diff", (Yobs[A == 1].mean() - Yobs[A == 0].mean()).round(3), "TRUE ATE", (Y1 - Y0).mean().round(4), "ATT", (Y1 - Y0)[A == 1].mean().round(4), "ATU", (Y1 - Y0)[A == 0].mean().round(4), "h0 mean treated/untreated", h0[A == 1].mean().round(2), h0[A == 0].mean().round(2))
print("min/max PS-ish: share enrolled with h0>11", A[h0 > 11].mean().round(3), (h0 > 11).sum(), "share enrolled h0<7", A[h0 < 7].mean().round(3), (h0 < 7).sum())
