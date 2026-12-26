"""Chapter 16 (Volume 2): synthetic evaluation of a group prenatal care program (GPC) in a network of 40 primary care clinics. Seed 17. Run from any directory.
Two files built from the same story, with the true effect known by construction:
 (1) patients.csv: 5,000 pregnant women (125 per clinic). Covariates: age (years), smoker, chronic hypertension, pre-pregnancy BMI, week of the first prenatal visit, insured. Enrollment in the program A depends on age (younger women are referred more often), smoking,
     hypertension, BMI, insurance, the week of the first visit, and a clinic effect:
     logit P(A=1) = -0.20 - 0.14 (age - 27) + 0.70 smoker + 0.60 hypertension + 0.03 (bmi - 25) + 0.40 insured - 0.06 (first_visit - 10) + clinic effect.
     Birth weight (g): Y(a) = 3250 + 14 (age - 27) - 180 smoker - 150 hypertension + 18 (bmi - 25) + 45 insured - 6 (first_visit - 10) + tau_i a + e, with tau_i = 80 - 5 (age - 27)
     (more benefit in younger women) and e ~ N(0, 440^2), the same e under both a. The true average effect is the mean of tau_i (known by construction).
     No unmeasured confounder: ignorability holds given the covariates, so propensity score methods can work.
 (2) clinic_panel.csv and clinic_panel_trend.csv: 40 clinics x 24 months, mean birth weight of the clinic (500 births per clinic-month); 20 clinics start a clinic-level program in month 13 (treated clinics have a lower level before);
     true effect +50 g in the program clinics after month 12. clinic_panel.csv has parallel trends; clinic_panel_trend.csv adds an extra upward trend of +1.5 g per month in the program clinics (a violation).
Files: patients.csv (what an analyst sees), patients_truth.csv (Y0, Y1, tau: by construction), clinic_panel.csv, clinic_panel_trend.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
expit = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(17); n_cl, per = 40, 125; n = n_cl * per
clinic = np.repeat(np.arange(1, n_cl + 1), per); ceff = rng.normal(0, 0.25, n_cl)[clinic - 1]
age = np.clip(np.round(rng.normal(27, 6, n)), 14, 45); bmi = np.round(np.clip(rng.normal(25, 4.5, n), 16, 50), 1)
smoker = (rng.random(n) < expit(-1.6 - 0.04 * (age - 27))).astype(int); hyper = (rng.random(n) < expit(-2.6 + 0.07 * (age - 27) + 0.05 * (bmi - 25))).astype(int)
first = np.clip(np.round(6 + rng.gamma(2.5, 2.2, n)), 5, 34); insured = (rng.random(n) < expit(0.3 + 0.03 * (age - 27))).astype(int)
A = (rng.random(n) < expit(-0.20 - 0.14 * (age - 27) + 0.70 * smoker + 0.60 * hyper + 0.03 * (bmi - 25) + 0.40 * insured - 0.06 * (first - 10) + ceff)).astype(int)
e = rng.normal(0, 440, n); tau = 80 - 5 * (age - 27)
base = 3250 + 14 * (age - 27) - 180 * smoker - 150 * hyper + 18 * (bmi - 25) + 45 * insured - 6 * (first - 10) + e
Y0 = np.round(base); Y1 = np.round(base + tau); Yobs = np.where(A == 1, Y1, Y0)
ids = np.arange(1, n + 1)
pd.DataFrame({"patient_id": ids, "clinic": clinic, "age": age.astype(int), "smoker": smoker, "hypertension": hyper, "bmi": bmi, "first_visit": first.astype(int), "insured": insured, "program": A, "birth_weight": Yobs.astype(int)}).to_csv(HERE / "data/patients.csv", index=False)
pd.DataFrame({"patient_id": ids, "bw_if_untreated": Y0.astype(int), "bw_if_treated": Y1.astype(int), "effect": np.round(Y1 - Y0, 1)}).to_csv(HERE / "data/patients_truth.csv", index=False)
# clinic panel
rng2 = np.random.default_rng(20); treated = np.zeros(n_cl, int); treated[rng2.choice(n_cl, 20, replace=False)] = 1
level = 3250 - 45 * treated + rng2.normal(0, 25, n_cl)
rows = []; rows2 = []
for c in range(n_cl):
    for t in range(1, 25):
        shock = rng2.normal(0, 20); base = level[c] + 2.0 * t + 10 * np.sin(2 * np.pi * t / 12) + shock; post = int(t >= 13 and treated[c] == 1)
        rows.append((c + 1, t, treated[c], int(t >= 13), post, round(base + 50 * post, 2), 500)); rows2.append((c + 1, t, treated[c], int(t >= 13), post, round(base + 50 * post + 1.5 * t * treated[c], 2), 500))
cols = ["clinic", "month", "treated_clinic", "after", "program_on", "mean_bw", "births"]
pd.DataFrame(rows, columns=cols).to_csv(HERE / "data/clinic_panel.csv", index=False); pd.DataFrame(rows2, columns=cols).to_csv(HERE / "data/clinic_panel_trend.csv", index=False)
print("enrolled", A.mean().round(3), "crude diff", (Yobs[A == 1].mean() - Yobs[A == 0].mean()).round(2), "TRUE ATE", (Y1 - Y0).mean().round(2), "ATT", (Y1 - Y0)[A == 1].mean().round(2), "ATU", (Y1 - Y0)[A == 0].mean().round(2), "age treated/untreated", age[A == 1].mean().round(2), age[A == 0].mean().round(2))
print("share enrolled age<18", A[age < 18].mean().round(3), (age < 18).sum(), "age>=35", A[age >= 35].mean().round(3), (age >= 35).sum(), "smoker", smoker.mean().round(3), "hyper", hyper.mean().round(3))
