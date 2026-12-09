"""Synthetic file of Chapter 5 (Volume 2): 30-day readmission after a hospital stay for a COPD exacerbation.
2023: development cohort (n = 1000); 2024: later cohort (n = 400). Seed 7. Run: python3 generate_data.py"""
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
HERE = Path(__file__).resolve().parent
def expit(x): return 1 / (1 + np.exp(-x))
def cohort(n, year, start_id):
    age = np.clip(rng.normal(72, 9, n), 45, 95).round().astype(int)
    male = rng.binomial(1, 0.55, n)
    fev1 = np.clip(rng.normal(50 - 0.25 * (age - 72), 15, n), 15, 90).round(0).astype(int)   # % predicted
    smoker = rng.binomial(1, expit(-0.6 - 0.04 * (age - 72)), n)
    prior = np.minimum(rng.poisson(np.exp(0.0 - 0.022 * (fev1 - 50))), 6)
    charlson = np.minimum(rng.poisson(np.exp(0.55 + 0.018 * (age - 72))), 8)
    los = np.maximum(2, np.round(rng.gamma(4.0, 1.5, n) + 0.05 * (50 - fev1) + 0.25 * charlson)).astype(int)
    alone = rng.binomial(1, expit(-1.1 + 0.035 * (age - 72)), n)
    rehab = rng.binomial(1, expit(-0.9 - 0.035 * (age - 72) + 0.022 * (fev1 - 50) - 0.12 * charlson), n)
    shift, slope = (0.0, -0.022) if year == 2023 else (0.40, -0.015)
    lp = (-2.05 + shift + 0.012 * (age - 72) + 0.10 * male + slope * (fev1 - 50) + 0.36 * prior + 0.13 * charlson + 0.055 * (los - 7)
          + 0.32 * alone + 0.18 * smoker - 0.65 * rehab + 0.45 * rehab * alone)
    y = rng.binomial(1, expit(lp))
    d = pd.DataFrame(dict(patient_id=np.arange(start_id, start_id + n), year=year, age=age, male=male, fev1_pct=fev1, current_smoker=smoker,
                          prior_admissions=prior, charlson=charlson, los_days=los, lives_alone=alone, rehab_referral=rehab, home_niv=0, readmit30=y))
    return d
d = pd.concat([cohort(1000, 2023, 1), cohort(400, 2024, 1001)], ignore_index=True)
# a small program of home noninvasive ventilation with telemonitoring: 14 patients of 2023, none readmitted (planted separation)
cand = d[(d.year == 2023) & (d.fev1_pct < 40) & (d.readmit30 == 0)].index
pick = rng.choice(cand, 14, replace=False); d.loc[pick, "home_niv"] = 1
d.to_csv(HERE / "data/copd.csv", index=False)
print(d.groupby("year").agg(n=("readmit30", "size"), readmit=("readmit30", "mean"), age=("age", "mean"), fev1=("fev1_pct", "mean"), rehab=("rehab_referral", "mean"), alone=("lives_alone", "mean"), prior=("prior_admissions", "mean"), los=("los_days", "mean"), niv=("home_niv", "sum")))
print(d.describe().T[["min","mean","max"]])
