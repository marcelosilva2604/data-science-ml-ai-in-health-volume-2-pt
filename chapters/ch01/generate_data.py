"""Synthetic data for Chapter 1 (Volume 2): a hospital pharmacy and therapeutics committee and a reduced-dose
anticoagulant protocol for older adults. One file, one row per patient:
  period   earlier (the register of the hospital that adopted the protocol first) or new (the committee's hospital); the reduced-dose protocol is the same
  age      age in years
  bleed    1 if the patient had a major bleed in the 6 months of follow-up, 0 otherwise
  months   months at risk in the 6-month window: the time to the first major bleed, or 6 for a patient without a bleed
The counts are planted: 400 patients in the register with 16 bleeds, 80 patients of the committee's hospital with 6 bleeds.
Run:  python generate_data.py   (seed 2)"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2)

def block(period, n, events, mean_age):
    bleed = np.zeros(n, dtype=int)
    bleed[rng.choice(n, events, replace=False)] = 1
    age = np.clip(np.round(rng.normal(mean_age, 5.5, n)), 75, 99).astype(int)
    return pd.DataFrame({"period": period, "age": age, "bleed": bleed})

d = pd.concat([block("earlier", 400, 16, 82), block("new", 80, 6, 82.5)], ignore_index=True)
d.insert(0, "patient_id", np.arange(1, len(d) + 1))
# follow-up time, drawn from a second generator so that period, age and bleed above stay exactly as before
rng2 = np.random.default_rng(22)
months = np.where(d.bleed == 1, np.round(rng2.uniform(0.4, 5.8, len(d)), 1), 6.0)
d["months"] = months
d.to_csv("data/anticoag.csv", index=False)
print(d.groupby("period").agg(n=("bleed", "size"), bleeds=("bleed", "sum"), mean_age=("age", "mean")))
