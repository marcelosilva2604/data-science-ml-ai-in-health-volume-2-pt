"""Synthetic data for Chapter 2 (Volume 2): the rehabilitation unit of a hospital compares early mobilization (within 24 hours of
surgery) with usual care (first mobilization on day 2 or 3) in adults after hip fracture surgery. One file, one row per patient:
  group  early or usual
  age    age in years
  days   days from surgery to walking 10 meters without help
The outcome is positive and right-skewed: it is generated as lognormal. Planted truth: the geometric mean is 9.0 days under usual care
and 7.6 days under early mobilization (ratio 0.84); the standard deviation on the log scale is 0.45 in both groups. 60 patients per group.
Run:  python generate_data.py   (seed 3)"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
n = 60
usual = np.exp(rng.normal(np.log(9.0), 0.45, n))
early = np.exp(rng.normal(np.log(7.6), 0.45, n))
d = pd.DataFrame({
    "group": ["usual"] * n + ["early"] * n,
    "age": np.clip(np.round(rng.normal(80, 7, 2 * n)), 65, 99).astype(int),
    "days": np.round(np.concatenate([usual, early])).astype(int).clip(1),
})
d = d.sample(frac=1, random_state=3).reset_index(drop=True)
d.insert(0, "patient_id", np.arange(1, 2 * n + 1))
d.to_csv("data/hipwalk.csv", index=False)
g = d.groupby("group")["days"]
print(g.agg(["size", "mean", "median", "std", "min", "max"]))
print("geometric means:", np.exp(np.log(d.days).groupby(d.group).mean()).round(2).to_dict())
