"""Synthetic file of Chapter 7 (Volume 2): time to first relapse in children with steroid-sensitive nephrotic syndrome, prednisolone for 8 weeks against 12 weeks.
n = 260 (130 per arm), seed 9. Staggered entry over 18 months, study closed 36 months after the first entry; random loss to follow-up. Run: python3 generate_data.py"""
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(9); HERE = Path(__file__).resolve().parent
n = 260
arm = np.repeat([0, 1], n // 2); rng.shuffle(arm)
age = np.clip(np.round(rng.gamma(4.0, 1.25, n) + 1.5, 1), 1.5, 12.5)          # age at onset, years
male = rng.binomial(1, 0.62, n)
entry = rng.integers(0, 540, n)                                                  # days after day 0 of the study calendar, when the course ended
cap = 1095 - entry                                                               # administrative closure at day 1095
# relapse time: Weibull, shape 0.9, proportional hazards, hazard ratio 0.62 for the 12-week course, higher hazard under age 5
lp = np.log(0.62) * arm + 0.35 * (age < 5)
scale0 = 520.0
u = rng.random(n)
t_event = scale0 * (-np.log(u) / np.exp(lp)) ** (1 / 0.9)
t_drop = rng.exponential(2600, n)                                                # random loss to follow-up
time = np.minimum(np.minimum(t_event, t_drop), cap)
event = (t_event <= np.minimum(t_drop, cap)).astype(int)
reason = np.where(event == 1, "relapse", np.where(t_drop < cap, "lost", "closed"))
time = np.maximum(1, np.ceil(time)).astype(int)
d = pd.DataFrame(dict(patient_id=np.arange(1, n + 1), arm=np.where(arm == 1, "weeks12", "weeks8"), age_onset=age, male=male, entry_day=entry, time_days=time, relapse=event, end_reason=reason))
d.to_csv(HERE / "data/nephrotic.csv", index=False)
print(d.groupby("arm").agg(n=("relapse", "size"), relapses=("relapse", "sum"), med_time=("time_days", "median"), lost=("end_reason", lambda s: (s == "lost").sum()), closed=("end_reason", lambda s: (s == "closed").sum())))
print(d.end_reason.value_counts().to_dict(), d.time_days.describe().round(0).to_dict())
