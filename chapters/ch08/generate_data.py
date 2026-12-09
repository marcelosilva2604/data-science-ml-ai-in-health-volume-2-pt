"""Synthetic file of Chapter 8 (Volume 2): central venous catheters in children, time to the first catheter-related bloodstream infection (CRBSI). n = 600 catheters, seed 10.
Daily simulation (365 days at most). CRBSI hazard Weibull shape 1.2 with proportional effects: parenteral nutrition HR 1.8, tunneled catheter HR 0.6, age per 5 years HR 0.72,
neutropenia HR 5.0 in the first 30 days and 1.2 afterwards (non-proportional), antibiotic lock HR 0.80 from the day it starts (time-dependent; started on day 20 to 150 in 45% of the catheters, only if still in place and infection-free).
Competing event: removal of the catheter for another reason or death (constant hazard 0.0005 per day, x1.4 for non-tunneled, x1.5 with parenteral nutrition). Run: python3 generate_data.py"""
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(10); HERE = Path(__file__).resolve().parent
n = 600
age = np.clip(np.round(rng.gamma(2.2, 3.4, n), 1), 0.2, 17.9)
male = rng.binomial(1, 0.54, n)
pn = rng.binomial(1, 0.40, n)
tunneled = rng.binomial(1, 0.50, n)
neutro = rng.binomial(1, 0.20, n)
lock_group = rng.binomial(1, 0.45, n); lock_start = rng.integers(20, 151, n)
lam = 760.0; k = 1.2
time = np.zeros(n, int); status = np.zeros(n, int)       # 0 censored, 1 infection, 2 removal / death
for i in range(n):
    for t in range(1, 366):
        h0 = (k / lam) * (t / lam) ** (k - 1)
        mult = 1.8 ** pn[i] * 0.6 ** tunneled[i] * 0.72 ** ((age[i] - 6) / 5) * (5.0 if (neutro[i] and t <= 30) else (1.2 if neutro[i] else 1.0)) * (0.80 if (lock_group[i] and t > lock_start[i]) else 1.0)
        if rng.random() < 1 - np.exp(-h0 * mult): time[i] = t; status[i] = 1; break
        if rng.random() < 1 - np.exp(-0.0005 * (1.4 if tunneled[i] == 0 else 1.0) * (1.5 if pn[i] else 1.0)): time[i] = t; status[i] = 2; break
        if rng.random() < 0.0004: time[i] = t; status[i] = 0; break              # random loss to follow-up
    else:
        time[i] = 365; status[i] = 0
# the lock actually received: only if the catheter was still in place and infection-free when the lock would start
lock_received = ((lock_group == 1) & (time > lock_start)).astype(int)
d = pd.DataFrame(dict(patient_id=np.arange(1, n + 1), age=age, male=male, pn=pn, tunneled=tunneled, neutropenia=neutro, lock_start=np.where(lock_received == 1, lock_start, 0), time_days=time, status=status))
d.to_csv(HERE / "data/catheters.csv", index=False)
print(d.status.value_counts().to_dict(), "median time", d.time_days.median(), "lock received", int(lock_received.sum()), "age mean %.1f" % d.age.mean())
print(d.groupby("tunneled").status.value_counts().unstack().fillna(0).astype(int).to_dict())
