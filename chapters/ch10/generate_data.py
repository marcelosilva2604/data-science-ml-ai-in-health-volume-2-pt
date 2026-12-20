"""Chapter 9 (Volume 2): synthetic diabetes-program file. Seed 11. Run from any directory.
Case: a primary care network of 30 clinics; 15 clinics, chosen by lot, start a nurse-led diabetes program; for each of 1,445 adults with type 2 diabetes, the change in HbA1c from baseline to 6 months.
Planted truth (kept in truth.csv for checking, not for the reader's analysis):
- change_ij = b0 + b1 (base_ij - 8.5) + b2 (age_ij - 58)/10 + bp * program_j + u_j + v_j (base_ij - 8.5) + e_ij
- b0 = -0.20, b1 = -0.35, b2 = -0.10, bp = -0.30; residual SD 1.0; clinic random intercept SD 0.25 around a mean that grows with the clinic's mean age
  (u_j = 0.045 (agebar_j - 58) + N(0, 0.25^2)), random slope SD of baseline 0.08.
- controlled = 1 if baseline + change < 7.5.
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(11)
J = 30
size = rng.integers(15, 81, J)
agebar = rng.normal(58, 4, J)
prog = rng.permutation(np.r_[np.ones(15, int), np.zeros(15, int)])
u = 0.045 * (agebar - 58) + rng.normal(0, 0.25, J)
v = rng.normal(0, 0.08, J)
rows = []
for j in range(J):
    n = size[j]
    age = np.clip(np.round(rng.normal(agebar[j], 10, n)), 25, 90)
    base = np.clip(np.round(rng.normal(8.6, 1.2, n), 1), 6.5, 13.5)
    ch = -0.20 - 0.35 * (base - 8.5) - 0.10 * (age - 58) / 10 - 0.30 * prog[j] + u[j] + v[j] * (base - 8.5) + rng.normal(0, 1.0, n)
    ch = np.round(ch, 2)
    for i in range(n):
        rows.append((j + 1, prog[j], age[i], base[i], ch[i]))
d = pd.DataFrame(rows, columns=["clinic", "program", "age", "hba1c_base", "change"])
d.insert(0, "patient_id", np.arange(1, len(d) + 1))
d["controlled"] = ((d.hba1c_base + d.change).round(2) < 7.5).astype(int)
(HERE / "data").mkdir(exist_ok=True)
d.to_csv(HERE / "data/diabetes_clinics.csv", index=False)
pd.DataFrame({"clinic": np.arange(1, J + 1), "size": size, "program": prog, "u_true": u, "v_true": v, "agebar_design": agebar}).to_csv(HERE / "data/truth.csv", index=False)
print(len(d), d.groupby("program").size().to_dict())
