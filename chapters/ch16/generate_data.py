"""Chapter 16 (Volume 2, new): recurrent hospitalizations in heart failure with death as a terminal event.
Synthetic data. 800 outpatients randomized 1:1 to a nurse-led telemonitoring program or usual care, enrolled over 12 months and
followed to the end of the study (administrative censoring), so potential follow-up ranges from 365 to 730 days.
Hospitalizations recur with a patient-level gamma frailty shared with the death hazard; the death hazard rises after each admission.
Run: python3 generate_data.py   (seed 20). Writes data/*.csv; the 'by construction' truth is NOT used in the analysis."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
THETA = 0.7          # gamma frailty variance
B_HOSP = dict(program=np.log(0.72), nyha=np.log(1.9), lvef=np.log(1.4), dm=np.log(1.3), age10=np.log(1.2))
B_DEATH = dict(program=np.log(0.85), nyha=np.log(1.7), lvef=np.log(1.3), dm=np.log(1.2), age10=np.log(1.5))
H0, D0, GAP, AFTER = 0.00085, 0.00016, 14, 1.3
def covariates(rng, n):
    age = np.clip(rng.normal(70, 10, n), 40, 95).round(); nyha = rng.binomial(1, 0.45, n); lvef = rng.binomial(1, 0.5, n)
    dm = rng.binomial(1, 0.35, n); prog = rng.permutation(np.r_[np.ones(n // 2), np.zeros(n - n // 2)]).astype(int)
    return pd.DataFrame({"program": prog, "age": age, "nyha34": nyha, "lvef_low": lvef, "diabetes": dm})
def simulate(rng, c, follow):
    n = len(c); z = rng.gamma(1 / THETA, THETA, n); a10 = (c.age.values - 70) / 10
    lh = (B_HOSP["program"] * c.program + B_HOSP["nyha"] * c.nyha34 + B_HOSP["lvef"] * c.lvef_low + B_HOSP["dm"] * c.diabetes + B_HOSP["age10"] * a10)
    ld = (B_DEATH["program"] * c.program + B_DEATH["nyha"] * c.nyha34 + B_DEATH["lvef"] * c.lvef_low + B_DEATH["dm"] * c.diabetes + B_DEATH["age10"] * a10)
    hh = H0 * np.exp(lh) * z; dd = D0 * np.exp(ld) * z
    alive = np.ones(n, bool); death = np.full(n, np.nan); k = np.zeros(n, int); last = np.full(n, -999); ev = []
    for t in range(1, int(follow.max()) + 1):
        on = alive & (t <= follow)
        if not on.any(): break
        dies = on & (rng.random(n) < dd * AFTER ** k); death[dies] = t; alive &= ~dies
        can = on & ~dies & (t - last > GAP); hosp = can & (rng.random(n) < hh)
        for i in np.where(hosp)[0]: ev.append((i, t))
        k += hosp; last = np.where(hosp, t, last)
    return death, pd.DataFrame(ev, columns=["i", "day"]), z
if __name__ == "__main__":
    rng = np.random.default_rng(20); n = 800; c = covariates(rng, n)
    follow = rng.integers(365, 731, n)           # administrative end of follow-up (days from randomization)
    death, ev, z = simulate(rng, c, follow)
    c.insert(0, "patient_id", np.arange(1, n + 1)); c["end_day"] = np.where(np.isnan(death), follow, death).astype(int); c["died"] = (~np.isnan(death)).astype(int)
    c["potential_followup"] = follow
    ev["patient_id"] = ev.i + 1; ev = ev[["patient_id", "day"]]
    (HERE / "data").mkdir(exist_ok=True); c.to_csv(HERE / "data/patients.csv", index=False); ev.to_csv(HERE / "data/admissions.csv", index=False)
    # truth by construction (never shown to the analysis): 20,000 patients per arm followed 730 days with no censoring
    rng2 = np.random.default_rng(99); big = covariates(rng2, 40000); d2, e2, z2 = simulate(rng2, big, np.full(40000, 730))
    rows = []
    for a in (0, 1):
        idx = np.where(big.program.values == a)[0]; m = len(idx)
        for day in (180, 365, 545, 730):
            cnt = ((e2.i.isin(idx)) & (e2.day <= day)).sum() / m; sv = np.mean(np.isnan(d2[idx]) | (d2[idx] > day)); rows.append((a, day, cnt, sv))
    pd.DataFrame(rows, columns=["program", "day", "true_mean_admissions", "true_survival"]).to_csv(HERE / "data/unpublished_by_construction.csv", index=False)
    print(c.describe().T[["mean", "min", "max"]]); print("admissions", len(ev), "died", c.died.mean(), "per patient", len(ev) / n)
    print(pd.read_csv(HERE / "data/unpublished_by_construction.csv"))
