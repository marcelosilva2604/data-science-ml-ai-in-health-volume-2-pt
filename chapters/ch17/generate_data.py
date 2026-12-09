"""Chapter 17 folder (Volume 2, new book chapter 11): FEV1 in children with asthma, repeated measures.
Synthetic data. 420 children aged 6 to 12 with persistent asthma, randomized 1:1 to a school-based self-management program or usual care, FEV1 (% predicted)
measured at months 0, 3, ..., 24 (nine scheduled visits). Random intercept and slope, serially correlated errors, an exacerbation (oral corticosteroid course)
in the previous interval that lowers FEV1 at the visit, monotone dropout that depends on the last observed FEV1 (missing at random) and 4% isolated missed visits.
Run: python3 generate_data.py  (seed 21). The truth by construction (no dropout, 100,000 children) goes to data/unpublished_by_construction.csv."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
MONTHS = np.arange(0, 25, 3); J = len(MONTHS)
B = dict(b0=84.0, age=0.8, atopy=-2.0, slope0=-0.12, slope_prog=0.20, exac=-4.5)
DROP0 = -4.3
DROP1 = {0: 0.12, 1: 0.05}   # dropout depends more on the last FEV1 in usual care than in the program
SD_U0, SD_U1, RHO_U, SD_AR, RHO_AR, SD_E = 9.0, 0.30, -0.15, 4.0, 0.5, 2.5
def simulate(rng, n, dropout=True):
    arm = rng.permutation(np.r_[np.ones(n // 2), np.zeros(n - n // 2)]).astype(int)
    age = np.clip(rng.normal(9, 1.8, n), 6, 12).round(1); male = rng.binomial(1, 0.55, n); atopy = rng.binomial(1, 0.6, n)
    cov = np.array([[SD_U0 ** 2, RHO_U * SD_U0 * SD_U1], [RHO_U * SD_U0 * SD_U1, SD_U1 ** 2]]); u = rng.multivariate_normal([0, 0], cov, n)
    mu0 = B["b0"] + B["age"] * (age - 9) + B["atopy"] * atopy + u[:, 0]; slope = B["slope0"] + B["slope_prog"] * arm + u[:, 1]
    ar = np.zeros((n, J)); ar[:, 0] = rng.normal(0, SD_AR, n)
    for j in range(1, J): ar[:, j] = RHO_AR * ar[:, j - 1] + np.sqrt(1 - RHO_AR ** 2) * rng.normal(0, SD_AR, n)
    exac = np.zeros((n, J), int); y = np.zeros((n, J)); obs = np.ones((n, J), bool); alive = np.ones(n, bool); last = None
    for j in range(J):
        trend = mu0 + slope * MONTHS[j]
        if j > 0:
            lp = -1.6 - 0.045 * (trend - 84.0) - 0.6 * arm; exac[:, j] = rng.random(n) < 1 / (1 + np.exp(-lp))
        y[:, j] = trend + B["exac"] * exac[:, j] + ar[:, j] + rng.normal(0, SD_E, n)
    if dropout:
        stay = np.ones(n, bool)
        for j in range(1, J):
            # monotone dropout before visit j, depending on the FEV1 observed at visit j-1 and on the arm (missing at random)
            lp = DROP0 - np.where(arm == 1, DROP1[1], DROP1[0]) * (y[:, j - 1] - 84.0) + 0.45 * (1 - arm); drop = stay & (rng.random(n) < 1 / (1 + np.exp(-lp))); stay &= ~drop; obs[:, j] &= stay
        miss = rng.random((n, J)) < 0.04; miss[:, 0] = False; obs &= ~miss
    return arm, age, male, atopy, y, exac, obs
if __name__ == "__main__":
    rng = np.random.default_rng(21); n = 420; arm, age, male, atopy, y, exac, obs = simulate(rng, n)
    pat = pd.DataFrame({"patient_id": np.arange(1, n + 1), "program": arm, "age": age, "male": male, "atopy": atopy})
    rows = [(i + 1, MONTHS[j], round(float(y[i, j]), 1), int(exac[i, j])) for i in range(n) for j in range(J) if obs[i, j]]
    vis = pd.DataFrame(rows, columns=["patient_id", "month", "fev1", "exacerbation"])
    (HERE / "data").mkdir(exist_ok=True); pat.to_csv(HERE / "data/patients.csv", index=False); vis.to_csv(HERE / "data/visits.csv", index=False)
    rng2 = np.random.default_rng(99); N = 100000; a2, g2, m2, t2, y2, e2, o2 = simulate(rng2, N, dropout=False)
    tr = pd.DataFrame({"month": np.tile(MONTHS, 2), "program": np.repeat([0, 1], J), "true_mean_fev1": [y2[a2 == a, j].mean() for a in (0, 1) for j in range(J)]})
    tr.to_csv(HERE / "data/unpublished_by_construction.csv", index=False)
    print("children", n, "visits recorded", len(vis), "of", n * J, "; visits at month 24:", int(obs[:, -1].sum()), "; last visit distribution:", np.bincount(obs.cumsum(1).argmax(1) if False else [np.where(obs[i])[0].max() for i in range(n)], minlength=J))
    print(vis.groupby("month").fev1.agg(["count", "mean", "std"]).round(1).T); print(tr.pivot(index="month", columns="program", values="true_mean_fev1").round(2).T)
    print("exacerbations", vis.exacerbation.sum(), "by arm", vis.merge(pat, on="patient_id").groupby("program").exacerbation.mean().round(3).to_dict())
