"""Chapter 10 (Volume 2): synthetic meta-analysis file. Seed 12. Run from any directory.
Case: randomized trials of probiotics to prevent antibiotic-associated diarrhea in children (event counts by arm), published 2004-2023.
Planted truth (kept in truth.csv):
- trial-level log odds ratio = -0.10 (low dose) or -0.40 (high dose) + u_i, u_i ~ N(0, 0.15^2); trials at high risk of bias add -0.15 (bias);
- control-arm risk logit ~ N(logit 0.25, 0.4^2); arm sizes lognormal (median 90, range ~25-450);
- selective publication: a trial with a significant benefit is always published; otherwise it is published with probability 0.35 if it has fewer than 100 children per arm, 0.8 if larger;
- secondary outcome, severe diarrhea needing admission: control risk 0.03 (logit sd 0.3), true log OR -0.2 (same dose pattern, shrunk), generated for the published trials.
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(12)
expit = lambda x: 1 / (1 + np.exp(-x))
rows = []; unpub = []; tid = 0
while len(rows) < 24:
    tid += 1
    year = int(rng.integers(2004, 2024)); high = int(rng.random() < 0.5); rob = rng.choice(["low", "some", "high"], p=[0.4, 0.4, 0.2])
    n = int(np.clip(np.round(np.exp(rng.normal(np.log(90), 0.7))), 25, 450)); n_t = n + int(rng.integers(-5, 6)); n_c = n
    p_c = expit(rng.normal(np.log(0.25 / 0.75), 0.4)); u = rng.normal(0, 0.15)
    theta = (-0.40 if high else -0.10) + u + (-0.15 if rob == "high" else 0.0)
    odds_t = p_c / (1 - p_c) * np.exp(theta); p_t = odds_t / (1 + odds_t)
    e_c = int(rng.binomial(n_c, p_c)); e_t = int(rng.binomial(n_t, p_t))
    # selective publication
    a = np.array([[e_t, n_t - e_t], [e_c, n_c - e_c]]) + 0.5
    lor = np.log(a[0, 0] * a[1, 1] / (a[0, 1] * a[1, 0])); se = np.sqrt((1 / a).sum())
    sig_benefit = lor / se < -1.96
    keep = sig_benefit or rng.random() < (0.35 if n < 100 else 0.8)
    if not keep:
        unpub.append((tid, year, high, rob, n_t, e_t, n_c, e_c)); continue
    ps_c = expit(rng.normal(np.log(0.03 / 0.97), 0.3)); th2 = 0.5 * (theta - u) + u * 0.5
    o2 = ps_c / (1 - ps_c) * np.exp(th2); ps_t = o2 / (1 + o2)
    s_c = int(rng.binomial(n_c, ps_c)); s_t = int(rng.binomial(n_t, ps_t))
    rows.append((len(rows) + 1, year, high, rob, n_t, e_t, n_c, e_c, s_t, s_c, theta, u))
d = pd.DataFrame(rows, columns=["study", "year", "high_dose", "risk_of_bias", "n_prob", "events_prob", "n_ctrl", "events_ctrl", "severe_prob", "severe_ctrl", "theta_true", "u_true"])
d = d.sort_values("year", kind="stable").reset_index(drop=True); d["study"] = np.arange(1, len(d) + 1)
(HERE / "data").mkdir(exist_ok=True)
d.drop(columns=["theta_true", "u_true"]).to_csv(HERE / "data/probiotic_trials.csv", index=False)
d[["study", "theta_true", "u_true"]].to_csv(HERE / "data/truth.csv", index=False)
pd.DataFrame(unpub, columns=["trial", "year", "high_dose", "risk_of_bias", "n_prob", "events_prob", "n_ctrl", "events_ctrl"]).to_csv(HERE / "data/unpublished_by_construction.csv", index=False)
print(len(d), "trials examined before publication filter:", tid, d.groupby("high_dose").size().to_dict(), d.risk_of_bias.value_counts().to_dict())
