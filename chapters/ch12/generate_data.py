"""Chapter 12 (Volume 2): synthetic national child-vaccination survey. Seed 14. Run from any directory.
Finite population (known by construction): children aged 12-23 months in five regions; census areas (PSUs) within regions.
  region sizes (PSUs): 400, 250, 600, 300, 150; PSU size (children 12-23 months) ~ lognormal(mean 120) with an urban/rural type per PSU (urban PSUs larger).
  child: age 12-23 months, mother's education (1 none/primary, 2 lower secondary, 3 upper secondary, 4 tertiary), wealth quintile (1-5),
         distance to the nearest clinic (km); fully vaccinated for age (0/1; all doses due at the age at the interview) from a logistic model:
  logit p = 0.55 + region effect (-0.50, 0.00, 0.30, -0.20, 0.45) + 0.30 (education - 2.5) + 0.12 (wealth - 3) - 0.045 distance - 0.35 urban + PSU random effect N(0, 0.35^2).
Sample (stratified two-stage): 24 PSUs per region by simple random sampling, then 15 children per sampled PSU by simple random sampling -> 1,800 children; PSU sizes and regions differ, so the design weights differ.
Unit nonresponse: probability of responding depends on region, urban area, and education (planted logistic model), so the nonresponse adjustment matters.
Files: survey_children.csv (the 1,800 sampled children with the response indicator and the weights; outcome observed only for responders),
       population_totals.csv (known counts of children by region x urban, as from a census), population_truth.csv (the true coverage by region and overall, known by construction).
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
expit = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(14)
M = {1: 400, 2: 250, 3: 600, 4: 300, 5: 150}; reg_eff = {1: -0.50, 2: 0.00, 3: 0.30, 4: -0.20, 5: 0.45}
rows = []; psu_rows = []; pid = 0
for h, mh in M.items():
    for j in range(mh):
        pid += 1; urban = int(rng.random() < {1: 0.35, 2: 0.45, 3: 0.60, 4: 0.50, 5: 0.40}[h]); size = int(np.clip(np.round(np.exp(rng.normal(np.log(95 if urban == 0 else 150), 0.35))), 30, 450)); u = rng.normal(0, 0.35)
        psu_rows.append((pid, h, urban, size))
        age = rng.integers(12, 24, size); edu = rng.choice([1, 2, 3, 4], size, p=[0.30, 0.30, 0.28, 0.12] if urban == 0 else [0.18, 0.27, 0.35, 0.20]); wealth = np.clip(np.round(rng.normal(2.6 + 0.5 * urban, 1.1, size)), 1, 5).astype(int); dist = np.clip(rng.gamma(2.0, 4.0 if urban == 0 else 2.0, size), 0.2, 40)
        lp = 0.55 + reg_eff[h] + 0.30 * (edu - 2.5) + 0.12 * (wealth - 3) - 0.045 * dist - 0.35 * urban + u; vac = (rng.random(size) < expit(lp)).astype(int)
        rows.append(pd.DataFrame({"psu": pid, "region": h, "urban": urban, "age_months": age, "mother_edu": edu, "wealth": wealth, "distance_km": np.round(dist, 1), "vaccinated": vac}))
pop = pd.concat(rows, ignore_index=True); psu = pd.DataFrame(psu_rows, columns=["psu", "region", "urban", "size"])
truth = pop.groupby("region").vaccinated.agg(["mean", "size"]).rename(columns={"mean": "coverage", "size": "children"}); truth.loc["all"] = [pop.vaccinated.mean(), len(pop)]
tot = pop.groupby(["region", "urban"]).size().rename("children").reset_index()
# sample
samp = []
for h, mh in M.items():
    sel = rng.choice(psu.psu[psu.region == h].values, 24, replace=False)
    for p in sel:
        idx = pop.index[pop.psu == p]; take = rng.choice(idx, 15, replace=False); s = pop.loc[take].copy(); s["n_psu_region"] = mh; s["psu_size"] = int(psu["size"][psu.psu == p].iloc[0]); samp.append(s)
sm = pd.concat(samp, ignore_index=True)
sm["w_design"] = (sm.n_psu_region / 24) * (sm.psu_size / 15)
pr = expit(1.35 + 0.15 * (sm.region - 3) - 0.55 * sm.urban + 0.30 * (sm.mother_edu - 2.5)); sm["responded"] = (rng.random(len(sm)) < pr).astype(int)
sm.loc[sm.responded == 0, ["vaccinated"]] = np.nan
sm = sm.rename(columns={"psu": "psu_id"}); sm.insert(0, "child_id", np.arange(1, len(sm) + 1)); sm["stratum"] = sm.region
out = sm[["child_id", "stratum", "psu_id", "urban", "age_months", "mother_edu", "wealth", "distance_km", "responded", "vaccinated", "n_psu_region", "psu_size", "w_design"]]
(HERE / "data").mkdir(exist_ok=True); out.to_csv(HERE / "data/survey_children.csv", index=False); tot.to_csv(HERE / "data/population_totals.csv", index=False); truth.to_csv(HERE / "data/population_truth.csv")
import statsmodels.formula.api as smf
pop.to_csv(HERE / "data/population_children.csv.gz", index=False)
fit = smf.logit("vaccinated ~ mother_edu + wealth + distance_km + urban", pop).fit(disp=0); fit.params.rename("coef").to_frame().to_csv(HERE / "data/population_coefs.csv")
print(len(pop), len(sm), "responders", int(sm.responded.sum()), "w sum", round(sm.w_design.sum()), "pop", len(pop)); print(truth.round(3)); print(sm.groupby("region").w_design.agg(["mean", "min", "max"]).round(1))
