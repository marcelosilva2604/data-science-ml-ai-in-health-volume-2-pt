"""Synthetic file of Chapter 6 (Volume 2): a stroke rehabilitation unit, 900 patients (seed 8).
Outcomes: modified Rankin Scale at discharge (0-5, ordinal; latent logistic with a larger scale in aphasia, so the proportional odds assumption is violated for aphasia),
destination (home, home with services, institution; multinomial logit on the Rankin score, age, living alone) and falls during the stay (negative binomial with a gamma frailty, exposure = days of stay)."""
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(8)
HERE = Path(__file__).resolve().parent
def expit(x): return 1 / (1 + np.exp(-x))
n = 900
age = np.clip(rng.normal(70, 11, n), 38, 96).round().astype(int)
male = rng.binomial(1, 0.56, n)
nihss = np.clip(np.round(rng.gamma(2.2, 3.0, n) + 1), 1, 24).astype(int)
aphasia = rng.binomial(1, expit(-2.0 + 0.16 * (nihss - 6) + 0.01 * (age - 70)), n)
alone = rng.binomial(1, expit(-1.2 + 0.03 * (age - 70)), n)
sedative = rng.binomial(1, 0.30, n)
therapy = np.clip(np.round(rng.normal(9, 2.2, n), 1), 4, 16)
los = np.maximum(7, np.round(rng.gamma(4.0, 4.2, n) + 1.1 * nihss + 4 * aphasia - 0.7 * (therapy - 9))).astype(int)
# modified Rankin Scale at discharge: latent logistic with scale 1 + 0.45 * aphasia
eta = 0.115 * nihss + 0.030 * (age - 70) + 0.30 * aphasia + 0.20 * alone - 0.10 * (therapy - 9) + 0.05 * male
latent = eta + (1 + 0.45 * aphasia) * rng.logistic(0, 1, n)
cuts = np.quantile(latent, [0.05, 0.17, 0.39, 0.67, 0.89])    # cut points set so that the Rankin scores 0 to 5 have about 5, 12, 22, 28, 22 and 11% of the patients
mrs = np.searchsorted(cuts, latent)          # 0 to 5
# destination
u2 = -2.0 + 0.55 * mrs + 0.020 * (age - 70) + 0.50 * alone
u3 = -4.3 + 0.95 * mrs + 0.035 * (age - 70) + 1.00 * alone
den = 1 + np.exp(u2) + np.exp(u3)
pr = np.column_stack([1 / den, np.exp(u2) / den, np.exp(u3) / den])
dest = np.array([rng.choice(3, p=p) for p in pr])
# falls: negative binomial with gamma frailty (variance 1.4), exposure = length of stay
lograte = np.log(0.0085) + 0.045 * (nihss - 6) + 0.012 * (age - 70) + 0.55 * sedative + 0.30 * aphasia + 0.035 * (therapy - 9)
mu = los * np.exp(lograte)
frailty = rng.gamma(1 / 1.4, 1.4, n)
falls = rng.poisson(mu * frailty)
d = pd.DataFrame(dict(patient_id=np.arange(1, n + 1), age=age, male=male, nihss=nihss, aphasia=aphasia, lives_alone=alone, sedative=sedative, therapy_hours=therapy,
                      los_days=los, mrs_discharge=mrs, destination=np.array(["home", "home_services", "institution"])[dest], falls=falls))
d.to_csv(HERE / "data/stroke.csv", index=False)
print(d.describe().round(2).T[["mean", "std", "min", "max"]]); print(d.mrs_discharge.value_counts(normalize=True).sort_index().round(3).to_dict()); print(d.destination.value_counts().to_dict())
print("falls: mean %.3f var %.3f zeros %.3f max %d; falls per 1000 days %.2f" % (d.falls.mean(), d.falls.var(), (d.falls == 0).mean(), d.falls.max(), 1000 * d.falls.sum() / d.los_days.sum()))
