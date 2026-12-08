"""Synthetic bone density clinic file for Chapter 3 (Volume 2). Run: python3 generate_data.py  (seed 5; writes data/bonedensity.csv)
Planted model (lumbar spine BMD, g/cm2): 0.93 - 0.0040*(age-64) - 0.0045*(years since menopause-14) + 0.0100*(BMI-27)
 - 0.040*smoker + 0.025*moderate + 0.045*active + error (sd 0.110)."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(5)
n = 360
smoker = (rng.random(n) < 0.18).astype(int)
age = np.clip(np.round(rng.normal(63.5 + 1.0 * smoker, 7.5, n)), 50, 82).astype(int)
meno_age = np.clip(np.round(rng.normal(50.5 - 0.5 * smoker, 3.2, n)), 40, 58).astype(int)
ysm = np.maximum(age - meno_age, 0)
bmi = np.round(np.clip(rng.normal(26.8 + 0.03 * (age - 64) - 1.5 * smoker, 4.3, n), 17.5, 42), 1)
p_act = np.where(smoker[:, None] == 1, [0.50, 0.38, 0.12], [0.33, 0.46, 0.21])
u = rng.random(n); activity = np.where(u < p_act[:, 0], "sedentary", np.where(u < p_act[:, 0] + p_act[:, 1], "moderate", "active"))
bmd = (0.93 - 0.0040 * (age - 64) - 0.0045 * (ysm - 14) + 0.0100 * (bmi - 27) - 0.040 * smoker
       + 0.025 * (activity == "moderate") + 0.045 * (activity == "active") + rng.normal(0, 0.110, n))
df = pd.DataFrame({"woman_id": np.arange(1, n + 1), "age": age, "years_since_menopause": ysm, "bmi": bmi,
                   "smoker": smoker, "activity": activity, "bmd": np.round(bmd, 3)})
(HERE / "data").mkdir(exist_ok=True)
df.to_csv(HERE / "data/bonedensity.csv", index=False)
print(df.describe().round(3).to_string()); print(df.activity.value_counts().to_string(), "\nsmokers", smoker.sum())
print("corr(age, years since menopause) =", round(np.corrcoef(age, ysm)[0, 1], 3))
