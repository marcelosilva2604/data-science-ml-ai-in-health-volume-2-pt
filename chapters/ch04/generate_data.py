"""Synthetic lipid clinic file for Chapter 4 (Volume 2). Run: python3 generate_data.py  (seed 6; writes data/lipids.csv)
Planted model for log(triglycerides, mg/dL): 4.60 + 0.010*(age-52) + 0.14*male + 0.030*(bmi-28) + 0.0040*(bmi-28)^2 + alcohol*(0.004 + 0.012*male)
 + 0.20*diabetes + error with sd 0.28 + 0.012*max(bmi-28, 0); four women and men get an extra +1.1 (very high values), and one man with BMI 49 is added."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(6)
n = 420
male = (rng.random(n) < 0.46).astype(int)
age = np.clip(np.round(rng.normal(52, 11, n)), 28, 78).astype(int)
bmi = np.round(np.clip(rng.normal(28.2 + 0.02 * (age - 52), 5.0, n), 18.5, 46), 1)
alcohol = np.where(rng.random(n) < (0.30 - 0.10 * male), 0, np.round(rng.gamma(1.6, 3.2 + 2.2 * male, n))).clip(0, 40).astype(int)
diabetes = (rng.random(n) < 1 / (1 + np.exp(-(-2.6 + 0.03 * (age - 52) + 0.07 * (bmi - 28))))).astype(int)
sleep = np.round(np.clip(rng.normal(6.8, 1.1, n), 3.5, 10), 1)
coffee = np.clip(np.round(rng.gamma(2.0, 1.4, n)), 0, 10).astype(int)
educ = np.clip(np.round(rng.normal(11.5, 3.2, n)), 3, 20).astype(int)
sbp = np.round(np.clip(rng.normal(118 + 0.5 * (age - 52) + 0.6 * (bmi - 28), 12, n), 90, 190)).astype(int)
sd = 0.28 + 0.012 * np.maximum(bmi - 28, 0)
logtg = (4.60 + 0.010 * (age - 52) + 0.14 * male + 0.030 * (bmi - 28) + 0.0040 * (bmi - 28) ** 2 + alcohol * (0.004 + 0.012 * male) + 0.20 * diabetes + rng.normal(0, sd, n))
extreme = rng.choice(np.where(bmi > 26)[0], 4, replace=False); logtg[extreme] += 1.1
tg = np.round(np.exp(logtg)).astype(int)
df = pd.DataFrame({"patient_id": np.arange(1, n + 1), "sex": np.where(male == 1, "M", "F"), "age": age, "bmi": bmi, "alcohol": alcohol, "diabetes": diabetes,
                   "sleep_hours": sleep, "coffee_cups": coffee, "education_years": educ, "sbp": sbp, "tg": tg})
extra = pd.DataFrame([{"patient_id": n + 1, "sex": "M", "age": 61, "bmi": 49.0, "alcohol": 6, "diabetes": 1, "sleep_hours": 5.5, "coffee_cups": 2, "education_years": 8, "sbp": 151, "tg": 330}])
df = pd.concat([df, extra], ignore_index=True)
(HERE / "data").mkdir(exist_ok=True); df.to_csv(HERE / "data/lipids.csv", index=False)
print(df.describe().round(2).to_string()); print(df.sex.value_counts().to_dict(), "tg>500:", int((df.tg > 500).sum()), "max", df.tg.max())
