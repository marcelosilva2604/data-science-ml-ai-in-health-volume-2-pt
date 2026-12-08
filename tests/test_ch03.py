"""Check the key numbers quoted in the Chapter 3 notebook against the data. Run: python tests/test_ch03.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "chapters/ch03/data/bonedensity.csv")
age, bmd = df.age.to_numpy(float), df.bmd.to_numpy(float)
fit = sm.OLS(bmd, sm.add_constant(age)).fit()
mod, act = (df.activity == "moderate").to_numpy(float), (df.activity == "active").to_numpy(float)
full = sm.OLS(bmd, sm.add_constant(np.column_stack([age, df.bmi, df.smoker, mod, act]))).fit()
checks = {
    "rows": (len(df), 360), "smokers": (int(df.smoker.sum()), 60), "sedentary": (int((df.activity == "sedentary").sum()), 136),
    "mean bmd": (round(bmd.mean(), 4), 0.9418), "slope of age": (round(fit.params[1], 6), -0.010023), "intercept": (round(fit.params[0], 4), 1.5822),
    "R2 simple": (round(fit.rsquared, 4), 0.2405), "F simple": (round(fit.fvalue, 2), 113.39), "s simple": (round(np.sqrt(fit.scale), 4), 0.1299),
    "smoker coefficient": (round(full.params[3], 4), -0.0696), "moderate": (round(full.params[4], 4), 0.0398), "active": (round(full.params[5], 4), 0.0531),
    "R2 full": (round(full.rsquared, 4), 0.4022), "corr age years since menopause": (round(np.corrcoef(age, df.years_since_menopause)[0, 1], 3), 0.919),
}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")

expected = ["F = 113.39", "R2 = 0.4022", "VIF age : 6.49", "VIF ysm : 6.55", "Slope between residuals: 0.01084", "0.7671", "F 6.13 (2, 354)", "ratio 2.49"]
expected_pt = ["F = 113.39", "R2 = 0.4022", "VIF age : 6.49", "VIF ysm : 6.55", "Inclinação entre resíduos: 0.01084", "0.7671", "F 6.13 (2, 354)", "razão 2.49"]
for name, items in (("ch03_linear_regression_en.ipynb", expected), ("ch03_regressao_linear_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch03" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
