"""Check the key numbers quoted in the Chapter 4 notebook against the data. Run: python tests/test_ch04.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "chapters/ch04/data/lipids.csv")
df["male"] = (df.sex == "M").astype(int); df["ltg"] = np.log(df.tg); df["bmic"] = df.bmi - 28
M0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit()
M1 = smf.ols("ltg ~ age + male + bmi + alcohol + diabetes", df).fit()
M3 = smf.ols("ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes", df).fit()
hc3 = smf.ols("ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes", df).fit(cov_type="HC3")
cook = M0.get_influence().cooks_distance[0]
checks = {
    "rows": (len(df), 421), "men": (int(df.male.sum()), 187), "TG max": (int(df.tg.max()), 656), "R2 raw": (round(M0.rsquared, 3), 0.378), "R2 log": (round(M1.rsquared, 3), 0.405),
    "skew residuals raw": (round(stats.skew(M0.resid), 2), 2.16), "skew residuals log": (round(stats.skew(M1.resid), 2), 0.36), "largest Cook": (round(cook.max(), 3), 0.193),
    "BMI coefficient raw": (round(M0.params["bmi"], 2), 7.16), "interaction": (round(M3.params["male:alcohol"], 4), 0.0104), "R2 final": (round(M3.rsquared, 4), 0.4627),
    "SE square usual": (round(M3.bse["I(bmic ** 2)"], 5), 0.00043), "SE square HC3": (round(hc3.bse["I(bmic ** 2)"], 5), 0.00125),
}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")

expected = ["Skewness: 2.16", "R2 = 0.405", "Geometric mean: 111.9", "F = 41.1", "Slopes by segment: [-0.019, 0.041, 0.064, 0.086]", "Bootstrap standard deviation: square 0.00094", "p = 0.028", "= 0.416"]
expected_pt = ["Assimetria: 2.16", "R2 = 0.405", "Média geométrica: 111.9", "F = 41.1", "Inclinações por segmento: [-0.019, 0.041, 0.064, 0.086]", "Desvio padrão bootstrap: quadrado 0.00094", "p = 0.028", "= 0.416"]
for name, items in (("ch04_regression_diagnostics_en.ipynb", expected), ("ch04_diagnostico_regressao_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch04" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
