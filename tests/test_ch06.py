"""Check the key numbers quoted in the Chapter 6 notebook against the data. Run: python tests/test_ch06.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch06/data/stroke.csv")
d["age10"] = (d.age - 70) / 10; d["nih5"] = (d.nihss - 8) / 5; d["thr"] = d.therapy_hours - 9
X = ["age10", "nih5", "aphasia", "lives_alone", "thr", "male"]
om = OrderedModel(d.mrs_discharge, d[X], distr="logit").fit(method="bfgs", disp=False, maxiter=500)
po = smf.glm("falls ~ age10 + nih5 + aphasia + sedative + thr", d, family=sm.families.Poisson(), offset=np.log(d.los_days)).fit()
checks = {"rows": (len(d), 900), "falls": (int(d.falls.sum()), 351), "days": (int(d.los_days.sum()), 23267), "mRS>=3": (int((d.mrs_discharge >= 3).sum()), 549),
          "PO OR NIHSS": (round(float(np.exp(om.params["nih5"])), 3), 1.634), "PO OR age": (round(float(np.exp(om.params["age10"])), 3), 1.461), "PO loglik": (round(om.llf, 2), -1447.02),
          "Poisson IRR sedative": (round(float(np.exp(po.params["sedative"])), 3), 1.789), "Pearson ratio": (round(po.pearson_chi2 / po.df_resid, 3), 1.558), "sum mu": (round(float(po.mu.sum()), 2), 351.0)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
expected = ["R2 = 0.115", "log-likelihood = -793.39", "thresholds: [-3.02 -1.61 -0.39  0.88  2.36]", "LR = 17.59", "Pearson = 1392.6", "alpha = 1.414", "[679, 155, 43, 10] [632.7, 204.4, 47.8, 11.1] [681.1, 146.9, 43.9, 15.7]", "crude rate ratio: 1.779"]
expected_pt = ["R2 = 0.115", "log-verossimilhança = -793.39", "limiares: [-3.02 -1.61 -0.39  0.88  2.36]", "LR = 17.59", "Pearson = 1392.6", "alpha = 1.414", "[679, 155, 43, 10] [632.7, 204.4, 47.8, 11.1] [681.1, 146.9, 43.9, 15.7]", "razão de taxas bruta: 1.779"]
for name, items in (("ch06_ordinal_count_regression_en.ipynb", expected), ("ch06_regressao_ordinal_contagem_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch06" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
