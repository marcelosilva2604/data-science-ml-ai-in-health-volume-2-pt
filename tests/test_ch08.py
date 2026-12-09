"""Check the key numbers quoted in the Chapter 8 notebook against the data. Run: python tests/test_ch08.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch08/data/catheters.csv")
d["inf"] = (d.status == 1).astype(int); d["age5"] = (d.age - 6) / 5
fit = sm.PHReg(d.time_days, d[["age5", "pn", "tunneled", "neutropenia"]], status=d.inf, ties="efron").fit()
hr = np.exp(fit.params)
checks = {"rows": (len(d), 600), "infections": (int(d.inf.sum()), 155), "removals": (int((d.status == 2).sum()), 106), "catheter-days": (int(d.time_days.sum()), 155726),
          "HR age": (round(float(hr[0]), 3), 0.794), "HR pn": (round(float(hr[1]), 3), 1.628), "HR tunneled": (round(float(hr[2]), 3), 0.433), "HR neutropenia": (round(float(hr[3]), 3), 1.158), "loglik": (round(float(fit.llf), 3), -921.542)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
expected = ["Catheters: 600", "b = -0.82465", "HR = 0.433 ( 0.309 , 0.606 )", "C = 0.64", "neutropenia : chi2 = 6.23", "LR for equal effects: 8.79", "Weibull: shape 1.166", "CIF infection = 0.275", "time-dependent HR of the lock: 0.713", "naive HR of the lock: 0.474", "per 5 coefficients: 31.0"]
expected_pt = ["Cateteres: 600", "b = -0.82465", "HR = 0.433 ( 0.309 , 0.606 )", "C = 0.64", "neutropenia : chi2 = 6.23", "RV para efeitos iguais: 8.79", "Weibull: forma 1.166", "CIF infecção = 0.275", "HR da trava dependente do tempo: 0.713", "HR ingênua da trava: 0.474", "por 5 coeficientes: 31.0"]
for name, items in (("ch08_cox_proportional_hazards_en.ipynb", expected), ("ch08_cox_riscos_proporcionais_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch08" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
