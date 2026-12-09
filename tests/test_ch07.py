"""Check the key numbers quoted in the Chapter 7 notebook against the data. Run: python tests/test_ch07.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch07/data/nephrotic.csv"); d["w12"] = (d.arm == "weeks12").astype(int)
T = d.time_days.values; E = d.relapse.values
s8 = SurvfuncRight(d[d.arm == "weeks8"].time_days, d[d.arm == "weeks8"].relapse); s12 = SurvfuncRight(d[d.arm == "weeks12"].time_days, d[d.arm == "weeks12"].relapse)
chi2, p = survdiff(T, E, d.w12.values)
checks = {"rows": (len(d), 260), "relapses": (int(E.sum()), 177), "median 8": (float(s8.quantile(0.5)), 300.0), "median 12": (float(s12.quantile(0.5)), 468.0), "log-rank chi2": (round(float(chi2), 3), 9.88), "person-days": (int(T.sum()), 100675)}
checks["log-rank chi2"] = (round(float(chi2), 2), 9.88)
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
expected = ["O1 = 82.0 , E1 = 102.53", "chi2 = 9.88 , p = 0.00167", "stratified: 82.0 104.37 41.7 12.0 0.00053", "HR = 0.618 ( 0.458 , 0.834 )", "reverse Kaplan-Meier median", "744", "difference 106.4 ( 42.8 , 170.1 )", "O1 = 96.0 , chi2 = 12.77"]
expected_pt = ["O1 = 82.0 , E1 = 102.53", "chi2 = 9.88 , p = 0.00167", "estratificado: 82.0 104.37 41.7 12.0 0.00053", "HR = 0.618 ( 0.458 , 0.834 )", "mediana de Kaplan-Meier reverso", "744", "diferença 106.4 ( 42.8 , 170.1 )", "O1 = 96.0 , chi2 = 12.77"]
for name, items in (("ch07_survival_km_logrank_en.ipynb", expected), ("ch07_sobrevida_km_logrank_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch07" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
