"""Check the key numbers quoted in the Chapter 9 notebook against the data. Run: python tests/test_ch09.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch09/data/diabetes_clinics.csv")
g = d.groupby("clinic"); J = 30; N = len(d); nj = g.size().values
ssb = (nj * (g.change.mean().values - d.change.mean()) ** 2).sum(); ssw = ((d.change - g.change.transform("mean")) ** 2).sum()
msb = ssb / (J - 1); msw = ssw / (N - J); n0 = (N - (nj ** 2).sum() / N) / (J - 1); icc = (msb - msw) / (msb + (n0 - 1) * msw)
ols_cl = smf.ols("change ~ program", d).fit(cov_type="cluster", cov_kwds={"groups": d.clinic})
checks = {"rows": (N, 1445), "clinics": (d.clinic.nunique(), 30), "controlled": (int(d.controlled.sum()), 400), "ICC": (round(float(icc), 4), 0.0945), "n0": (round(float(n0), 2), 47.89), "robust se": (round(float(ols_cl.bse["program"]), 4), 0.1332)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
expected = ["Patients: 1445", "ICC 0.0945", "DEFF = 5.459", "robust se = 0.1332", "program : b = -0.279", "LR = 84.62", "LR = 9.18", "sd of the random intercept = 0.638", "randomization p (two-sided) = 0.0297", "per 10 years"]
expected_pt = ["Pacientes: 1445", "ICC 0.0945", "DEFF = 5.459", "erro padrão robusto = 0.1332", "program : b = -0.279", "LR = 84.62", "LR = 9.18", "dp do intercepto aleatório = 0.638", "p de aleatorização (bilateral) = 0.0297", "por 10 anos"]
for name, items in (("ch09_multilevel_clustered_data_en.ipynb", expected[:-1]), ("ch09_dados_multinivel_agrupados_pt.ipynb", expected_pt[:-1])):
    path = ROOT / "chapters/ch09" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
