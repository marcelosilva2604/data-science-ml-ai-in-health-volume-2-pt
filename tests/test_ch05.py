"""Check the key numbers quoted in the Chapter 5 notebook against the data. Run: python tests/test_ch05.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "chapters/ch05/data/copd.csv")
df["age10"] = (df.age - 72) / 10; df["fev10"] = (df.fev1_pct - 50) / 10
dev = df[df.year == 2023]; new = df[df.year == 2024]
F = "readmit30 ~ age10 + male + fev10 + current_smoker + prior_admissions + charlson + los_days + lives_alone + rehab_referral"
M = smf.glm(F, dev, family=sm.families.Binomial()).fit()
g = smf.glm("readmit30 ~ rehab_referral", dev, family=sm.families.Binomial()).fit()
p = M.predict(dev); pn = M.predict(new)
checks = {
    "rows": (len(df), 1400), "events 2023": (int(dev.readmit30.sum()), 207), "events 2024": (int(new.readmit30.sum()), 115),
    "crude OR referral": (round(float(np.exp(g.params.iloc[1])), 3), 0.519), "adjusted OR referral": (round(float(np.exp(M.params["rehab_referral"])), 3), 0.599),
    "OR admissions": (round(float(np.exp(M.params["prior_admissions"])), 3), 1.557), "OR FEV1 per 10": (round(float(np.exp(M.params["fev10"])), 3), 0.863),
    "sum of p": (round(float(p.sum()), 1), 207.0), "AUC 2023": (round(roc_auc_score(dev.readmit30, p), 4), 0.7053), "AUC 2024": (round(roc_auc_score(new.readmit30, pn), 3), 0.682),
    "mean pred 2024": (round(float(pn.mean()), 3), 0.211), "LR chi2": (round(float(2 * (M.llf - M.llnull)), 2), 96.85),
}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")

expected = ["fitted values below 0: 29", "odds ratio 0.519", "Firth: home_niv -2.351", "mean calibration slope: 0.92", "calibration slope: 0.908", "RR 0.684", "2 112 median slope 0.5", "30 1683 median slope 0.95", "intercept, cohort and case-control: -2.607 -0.947", "profile interval: -0.94 -0.106", "penalized profile interval, odds ratio: 0.0007 0.738"]
expected_pt = ["valores ajustados abaixo de 0: 29", "razão de chances 0.519", "Firth: home_niv -2.351", "inclinação de calibração média: 0.92", "inclinação de calibração: 0.908", "RR 0.684", "2 112 inclinação mediana 0.5", "30 1683 inclinação mediana 0.95", "intercepto, coorte e caso-controle: -2.607 -0.947", "intervalo perfilado: -0.94 -0.106", "intervalo perfilado penalizado, razão de chances: 0.0007 0.738"]
for name, items in (("ch05_logistic_regression_en.ipynb", expected), ("ch05_regressao_logistica_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch05" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
