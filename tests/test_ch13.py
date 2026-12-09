"""Check the key numbers quoted in the Chapter 11 notebook against the data. Run: python tests/test_ch13.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
comp = pd.read_csv(ROOT / "chapters/ch13/data/ckd_complete.csv"); mar = pd.read_csv(ROOT / "chapters/ch13/data/ckd_mar.csv")
def coef(d):
    X = np.column_stack([np.ones(len(d))] + [d[c] for c in ["log_acr", "age", "diabetes", "sbp", "egfr0"]]); return np.linalg.lstsq(X, d["slope"].to_numpy(), rcond=None)[0][1]
cc = mar.dropna(subset=["log_acr"])
checks = {"rows": (len(comp), 1500), "missing ACR": (int(mar["log_acr"].isna().sum()), 525), "truth coefficient": (round(float(coef(comp)), 3), -0.586), "complete-case coefficient": (round(float(coef(cc)), 3), -0.494)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
expected = ["Patients: 1500", "ACR missing in the registry: 525", "C = 0.819", "complete data (truth by construction): log ACR coefficient, se, interval: -0.586", "mean imputation: coefficient, se: -0.252", "Qbar = -0.539", "FMI = 0.456", "PMM: Qbar", "delta = -2.0"]
expected_pt = ["Pacientes: 1500", "ACR ausente no registro: 525", "C = 0.819", "dados completos (verdade por construção): coeficiente do log ACR, erro padrão, intervalo: -0.586", "imputação pela média: coeficiente, erro padrão: -0.252", "Qbar = -0.539", "FMI = 0.456", "PMM: Qbar", "delta = -2.0"]
for name, items in (("ch13_missing_data_en.ipynb", expected), ("ch13_dados_ausentes_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch13" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
