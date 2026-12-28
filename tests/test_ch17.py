"""Check the key numbers quoted in the notebook of the IV, mediation, and time-varying chapter (folder ch17) against the data. Run: python tests/test_ch17.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch17/data/hypertension.csv")
checks = {"adults": (len(d), 2400), "reminder 1": (int(d.reminder.sum()), 1211), "program": (int(d.program.sum()), 1357), "intensified": (int(d.intensified.sum()), 875),
          "attendance with reminder": (round(float(d[d.reminder == 1].program.mean()), 3), 0.727), "attendance without": (round(float(d[d.reminder == 0].program.mean()), 3), 0.4), "mean sbp6": (round(float(d.sbp6.mean()), 2), 143.34)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["2SLS with covariates: estimate, standard error, interval, first-stage coefficient, F: -9.52 1.52 -12.5 -6.55 0.325 293.1", "a; b; indirect effect a*b; direct effect; total: 25.64 -0.348 -8.92 -5.36 -14.28", "weighted regression: reminder and interval; intensification and interval: -3.4 [-5.31, -1.5] -3.8 [-5.88, -1.72]",
      "with the motivation adjusted: a; b; indirect; direct: 19.88 -0.098 -1.95 -7.68", "reminder with intensification fixed at 0; intensification; joint; by construction: -3.23 -3.9 -7.13 -3.04 -4.0 -7.04"]
pt = ["2SLS com covariáveis: estimativa, erro padrão, intervalo, coeficiente do primeiro estágio, F: -9.52 1.52 -12.5 -6.55 0.325 293.1", "a; b; efeito indireto a*b; efeito direto; total: 25.64 -0.348 -8.92 -5.36 -14.28", "regressão ponderada: lembrete e intervalo; intensificação e intervalo: -3.4 [-5.31, -1.5] -3.8 [-5.88, -1.72]",
      "com a motivação ajustada: a; b; indireto; direto: 19.88 -0.098 -1.95 -7.68", "lembrete com intensificação fixa em 0; intensificação; conjunto; por construção: -3.23 -3.9 -7.13 -3.04 -4.0 -7.04"]
extra = ["-0.0 0.46 -0.07 -0.54", "-9.67 -9.68 -9.69", "-1.0 -13.19 -3.29 -3.29 0.304", "-2.0 -16.47 -6.58 -6.58 0.304", "62.5", "1.5 248.0 -9.62", "0.08 0.8 -13.77", "-13.69"]
found = 0
for name, items in (("ch17_iv_mediation_g_methods_en.ipynb", en + extra), ("ch17_iv_mediacao_metodos_g_pt.ipynb", pt + extra)):
    path = ROOT / "chapters/ch17" / name
    if not path.exists():
        continue
    found += 1
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
assert found == 1, "the notebook of this repository is missing"
print("notebook outputs carry the expected numbers")
