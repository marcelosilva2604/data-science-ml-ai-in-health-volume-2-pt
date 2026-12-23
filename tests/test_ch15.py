"""Check the key numbers quoted in the Chapter 15 notebook against the data. Run: python tests/test_ch15.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch15/data/pneumonia_cohort.csv"); t = pd.read_csv(ROOT / "chapters/ch15/data/pneumonia_truth.csv")
Y1, Y0 = t.death_if_treated.to_numpy(), t.death_if_untreated.to_numpy()
r1, r0 = d.death[d.steroid == 1].mean(), d.death[d.steroid == 0].mean()
checks = {"patients": (len(d), 6000), "treated": (int(d.steroid.sum()), 2680), "deaths": (int(d.death.sum()), 1123), "true effect": (round(float((Y1 - Y0).mean()), 4), -0.0395), "crude RD": (round(float(r1 - r0), 4), 0.0043), "ventilation if treated": (round(float(t.ventilation_if_treated.mean()), 3), 0.071)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["Patients, treated, deaths: 6000 2680", "risk if all treated, if none; effect (difference, ratio): 0.1707 0.2102 -0.0395 0.812", "oracle: difference, ratio, odds ratio: -0.0457 0.782 0.661", "interaction coefficient, p value: -0.04 0.688", "with ventilation: odds ratio, difference, ratio: 0.608 -0.0562 0.739", "E-value for the limit closest to 1; crude RR, E-value: 0.683 2.29 1.95 1.023 1.18"]
pt = ["Pacientes, tratados, óbitos: 6000 2680", "risco se todos tratados, se nenhum; efeito (diferença, razão): 0.1707 0.2102 -0.0395 0.812", "oráculo: diferença, razão, razão de chances: -0.0457 0.782 0.661", "coeficiente de interação, valor p: -0.04 0.688", "com ventilação: razão de chances, diferença, razão: 0.608 -0.0562 0.739"]
for name, items in (("ch15_confounding_causal_diagrams_en.ipynb", en), ("ch15_confusao_diagramas_causais_pt.ipynb", pt)):
    path = ROOT / "chapters/ch15" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
