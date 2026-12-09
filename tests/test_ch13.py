"""Check the key numbers quoted in the Chapter 13 notebook against the data. Run: python tests/test_ch13.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch13/data/pneumonia_cohort.csv"); t = pd.read_csv(ROOT / "chapters/ch13/data/pneumonia_truth.csv")
Y1, Y0 = t.death_if_treated.to_numpy(), t.death_if_untreated.to_numpy()
r1, r0 = d.death[d.steroid == 1].mean(), d.death[d.steroid == 0].mean()
checks = {"patients": (len(d), 6000), "treated": (int(d.steroid.sum()), 2840), "deaths": (int(d.death.sum()), 1021), "true effect": (round(float((Y1 - Y0).mean()), 4), -0.0302), "crude RD": (round(float(r1 - r0), 4), 0.0125), "helped": (int(((Y1 == 0) & (Y0 == 1)).sum()), 189)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["Patients, treated, deaths: 6000 2840", "risk if all treated, if none; effect (difference, ratio): 0.1578 0.188 -0.0302 0.84", "oracle: difference, ratio, odds ratio: -0.0327 0.826 0.737", "interaction coefficient, p value: -0.018 0.852", "with hyperglycemia: odds ratio, difference, ratio: 0.515 -0.0741 0.65", "E-value for the limit closest to 1; crude RR, E-value: 0.715 2.15 1.77"]
pt = ["Pacientes, tratados, óbitos: 6000 2840", "risco se todos tratados, se nenhum; efeito (diferença, razão): 0.1578 0.188 -0.0302 0.84", "oráculo: diferença, razão, razão de chances: -0.0327 0.826 0.737", "coeficiente de interação, valor p: -0.018 0.852", "com hiperglicemia: razão de chances, diferença, razão: 0.515 -0.0741 0.65"]
for name, items in (("ch13_confounding_causal_diagrams_en.ipynb", en), ("ch13_confusao_diagramas_causais_pt.ipynb", pt)):
    path = ROOT / "chapters/ch13" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
