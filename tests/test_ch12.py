"""Check the key numbers quoted in the Chapter 10 notebook against the data. Run: python tests/test_ch12.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch12/data/probiotic_trials.csv")
a, b, c, e = d.events_prob, d.n_prob - d.events_prob, d.events_ctrl, d.n_ctrl - d.events_ctrl
y = np.log(a * e / (b * c)); se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / e); w = 1 / se ** 2; m = (w * y).sum() / w.sum(); q = (w * (y - m) ** 2).sum()
checks = {"trials": (len(d), 24), "children": (int(d.n_prob.sum() + d.n_ctrl.sum()), 6627), "pooled OR": (round(float(np.exp(m)), 3), 0.722), "Q": (round(float(q), 2), 63.90)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
expected = ["Trials: 24", "pooled log OR = -0.3251", "Q = 63.9", "tau2: DL 0.1463", "HKSJ: se = 0.1102", "prediction interval for the odds ratio: 0.315", "Egger: intercept = -0.351", "NNT = 17.6", "Peto: OR = 0.753"]
expected_pt = ["Ensaios: 24", "log da RC agrupado = -0.3251", "Q = 63.9", "tau2: DL 0.1463", "HKSJ: se = 0.1102", "intervalo de predição para a razão de chances: 0.315", "Egger: intercepto = -0.351", "NNT = 17.6", "Peto: OR = 0.753"]
for name, items in (("ch12_systematic_reviews_meta_analysis_en.ipynb", expected), ("ch12_revisoes_sistematicas_metanalise_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch12" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
