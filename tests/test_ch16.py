"""Check the key numbers quoted in the Chapter 16 notebook (group prenatal care program and birth weight) against the data. Run: python tests/test_ch16.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch16/data/patients.csv"); t = pd.read_csv(ROOT / "chapters/ch16/data/patients_truth.csv"); p = pd.read_csv(ROOT / "chapters/ch16/data/clinic_panel.csv")
a = d.program.to_numpy()
m = p.groupby(["treated_clinic", "after"]).mean_bw.mean()
checks = {"patients": (len(d), 5000), "enrolled": (int(a.sum()), 2600), "true ATE": (round(float(t.effect.mean()), 3), 79.033), "true ATT": (round(float(t.effect[a == 1].mean()), 3), 88.423),
          "crude": (round(float(d.birth_weight[a == 1].mean() - d.birth_weight[a == 0].mean()), 2), 36.45), "DiD": (round(float((m[1][1] - m[1][0]) - (m[0][1] - m[0][0])), 2), 52.19)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["women, clinics, enrolled: 5000 40 2600", "true average effect, in the enrolled, in the not enrolled: 79.033 88.4231 68.8604", "AIPW average effect; error against the truth: 82.085", "two-way fixed effects: estimate, se, interval (t, 39 df): 52.19 2.8 46.526 57.853", "difference-in-differences, two-way (se): 70.19 70.19 2.8"]
pt = ["gestantes, clínicas, inscritas: 5000 40 2600", "efeito médio verdadeiro, nos inscritos, nos não inscritos: 79.033 88.4231 68.8604", "efeito médio AIPW; erro contra a verdade: 82.085", "efeitos fixos bidirecionais: estimativa, ep, intervalo (t, 39 gl): 52.19 2.8 46.526 57.853", "diferença em diferenças, bidirecional (ep): 70.19 70.19 2.8"]
for name, items in (("ch16_propensity_scores_did_en.ipynb", en), ("ch16_escores_propensao_did_pt.ipynb", pt)):
    path = ROOT / "chapters/ch16" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
