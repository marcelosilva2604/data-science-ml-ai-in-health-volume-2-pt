"""Check the key numbers quoted in the Chapter 14 notebook against the data. Run: python tests/test_ch16.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch16/data/patients.csv"); t = pd.read_csv(ROOT / "chapters/ch16/data/patients_truth.csv"); p = pd.read_csv(ROOT / "chapters/ch16/data/clinic_panel.csv")
a = d.program.to_numpy()
m = p.groupby(["treated_clinic", "after"]).mean_hba1c.mean()
checks = {"patients": (len(d), 5000), "enrolled": (int(a.sum()), 2778), "true ATE": (round(float(t.effect.mean()), 4), -0.5433), "true ATT": (round(float(t.effect[a == 1].mean()), 4), -0.5872),
          "crude": (round(float(d.hba1c12[a == 1].mean() - d.hba1c12[a == 0].mean()), 3), -0.21), "DiD": (round(float((m[1][1] - m[1][0]) - (m[0][1] - m[0][0])), 3), -0.343)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["patients, clinics, enrolled: 5000 40 2778", "true average effect, in the enrolled, in the not enrolled: -0.5433 -0.5872 -0.4885", "AIPW average effect; error against the truth: -0.545", "two-way fixed effects: estimate, se, interval (t, 39 df): -0.343 0.015 -0.373 -0.313", "difference-in-differences, two-way (se): -0.487 -0.487 0.015"]
pt = ["pacientes, clínicas, inscritos: 5000 40 2778", "efeito médio verdadeiro, nos inscritos, nos não inscritos: -0.5433 -0.5872 -0.4885", "efeito médio AIPW; erro contra a verdade: -0.545", "efeitos fixos bidirecionais: estimativa, ep, intervalo (t, 39 gl): -0.343 0.015 -0.373 -0.313", "diferença em diferenças, bidirecional (ep): -0.487 -0.487 0.015"]
for name, items in (("ch16_propensity_scores_did_en.ipynb", en), ("ch16_escores_propensao_did_pt.ipynb", pt)):
    path = ROOT / "chapters/ch16" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
