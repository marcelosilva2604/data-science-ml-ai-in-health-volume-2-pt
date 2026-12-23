"""Check the key numbers quoted in the Chapter 14 notebook against the data. Run: python tests/test_ch14.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch14/data/survey_children.csv"); truth = pd.read_csv(ROOT / "chapters/ch14/data/population_truth.csv", index_col=0)
r = d[d.responded == 1]
checks = {"sampled": (len(d), 1800), "responders": (len(r), 1310), "psus": (d.psu_id.nunique(), 120), "weight sum": (round(d.w_design.sum()), 218308), "true coverage": (round(float(truth.loc["all", "coverage"]), 4), 0.5092),
          "unweighted mean": (round(r.vaccinated.mean(), 4), 0.5099), "design-weighted mean": (round((r.w_design * r.vaccinated).sum() / r.w_design.sum(), 4), 0.5)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")

import sys
sys.path.insert(0, str(ROOT / "chapters/ch14"))
from common14 import nr_adjust, poststratify
tot = pd.read_csv(ROOT / "chapters/ch14/data/population_totals.csv")
dd = d[~((d.stratum == 3) & (d.urban == 0))]
ps = poststratify(nr_adjust(dd), tot)
assert abs(ps.loc[ps.responded == 1, "w_ps"].sum() - tot.children.sum()) < 1e-6, "calibration totals fail when a cell has no responders"
print("calibration totals hold when a cell has no responders")
en = ["Sampled children, PSUs, responders: 1800 120 1310", "post-stratification : 0.4968 , se 0.0162", "total of vaccinated children, se, interval (t, 115 df): 108316 3543 101299 115333", "DEFF, effective n: 0.000264 0.000191 1.384 947", "jackknife se: 0.4968 0.0159", "bootstrap: mean, se: 0.4975 0.0162", "odds ratio per level of education, interval: 1.27 1.12 1.45", "population value (known by construction): 50.9"]
pt = ["Crianças amostradas, UPAs, respondentes: 1800 120 1310", "+ pós-estratificação : 0.4968 , ep 0.0162", "total de crianças vacinadas, ep, intervalo (t, 115 gl): 108316 3543 101299 115333", "ep do jackknife: 0.4968 0.0159", "bootstrap: média, ep: 0.4975 0.0162", "razão de chances por nível de escolaridade, intervalo: 1.27 1.12 1.45", "valor populacional (conhecido por construção): 50.9"]
for name, items in (("ch14_complex_surveys_weighting_en.ipynb", en), ("ch14_inqueritos_complexos_ponderacao_pt.ipynb", pt)):
    path = ROOT / "chapters/ch14" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
