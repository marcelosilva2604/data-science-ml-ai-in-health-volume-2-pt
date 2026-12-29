"""Check the key numbers quoted in the Chapter 18 notebook against the data. Run: python tests/test_ch18.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "chapters/ch18/data/ili_weekly.csv"); t = pd.read_csv(ROOT / "chapters/ch18/data/ili_truth.csv")
checks = {"weeks": (len(d), 416), "mean": (round(float(d.visits.mean()), 1), 246.2), "max": (int(d.visits.max()), 457), "min": (int(d.visits.min()), 112), "outbreak peak factor": (float(t.outbreak_factor.max()), 1.9), "shift": (float(t.shift_factor.min()), 0.88)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["weeks, first and last start date: 416 2018-01-01 2025-12-15", "dispersion (true 1/60 = 0.0167); trend per year, in percent: 0.0164", "shift rate ratio, interval (true 0.88); holiday, week after (true 0.90, 1.05): 0.864 0.819 0.911", "alarms: total, in the outbreak weeks, weeks; outside the outbreak, false alarm rate: 6 5 [395, 396, 397, 398, 399] 1 0.022", "average run length (weeks): 3"]
pt = ["semanas, primeira e última data de início: 416 2018-01-01 2025-12-15", "dispersão (verdadeira 1/60 = 0,0167); tendência por ano, em porcentagem: 0.0164", "razão de taxas da mudança, intervalo (verdadeira 0,88); fim de ano, semana seguinte (verdadeiro 0,90, 1,05): 0.864 0.819 0.911", "alarmes: total, nas semanas do surto, semanas; fora do surto, taxa de falsos alarmes: 6 5 [395, 396, 397, 398, 399] 1 0.022"]
extra = ["1.048 0.816 0.886 30.3", "hol -0.1785 0.837 0.769 0.909", "0.909", "0.972", "3613.6", "3639.6", "335.4", "0.866 0.824 0.909", "248.8 252.9"]
found = 0
for name, items in (("ch18_time_series_surveillance_forecasting_en.ipynb", en + extra), ("ch18_series_temporais_vigilancia_previsao_pt.ipynb", pt + extra)):
    path = ROOT / "chapters/ch18" / name
    if not path.exists():
        continue
    found += 1
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
assert found == 1, "the notebook of this repository is missing"
print("notebook outputs carry the expected numbers")
