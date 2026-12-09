"""Check the key numbers quoted in the notebook of the longitudinal-data chapter (folder ch11) against the data. Run: python tests/test_ch11.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = pd.read_csv(ROOT / "chapters/ch11/data/patients.csv"); v = pd.read_csv(ROOT / "chapters/ch11/data/visits.csv")
per = v.groupby("patient_id").size()
checks = {"children": (len(p), 420), "visits": (len(v), 3244), "complete": (int((per == 9).sum()), 237), "month 24": (int((v.month == 24).sum()), 315), "exacerbations": (int(v.exacerbation.sum()), 379)}
bad = {k: x for k, x in checks.items() if x[0] != x[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["un 45 -7308.5 14706.9 14888.8", "effect at month 24 and 95% interval: 6.38 4.35 8.42", "effect at month 24, standard error, interval: 6.14 1.18 3.83 8.46", "-45.1 77 28", "exacerbation coefficient and standard error: 6.07 1.0 -4.12 0.25"]
pt = ["un 45 -7308.5 14706.9 14888.8", "efeito no mês 24 e intervalo de 95%: 6.38 4.35 8.42", "efeito no mês 24, erro padrão, intervalo: 6.14 1.18 3.83 8.46", "-45.1 77 28", "coeficiente da exacerbação e erro padrão: 6.07 1.0 -4.12 0.25"]
for name, items in (("ch11_longitudinal_data_mixed_models_en.ipynb", en), ("ch11_dados_longitudinais_modelos_mistos_pt.ipynb", pt)):
    path = ROOT / "chapters/ch11" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
