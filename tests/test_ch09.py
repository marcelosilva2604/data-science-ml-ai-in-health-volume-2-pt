"""Check the key numbers quoted in the notebook of the recurrent-events chapter (folder ch09) against the data. Run: python tests/test_ch09.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = pd.read_csv(ROOT / "chapters/ch09/data/patients.csv"); a = pd.read_csv(ROOT / "chapters/ch09/data/admissions.csv")
cnt = a.groupby("patient_id").size().reindex(p.patient_id, fill_value=0)
checks = {"patients": (len(p), 800), "admissions": (len(a), 497), "deaths": (int(p.died.sum()), 114), "patients with an admission": (int((cnt > 0).sum()), 329),
          "max admissions": (int(cnt.max()), 7), "person-years": (round(float((p.end_day / 365.25).sum()), 1), 1126.1), "admissions by day 365": (int((a.day <= 365).sum()), 344),
          "at risk at 545": (int((p.end_day >= 545).sum()), 361)}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")
en = ["patients, admissions, deaths, patient-years: 800 497 114 1126.1", "rows of the counting-process file; events: 1295 497", "rate ratios: [0.683, 1.233, 1.732, 1.307, 1.385]",
      "robust standard errors: [0.104, 0.0481, 0.1021, 0.1056, 0.1037]", "total time: program rate ratio, interval: 0.721 [0.603, 0.863]", "variance at the maximum; log-likelihood difference to the generator value 0.7; twice the difference: 0.4 2.01 4.0",
      "composite: events, hazard ratio of the program, interval: 378 0.752 0.614 0.922", "first admission or death 365 282.77 297.62 14.85 [-1.04, 30.08]"]
pt = ["pacientes, internações, óbitos, pessoas-ano: 800 497 114 1126.1", "linhas do arquivo de processo de contagem; eventos: 1295 497", "razões de taxas: [0.683, 1.233, 1.732, 1.307, 1.385]",
      "erros padrão robustos: [0.104, 0.0481, 0.1021, 0.1056, 0.1037]", "tempo total: razão de taxas do programa, intervalo: 0.721 [0.603, 0.863]", "variância no máximo; diferença de log-verossimilhança para o valor do gerador 0,7; o dobro da diferença: 0.4 2.01 4.0",
      "composto: eventos, razão de riscos instantâneos do programa, intervalo: 378 0.752 0.614 0.922", "primeira internação ou óbito 365 282.77 297.62 14.85 [-1.04, 30.08]"]
for name, items in (("ch09_recurrent_events_frailty_rmst_en.ipynb", en), ("ch09_eventos_recorrentes_fragilidade_rmst_pt.ipynb", pt)):
    path = ROOT / "chapters/ch09" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "") for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
