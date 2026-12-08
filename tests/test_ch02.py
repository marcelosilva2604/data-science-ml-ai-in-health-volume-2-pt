"""Check the key numbers quoted in the Chapter 2 notebook against the data. Run: python tests/test_ch02.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "chapters/ch02/data/hipwalk.csv")
usual, early = df[df.group == "usual"]["days"].to_numpy(float), df[df.group == "early"]["days"].to_numpy(float)
lu, le = np.log(usual), np.log(early)
sd, n = lu.std(ddof=1), len(lu)
precision = 1 + n / sd**2
checks = {
    "rows": (len(df), 120), "usual n": (len(usual), 60), "early n": (len(early), 60),
    "usual mean": (round(usual.mean(), 2), 10.07), "usual sd": (round(usual.std(ddof=1), 2), 5.61), "usual max": (usual.max(), 40.0), "usual skew": (round(stats.skew(usual), 2), 2.83),
    "log skew usual": (round(stats.skew(lu), 2), 0.08), "early mean": (round(early.mean(), 2), 8.42), "early skew": (round(stats.skew(early), 2), 1.05),
    "geometric mean usual": (round(np.exp(lu.mean()), 2), 8.98), "geometric mean early": (round(np.exp(le.mean()), 2), 7.47),
    "normal-normal sd": (round(precision**-0.5, 4), 0.0609), "prior weight": (round(1 / precision, 4), 0.0037),
}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")

expected = ["0.832", "0.8062", "0.728", "0.795", "1.513", "0.853", "R-hat 1.015", "ESS 3976.1", "acceptance rate 0.189"]
expected_pt = ["0.832", "0.8062", "0.728", "0.795", "1.513", "0.853", "R-hat 1.015", "ESS 3976.1", "taxa de aceitação 0.189"]
for name, items in (("ch02_bayesian_models_computation_en.ipynb", expected), ("ch02_modelos_bayesianos_calculo_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch02" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")
