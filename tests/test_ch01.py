"""Check the key numbers quoted in the Chapter 1 notebook against the data. Run: python tests/test_ch01.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "chapters/ch01/data/anticoag.csv")
new, reg = df[df["period"] == "new"], df[df["period"] == "earlier"]
exposure_new, exposure_reg = new["months"].sum() / 12 / 100, reg["months"].sum() / 12 / 100
post_new, post_reg = stats.gamma(7, scale=1 / (0.1 + exposure_new)), stats.gamma(17, scale=1 / (0.1 + exposure_reg))
checks = {
    "rows": (len(df), 480), "new patients": (len(new), 80), "new bleeds": (int(new.bleed.sum()), 6), "register patients": (len(reg), 400), "register bleeds": (int(reg.bleed.sum()), 16),
    "months new": (round(new.months.sum(), 1), 463.3), "months register": (round(reg.months.sum(), 1), 2342.1),
    "flat P>5%": (round(stats.beta(7, 75).sf(0.05), 2), 0.89), "register P>5%": (round(stats.beta(23, 459).sf(0.05), 2), 0.38),
    "worth 40 P>5%": (round(stats.beta(2.6 + 6, 39.4 + 74).sf(0.05), 2), 0.81),
    "exact Wilson coverage at 6%": (round(float(stats.binom(80, 0.06).pmf(np.arange(81))[[(lo <= 0.06 <= hi) for lo, hi in zip(*__import__("statsmodels.stats.proportion", fromlist=["x"]).proportion_confint(np.arange(81), 80, method="wilson"))]].sum()), 3), 0.943),
    "flat lower limit": (round(stats.beta(7, 75).ppf(0.025), 3), 0.035), "flat upper limit": (round(stats.beta(7, 75).ppf(0.975), 3), 0.154),
    "rate new": (round(6 / exposure_new, 1), 15.5), "rate register": (round(16 / exposure_reg, 1), 8.2),
    "new above limit": (round(post_new.sf(-np.log(0.95) / 0.5 * 100), 2), 0.76), "register above limit": (round(post_reg.sf(-np.log(0.95) / 0.5 * 100), 2), 0.16),
    "predictive mean flat": (round(stats.betabinom(100, 7, 75).mean(), 1), 8.5), "P(8 or more) flat": (round(stats.betabinom(100, 7, 75).sf(7), 2), 0.56),
}
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
assert not bad, bad
print("all", len(checks), "checks pass")

expected = ["0.89", "0.38", "0.81", "260.1", "0.035 to 0.154", "15.5 per 100", "0.76", "44.8"]
expected_pt = ["0.89", "0.38", "0.81", "260.1", "0.035 a 0.154", "15.5 por 100", "0.76", "44.8"]
for name, items in (("ch01_bayesian_inference_en.ipynb", expected), ("ch01_inferencia_bayesiana_pt.ipynb", expected_pt)):
    path = ROOT / "chapters/ch01" / name
    if not path.exists():
        continue
    text = " ".join("".join(o.get("text", "")) for c in json.load(open(path))["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
print("notebook outputs carry the expected numbers")

# Presentation checks of the notebooks: table headers, rendered formulas, unresolved references, section 1.2 simulation, rate and predictive results
more = {
    "ch01_bayesian_inference_en.ipynb": ["38 of 40", "0.943", "weight | mean | P(risk > 5%) | 95% credible interval", "patients | prior | mean | P(risk > 5%)", "0.028 to 0.156", "0.6 to 4.0", "5.7 to 33.8", "2.0 to 18.0", "1.0 to 10.0", "0.87"],
    "ch01_inferencia_bayesiana_pt.ipynb": ["38 de 40", "0.943", "peso | média | P(risco > 5%) | intervalo de credibilidade de 95%", "pacientes | priori | média | P(risco > 5%)", "0.028 a 0.156", "0.6 a 4.0", "5.7 a 33.8", "2.0 a 18.0", "1.0 a 10.0", "0.87"],
}
import re
for name, items in more.items():
    path = ROOT / "chapters/ch01" / name
    if not path.exists():
        continue
    cells = json.load(open(path))["cells"]
    text = " ".join("".join(o.get("text", "")) for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []))
    missing = [i for i in items if i not in text]
    assert not missing, (name, missing)
    md = [("".join(c["source"])) for c in cells if c["cell_type"] == "markdown"]
    assert not [m for m in md if "\\ref" in m], (name, "unresolved \\ref in a markdown cell")
    assert not [m for m in md if re.search(r"\$[^$]*[^\\\\]%[^$]*\$", m)], (name, "bare % inside math (starts a comment in MathJax)")
    for old in ("standard dose", "dose padrão", "new protocol", "protocolo novo", "80 new patients", "80 pacientes novos"):
        assert not [m for m in md if old in m], (name, old)
    if name.endswith("_pt.ipynb"):
        assert "credible interval" not in text and "P(risk" not in text, (name, "English fragment in a Portuguese output")
print("notebook presentation checks pass")
