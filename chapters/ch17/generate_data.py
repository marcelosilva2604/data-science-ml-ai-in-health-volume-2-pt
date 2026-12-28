"""Chapter 17 folder (Volume 2, new book chapter 17): instrumental variables, mediation, and time-varying treatment.
Synthetic data. 2,400 adults with uncontrolled hypertension in a health plan. A text-message reminder (Z) is randomized 1:1; it raises attendance at the nurse
titration program (A1), which also depends on an unmeasured motivation U and on baseline SBP. Program attendance raises adherence (M, % of days with medication taken)
and lowers SBP at 3 months (L3); at 3 months treatment is intensified (A2) according to L3 and baseline SBP only; SBP at 6 months (Y) depends on L3, A2, A1 (direct) and U.
Run: python3 generate_data.py  (seed 22). The truth by construction (counterfactuals with shared noise, 400,000 adults) goes to data/unpublished_by_construction.csv."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
P = dict(a1_int=-0.5, a1_z=1.5, a1_u=0.9, a1_l0=0.02, m_int=55.0, m_a=20.0, m_u=8.0, m_sd=10.0, l_a=-6.0, l_m=-0.10, l_u=-3.0, l_sd=8.0, a2_int=-1.0, a2_l=0.05, a2_l0=0.02,
         y_a2=-4.0, y_a1=-2.0, y_u=-2.0, y_sd=7.0, z_y=0.0)
expit = lambda x: 1 / (1 + np.exp(-x))
def draw(rng, n):
    return dict(l0=rng.normal(150, 12, n), age=np.clip(rng.normal(58, 10, n), 30, 85).round(), male=rng.binomial(1, 0.5, n), bmi=np.clip(rng.normal(29, 4.5, n), 18, 50).round(1), u=rng.normal(0, 1, n),
                z=rng.binomial(1, 0.5, n), e_m=rng.normal(0, 1, n), e_l=rng.normal(0, 1, n), e_y=rng.normal(0, 1, n), u1=rng.random(n), u2=rng.random(n))
def a1_natural(d, p=P): return (d["u1"] < expit(p["a1_int"] + p["a1_z"] * d["z"] + p["a1_u"] * d["u"] + p["a1_l0"] * (d["l0"] - 150))).astype(int)
def adherence(d, a, p=P): return np.clip(p["m_int"] + p["m_a"] * a + p["m_u"] * d["u"] + p["m_sd"] * d["e_m"], 0, 100)
def sbp3(d, a, m, p=P): return d["l0"] + p["l_a"] * a + p["l_m"] * (m - 55.0) + p["l_u"] * d["u"] + p["l_sd"] * d["e_l"]
def a2_rule(d, l3, p=P): return (d["u2"] < expit(p["a2_int"] + p["a2_l"] * (l3 - 140) + p["a2_l0"] * (d["l0"] - 150))).astype(int)
def sbp6(d, l3, a2, a1, p=P): return l3 + p["y_a2"] * a2 + p["y_a1"] * a1 + p["y_u"] * d["u"] + p["y_sd"] * d["e_y"] + p["z_y"] * d["z"]
def simulate(rng, n):
    d = draw(rng, n); a1 = a1_natural(d); m = adherence(d, a1); l3 = sbp3(d, a1, m); a2 = a2_rule(d, l3); y = sbp6(d, l3, a2, a1)
    return d, a1, m, l3, a2, y
if __name__ == "__main__":
    rng = np.random.default_rng(22); n = 2400; d, a1, m, l3, a2, y = simulate(rng, n)
    df = pd.DataFrame({"patient_id": np.arange(1, n + 1), "reminder": d["z"], "program": a1, "age": d["age"], "male": d["male"], "bmi": d["bmi"], "sbp0": d["l0"].round(1), "adherence": m.round(1), "sbp3": l3.round(1), "intensified": a2, "sbp6": y.round(1)})
    (HERE / "data").mkdir(exist_ok=True); df.to_csv(HERE / "data/hypertension.csv", index=False)
    N = 400000; r2 = np.random.default_rng(99); D = draw(r2, N)
    def regime(a1v, a2v=None, m_from=None):
        mm = adherence(D, np.full(N, m_from if m_from is not None else a1v)) if m_from is not None else adherence(D, np.full(N, a1v)); l = sbp3(D, np.full(N, a1v), mm)
        a2x = a2_rule(D, l) if a2v is None else np.full(N, a2v); return sbp6(D, l, a2x, np.full(N, a1v)).mean(), l.mean(), mm.mean()
    t = {}
    t["total_effect_program"] = regime(1)[0] - regime(0)[0]          # A1 set, A2 follows the clinic rule
    t["nde"] = regime(1, m_from=0)[0] - regime(0)[0]                   # A1=1 with adherence as under A1=0, A2 follows the rule (natural direct effect)
    t["nie"] = regime(1)[0] - regime(1, m_from=0)[0]                   # through adherence
    t["effect_a1_a2_fixed"] = regime(1, a2v=0)[0] - regime(0, a2v=0)[0]
    t["effect_intensify_given_a1_0"] = regime(0, a2v=1)[0] - regime(0, a2v=0)[0]
    t["mean_sbp6_never"] = regime(0, a2v=0)[0]; t["mean_sbp6_always_both"] = regime(1, a2v=1)[0]; t["joint_always_vs_never"] = regime(1, a2v=1)[0] - regime(0, a2v=0)[0]
    # effect of the reminder Z (intention to treat): A1 depends on Z
    A1z = {z: (D["u1"] < expit(P["a1_int"] + P["a1_z"] * z + P["a1_u"] * D["u"] + P["a1_l0"] * (D["l0"] - 150))).astype(int) for z in (0, 1)}
    def yz(z): 
        Dz = dict(D); Dz["z"] = np.full(N, z); a = A1z[z]; mm = adherence(D, a); l = sbp3(D, a, mm); return sbp6(Dz, l, a2_rule(D, l), a), a
    y1, a_1 = yz(1); y0, a_0 = yz(0); t["itt_reminder"] = y1.mean() - y0.mean(); t["compliance_rate_effect"] = a_1.mean() - a_0.mean()
    comp = (a_1 == 1) & (a_0 == 0); t["complier_share"] = comp.mean(); t["late_program"] = (y1 - y0 - P["z_y"])[comp].mean(); t["att_never_always_check"] = ((a_1 == 1) & (a_0 == 1)).mean()
    for z in (0, 1):
        for a2v in (0, 1):
            Dz = dict(D); Dz["z"] = np.full(N, z); a = A1z[z]; mm = adherence(D, a); l = sbp3(D, a, mm); t["y_z%d_a2%d" % (z, a2v)] = sbp6(Dz, l, np.full(N, a2v), a).mean()
    t["effect_z_a2fixed"] = t["y_z1_a20"] - t["y_z0_a20"]; t["effect_a2_z0"] = t["y_z0_a21"] - t["y_z0_a20"]; t["joint_z1a21_vs_z0a20"] = t["y_z1_a21"] - t["y_z0_a20"]
    pd.Series(t, name="value").to_frame().to_csv(HERE / "data/unpublished_by_construction.csv")
    print(df.describe().T[["mean", "std", "min", "max"]].round(2)); print("program", df.program.mean(), "intensified", df.intensified.mean()); print(pd.Series(t).round(3))
