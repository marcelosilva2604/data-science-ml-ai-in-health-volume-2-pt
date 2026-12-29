"""All code cells of the Chapter 16 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; one helper only (the propensity score fit), because every section reuses it; matching, weighting, the doubly robust estimator, the bootstrap, and the difference-in-differences are written out.
The case: a group prenatal care program in 40 primary care clinics; a patient file (5,000 women) and a clinic panel (40 clinics x 24 months); the true effects are known by construction."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 16 · Propensity Scores and Difference-in-Differences: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the group prenatal care program, through the department's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/patients.csv` (5,000 pregnant women: covariates, `program`, `birth_weight`), `data/clinic_panel.csv` and `data/clinic_panel_trend.csv` (40 clinics x 24 months; the second has an extra pre-trend). `data/patients_truth.csv` has both potential outcomes and the individual effect: it exists **by construction**; a real analyst never has it.

**Methods.** The propensity score, balance, matching, weighting, the doubly robust (AIPW) estimator, the bootstrap, and the difference-in-differences with an event study and a placebo are computed with `pandas`, `numpy`, and `statsmodels`. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 16 · Escores de Propensão e Diferença em Diferenças: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, o programa de pré-natal em grupo, pelas perguntas do departamento. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/patients.csv` (5.000 gestantes: covariáveis, `program`, `birth_weight`), `data/clinic_panel.csv` e `data/clinic_panel_trend.csv` (40 clínicas x 24 meses; o segundo tem uma pré-tendência extra). `data/patients_truth.csv` tem os dois desfechos potenciais e o efeito individual: existe **por construção**; um analista real nunca o tem.

**Métodos.** O escore de propensão, o balanço, o pareamento, a ponderação, o estimador duplamente robusto (AIPW), o bootstrap e a diferença em diferenças com estudo de eventos e placebo são calculados com `pandas`, `numpy` e `statsmodels`. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 17, panel seed 20, `generate_data.py`). Teaching values only; nothing here evaluates a real group prenatal care program.|Dados sintéticos (semente 17, semente do painel 20, `generate_data.py`). Valores de ensino; nada aqui avalia um programa real de pré-natal em grupo.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the files and define the one helper: the propensity score (logistic regression)|Leia os arquivos e defina o único auxiliar: o escore de propensão (regressão logística)⟧
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score

d = pd.read_csv("data/patients.csv")
truth = pd.read_csv("data/patients_truth.csv")
panel = pd.read_csv("data/clinic_panel.csv")
panel_trend = pd.read_csv("data/clinic_panel_trend.csv")
n = len(d)
a = d["program"].to_numpy()
cov = ["age", "smoker", "hypertension", "bmi", "first_visit", "insured"]
ps_formula = "program ~ age + smoker + hypertension + bmi + first_visit + insured"
effect = truth["effect"]

def add_score(data, formula):
    # fit the logistic model of enrollment and add the score and its logit
    model = smf.logit(formula, data).fit(disp=0)
    out = data.copy()
    out["ps"] = model.predict(data)
    out["lps"] = np.log(out["ps"] / (1 - out["ps"]))
    return out, model

def smd(data, col, w):
    # standardized mean difference, weighted if w is given (w = array of ones for no weights)
    g1 = data["program"].to_numpy() == 1
    x = data[col].to_numpy().astype(float)
    m1 = np.sum(w[g1] * x[g1]) / np.sum(w[g1])
    m0 = np.sum(w[~g1] * x[~g1]) / np.sum(w[~g1])
    v1 = np.sum(w[g1] * (x[g1] - m1) ** 2) / np.sum(w[g1])
    v0 = np.sum(w[~g1] * (x[~g1] - m0) ** 2) / np.sum(w[~g1])
    return (m1 - m0) / np.sqrt((v1 + v0) / 2)

# 2. ⟦Describe the cohort and the truth known by construction|Descreva a coorte e a verdade conhecida por construção⟧
print("⟦women, clinics, enrolled:|gestantes, clínicas, inscritas:⟧", n, d["clinic"].nunique(), int(a.sum()), "(", round(100 * a.mean(), 1), "%)")
print("⟦age, smoker %, hypertension %, BMI, week of the first visit, insured %, birth weight in g (mean, sd):|idade, % tabagista, % hipertensas, IMC, semana da primeira consulta, % segurada, peso ao nascer em g (média, dp):⟧", round(d["age"].mean(), 1), round(100 * d["smoker"].mean(), 1), round(100 * d["hypertension"].mean(), 1), round(d["bmi"].mean(), 1), round(d["first_visit"].mean(), 1), round(100 * d["insured"].mean(), 1), round(d["birth_weight"].mean(), 1), round(d["birth_weight"].std(), 1))
true_ate = effect.mean()
true_att = effect[a == 1].mean()
print("⟦true average effect, in the enrolled, in the not enrolled:|efeito médio verdadeiro, nas inscritas, nas não inscritas:⟧", round(true_ate, 4), round(true_att, 4), round(effect[a == 0].mean(), 4), "; ⟦sd of individual effects:|dp dos efeitos individuais:⟧", round(effect.std(), 3))
''')
C["s2"] = R('''
# 1. ⟦Table 16.2: means and standardized mean differences|Tabela 16.2: médias e diferenças padronizadas de médias⟧
ones = np.ones(n)
for c in cov:
    print(c, ": ⟦not enrolled|não inscritas⟧", round(d[d["program"] == 0][c].mean(), 2), ", ⟦enrolled|inscritas⟧", round(d[d["program"] == 1][c].mean(), 2), ", SMD", round(smd(d, c, ones), 3))

# 2. ⟦Crude comparison and regression adjustment|Comparação bruta e ajuste por regressão⟧
y1 = d["birth_weight"][a == 1]
y0 = d["birth_weight"][a == 0]
se = np.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
print("⟦mean birth weight in g, enrolled, not enrolled; difference, interval:|peso médio ao nascer em g, inscritas, não inscritas; diferença, intervalo:⟧", round(y1.mean(), 3), round(y0.mean(), 3), round(y1.mean() - y0.mean(), 3), round(y1.mean() - y0.mean() - 1.96 * se, 3), round(y1.mean() - y0.mean() + 1.96 * se, 3))
print("⟦error against the true average effect:|erro contra o efeito médio verdadeiro:⟧", round(y1.mean() - y0.mean() - true_ate, 3))
reg = smf.ols("birth_weight ~ program + age + smoker + hypertension + bmi + first_visit + insured", d).fit()
print("⟦regression adjustment: coefficient, se:|ajuste por regressão: coeficiente, ep:⟧", round(reg.params["program"], 3), round(reg.bse["program"], 3))

# 3. ⟦The propensity score: coefficients, AUC, overlap, quintiles, stratification|O escore de propensão: coeficientes, AUC, sobreposição, quintos, estratificação⟧
dp, ps_model = add_score(d, ps_formula)
print("⟦coefficients:|coeficientes:⟧", ps_model.params.round(3).to_dict(), "; AUC", round(roc_auc_score(a, dp["ps"]), 3))
print("⟦score range, enrolled and not enrolled:|faixa do escore, inscritas e não inscritas:⟧", round(dp["ps"][a == 1].min(), 3), round(dp["ps"][a == 1].max(), 3), round(dp["ps"][a == 0].min(), 3), round(dp["ps"][a == 0].max(), 3))
top = dp["ps"][a == 0].max()
print("⟦enrolled above the maximum of the not enrolled; above 0.95; women above 0.99:|inscritas acima do máximo das não inscritas; acima de 0,95; gestantes acima de 0,99:⟧", int(((dp["ps"] > top) & (a == 1)).sum()), int(((dp["ps"] > 0.95) & (a == 1)).sum()), int((dp["ps"] > 0.99).sum()))
print("⟦not enrolled below the minimum of the enrolled:|não inscritas abaixo do mínimo das inscritas:⟧", int(((dp["ps"] < dp["ps"][a == 1].min()) & (a == 0)).sum()))
q = pd.qcut(dp["ps"], 5, labels=False)
print("⟦highest fifth: enrolled, not enrolled:|quinto mais alto: inscritas, não inscritas:⟧", int(((q == 4) & (a == 1)).sum()), int(((q == 4) & (a == 0)).sum()))
print("⟦enrolled share by fifth:|proporção inscrita por quinto:⟧", dp.groupby(q)["program"].mean().round(3).tolist(), "; ⟦mean age:|idade média:⟧", dp.groupby(q)["age"].mean().round(1).tolist())
diffs = []
for k, g in dp.groupby(q):
    diffs.append(g["birth_weight"][g["program"] == 1].mean() - g["birth_weight"][g["program"] == 0].mean())
print("⟦differences by fifth; average:|diferenças por quinto; média:⟧", np.round(diffs, 3), round(np.mean(diffs), 3))

# 4. ⟦Odds ratios of the score model|Razões de chances do modelo do escore⟧
print("⟦odds ratios:|razões de chances:⟧", np.exp(ps_model.params).round(2).to_dict())
''')
C["s3"] = R('''
# 1. ⟦Matching one to one on the logit of the score, without replacement, random order, caliper 0.2 sd|Pareamento um a um no logit do escore, sem reposição, ordem aleatória, calibre 0,2 dp⟧
def match(data, caliper_sd, seed):
    rng = np.random.default_rng(seed)
    treated = data[data["program"] == 1]
    controls = data[data["program"] == 0]
    caliper = caliper_sd * data["lps"].std()
    available = np.ones(len(controls), dtype=bool)
    control_lps = controls["lps"].to_numpy()
    pairs = []
    for i in rng.permutation(len(treated)):
        dist = np.abs(control_lps - treated["lps"].iloc[i])
        dist[~available] = np.inf
        j = int(np.argmin(dist))
        if dist[j] <= caliper:
            available[j] = False
            pairs.append((treated.index[i], controls.index[j]))
    t_idx = [p[0] for p in pairs]
    c_idx = [p[1] for p in pairs]
    return t_idx, c_idx

t_idx, c_idx = match(dp, 0.2, 0)
effect_match = d.loc[t_idx, "birth_weight"].mean() - d.loc[c_idx, "birth_weight"].mean()
print("⟦pairs, enrolled unmatched; effect; true effect in the matched enrolled; true effect in all the enrolled:|pares, inscritas sem par; efeito; efeito verdadeiro nas inscritas pareadas; efeito verdadeiro em todas as inscritas:⟧", len(t_idx), int(a.sum()) - len(t_idx), round(effect_match, 3), round(effect[t_idx].mean(), 3), round(true_att, 3))

# 2. ⟦Balance after matching|Balanço depois do pareamento⟧
matched = pd.concat([dp.loc[t_idx], dp.loc[c_idx]])
before = {c: round(smd(dp, c, np.ones(n)), 3) for c in cov}
after = {c: round(smd(matched, c, np.ones(len(matched))), 3) for c in cov}
print("⟦SMD before:|DPM antes:⟧", before, "\\n⟦SMD after:|DPM depois:⟧", after)

# 3. ⟦Bootstrap interval, refitting the score in each of 100 samples|Intervalo bootstrap, reajustando o escore em cada uma de 100 amostras⟧
rng = np.random.default_rng(5)
boot_match = []
for b in range(100):
    s = d.iloc[rng.integers(0, n, n)].reset_index(drop=True)
    sp, m_ = add_score(s, ps_formula)
    ti, ci = match(sp, 0.2, 0)
    boot_match.append(s.loc[ti, "birth_weight"].mean() - s.loc[ci, "birth_weight"].mean())
print("⟦bootstrap se, 95% percentile interval:|ep bootstrap, intervalo percentil de 95%:⟧", round(np.std(boot_match, ddof=1), 3), np.round(np.percentile(boot_match, [2.5, 97.5]), 3))

# 4. ⟦Calipers and matching with replacement|Calibres e pareamento com reposição⟧
for cal in [0.05, 0.1, 0.2, 0.5, 100]:
    ti, ci = match(dp, cal, 0)
    mm = pd.concat([dp.loc[ti], dp.loc[ci]])
    print("⟦caliper|calibre⟧", cal, ": ⟦pairs|pares⟧", len(ti), ", ⟦estimate|estimativa⟧", round(d.loc[ti, "birth_weight"].mean() - d.loc[ci, "birth_weight"].mean(), 3), ", ⟦true in matched|verdadeiro nas pareadas⟧", round(effect[ti].mean(), 3), ", ⟦largest SMD|maior DPM⟧", round(max(abs(smd(mm, c, np.ones(len(mm)))) for c in cov), 3))
treated = dp[dp["program"] == 1]
controls = dp[dp["program"] == 0]
cal = 0.2 * dp["lps"].std()
ti = []
ci = []
for i in range(len(treated)):
    dist = np.abs(controls["lps"].to_numpy() - treated["lps"].iloc[i])
    j = int(np.argmin(dist))
    if dist[j] <= cal:
        ti.append(treated.index[i])
        ci.append(controls.index[j])
print("⟦with replacement: pairs, distinct controls, estimate, true in matched:|com reposição: pares, controles distintos, estimativa, verdadeiro nas pareadas:⟧", len(ti), len(set(ci)), round(d.loc[ti, "birth_weight"].mean() - d.loc[ci, "birth_weight"].mean(), 3), round(effect[ti].mean(), 3))
mm_r = pd.concat([dp.loc[ti], dp.loc[ci]])
print("⟦with replacement: enrolled with no control within the caliper; largest SMD:|com reposição: inscritas sem nenhum controle dentro do calibre; maior DPM:⟧", len(treated) - len(ti), round(max(abs(smd(mm_r, c, np.ones(len(mm_r)))) for c in cov), 3))

# 5. ⟦Other random orders of matching, and the true effect in the enrolled left out|Outras ordens aleatórias do pareamento e o efeito verdadeiro nas inscritas deixadas de fora⟧
orders = []
for seed_ in range(1, 11):
    ti_, ci_ = match(dp, 0.2, seed_)
    orders.append((len(ti_), round(d.loc[ti_, "birth_weight"].mean() - d.loc[ci_, "birth_weight"].mean(), 1)))
print("⟦ten other orders (pairs, estimate):|dez outras ordens (pares, estimativa):⟧", orders)
left_out = [i for i in dp.index[a == 1] if i not in set(t_idx)]
print("⟦true effect in the enrolled left out:|efeito verdadeiro nas inscritas deixadas de fora:⟧", round(effect[left_out].mean(), 2))
''')
C["s4"] = R('''
# 1. ⟦Inverse probability weights: stabilized and unstabilized, average effect|Pesos pelo inverso da probabilidade: estabilizados e não estabilizados, efeito médio⟧
ps = dp["ps"].to_numpy()
y = d["birth_weight"].to_numpy()
w_un = np.where(a == 1, 1 / ps, 1 / (1 - ps))
w = np.where(a == 1, a.mean() / ps, (1 - a.mean()) / (1 - ps))
def weighted_diff(wts):
    return np.sum(wts[a == 1] * y[a == 1]) / np.sum(wts[a == 1]) - np.sum(wts[a == 0] * y[a == 0]) / np.sum(wts[a == 0])
print("⟦average effect, stabilized and unstabilized:|efeito médio, estabilizado e não estabilizado:⟧", round(weighted_diff(w), 3), round(weighted_diff(w_un), 3))
print("⟦stabilized weights: min, max, mean; unstabilized max, mean:|pesos estabilizados: mín, máx, média; não estabilizados máx, média:⟧", round(w.min(), 2), round(w.max(), 2), round(w.mean(), 3), round(w_un.max(), 2), round(w_un.mean(), 2))
print("⟦weight percentiles, unstabilized (0, 1, 25, 50, 75, 99, 100):|percentis dos pesos, não estabilizados (0, 1, 25, 50, 75, 99, 100):⟧", np.round(np.percentile(w_un, [0, 1, 25, 50, 75, 99, 100]), 2))
ess1 = w[a == 1].sum() ** 2 / (w[a == 1] ** 2).sum()
ess0 = w[a == 0].sum() ** 2 / (w[a == 0] ** 2).sum()
print("⟦effective sample size, enrolled, not enrolled:|tamanho efetivo da amostra, inscritas, não inscritas:⟧", round(ess1), round(ess0))

# 2. ⟦Balance after weighting; truncation at the 1st and 99th percentiles|Balanço depois da ponderação; truncamento nos percentis 1 e 99⟧
print("⟦SMD after weighting:|DPM depois da ponderação:⟧", {c: round(smd(dp, c, w), 3) for c in cov})
lo, hi = np.percentile(w, [1, 99])
print("⟦truncated:|truncado:⟧", round(weighted_diff(np.clip(w, lo, hi)), 3))

# 3. ⟦Effect in the enrolled: weight 1 for the enrolled and e/(1-e) for the not enrolled|Efeito nas inscritas: peso 1 para as inscritas e e/(1-e) para as não inscritas⟧
w_att = np.where(a == 1, 1.0, ps / (1 - ps))
print("⟦effect in the enrolled by weighting:|efeito nas inscritas por ponderação:⟧", round(weighted_diff(w_att), 3))

# 4. ⟦Bootstrap (200 samples, score refitted): average effect and effect in the enrolled|Bootstrap (200 amostras, escore reajustado): efeito médio e efeito nas inscritas⟧
rng = np.random.default_rng(5)
boot_ate = []
boot_att = []
for b in range(200):
    s = d.iloc[rng.integers(0, n, n)].reset_index(drop=True)
    sp, m_ = add_score(s, ps_formula)
    p_ = sp["ps"].to_numpy()
    a_ = sp["program"].to_numpy()
    y_ = sp["birth_weight"].to_numpy()
    w_ = np.where(a_ == 1, a_.mean() / p_, (1 - a_.mean()) / (1 - p_))
    boot_ate.append(np.sum(w_[a_ == 1] * y_[a_ == 1]) / np.sum(w_[a_ == 1]) - np.sum(w_[a_ == 0] * y_[a_ == 0]) / np.sum(w_[a_ == 0]))
    wa_ = np.where(a_ == 1, 1.0, p_ / (1 - p_))
    boot_att.append(np.sum(wa_[a_ == 1] * y_[a_ == 1]) / np.sum(wa_[a_ == 1]) - np.sum(wa_[a_ == 0] * y_[a_ == 0]) / np.sum(wa_[a_ == 0]))
print("⟦average effect: bootstrap se, interval:|efeito médio: ep bootstrap, intervalo:⟧", round(np.std(boot_ate, ddof=1), 3), np.round(np.percentile(boot_ate, [2.5, 97.5]), 3), "; ⟦in the enrolled:|nas inscritas:⟧", round(np.std(boot_att, ddof=1), 3), np.round(np.percentile(boot_att, [2.5, 97.5]), 3))

# 5. ⟦A richer score (squares), and a wrong score (BMI only)|Um escore mais rico (quadrados) e um escore errado (só IMC)⟧
for label, formula in [("⟦squares|quadrados⟧", ps_formula + " + I(age**2) + I(bmi**2)"), ("⟦BMI only|só IMC⟧", "program ~ bmi")]:
    s2, m2 = add_score(d, formula)
    p2 = s2["ps"].to_numpy()
    w2 = np.where(a == 1, a.mean() / p2, (1 - a.mean()) / (1 - p2))
    print(label, ": ⟦average effect|efeito médio⟧", round(weighted_diff(w2), 3), ", ⟦largest SMD|maior DPM⟧", round(max(abs(smd(s2, c, w2)) for c in cov), 3), ", AUC", round(roc_auc_score(a, p2), 3))

# 6. ⟦Stabilized weights: percentiles; balance under the weights for the effect in the enrolled|Pesos estabilizados: percentis; balanço sob os pesos para o efeito nas inscritas⟧
print("⟦stabilized percentiles (0, 1, 25, 50, 75, 99, 100):|percentis dos estabilizados (0, 1, 25, 50, 75, 99, 100):⟧", np.round(np.percentile(w, [0, 1, 25, 50, 75, 99, 100]), 2))
print("⟦SMD after the weights for the enrolled:|DPM depois dos pesos para as inscritas:⟧", {c: round(smd(dp, c, w_att), 3) for c in cov})
''')
C["s5"] = R('''
# 1. ⟦Doubly robust (AIPW): outcome models by arm plus the propensity score|Duplamente robusto (AIPW): modelos de desfecho por braço mais o escore de propensão⟧
out_formula = "birth_weight ~ age + smoker + hypertension + bmi + first_visit + insured"
m1 = smf.ols(out_formula, d[d["program"] == 1]).fit()
m0 = smf.ols(out_formula, d[d["program"] == 0]).fit()
mu1 = m1.predict(d).to_numpy()
mu0 = m0.predict(d).to_numpy()
aipw = np.mean(mu1 - mu0 + a * (y - mu1) / ps - (1 - a) * (y - mu0) / (1 - ps))
print("⟦AIPW average effect; error against the truth:|efeito médio AIPW; erro contra a verdade:⟧", round(aipw, 3), round(aipw - true_ate, 3))

# 2. ⟦Bootstrap of AIPW, 200 samples|Bootstrap do AIPW, 200 amostras⟧
rng = np.random.default_rng(5)
boot_aipw = []
for b in range(200):
    s = d.iloc[rng.integers(0, n, n)].reset_index(drop=True)
    sp, m_ = add_score(s, ps_formula)
    a_ = sp["program"].to_numpy()
    y_ = sp["birth_weight"].to_numpy()
    p_ = sp["ps"].to_numpy()
    f1 = smf.ols(out_formula, sp[sp["program"] == 1]).fit()
    f0 = smf.ols(out_formula, sp[sp["program"] == 0]).fit()
    u1 = f1.predict(sp).to_numpy()
    u0 = f0.predict(sp).to_numpy()
    boot_aipw.append(np.mean(u1 - u0 + a_ * (y_ - u1) / p_ - (1 - a_) * (y_ - u0) / (1 - p_)))
print("⟦bootstrap se, interval:|ep bootstrap, intervalo:⟧", round(np.std(boot_aipw, ddof=1), 3), np.round(np.percentile(boot_aipw, [2.5, 97.5]), 3))

# 3. ⟦Double robustness: each model with the six covariates or the BMI only|Dupla robustez: cada modelo com as seis covariáveis ou só o IMC⟧
def aipw_combo(ps_f, out_f):
    dpp, m_ = add_score(d, ps_f)
    f1 = smf.ols(out_f, d[d["program"] == 1]).fit()
    f0 = smf.ols(out_f, d[d["program"] == 0]).fit()
    u1 = f1.predict(d).to_numpy()
    u0 = f0.predict(d).to_numpy()
    p_ = dpp["ps"].to_numpy()
    return np.mean(u1 - u0 + a * (y - u1) / p_ - (1 - a) * (y - u0) / (1 - p_))
six_out = "birth_weight ~ age + smoker + hypertension + bmi + first_visit + insured"
print("⟦six and six; BMI-only score and six; six and BMI-only outcome; both BMI only:|seis e seis; escore só IMC e seis; seis e desfecho só IMC; os dois só IMC:⟧", round(aipw_combo(ps_formula, six_out), 3), round(aipw_combo("program ~ bmi", six_out), 3), round(aipw_combo(ps_formula, "birth_weight ~ bmi"), 3), round(aipw_combo("program ~ bmi", "birth_weight ~ bmi"), 3))
''')
C["s6"] = R('''
# 1. ⟦Poor overlap: restrict to women aged 18 or more and refit the score|Sobreposição pobre: restringir a gestantes com 18 anos ou mais e reajustar o escore⟧
print("⟦women under 18, share enrolled:|gestantes com menos de 18 anos, proporção inscrita:⟧", int((d["age"] < 18).sum()), round(a[d["age"] < 18].mean(), 3), "; ⟦enrolled, not enrolled:|inscritas, não inscritas:⟧", int(a[d["age"] < 18].sum()), int((1 - a[d["age"] < 18]).sum()))
sub = d[d["age"] >= 18].reset_index(drop=True)
sp, m_ = add_score(sub, ps_formula)
p_ = sp["ps"].to_numpy()
a_ = sp["program"].to_numpy()
y_ = sp["birth_weight"].to_numpy()
w_ = np.where(a_ == 1, a_.mean() / p_, (1 - a_.mean()) / (1 - p_))
est_sub = np.sum(w_[a_ == 1] * y_[a_ == 1]) / np.sum(w_[a_ == 1]) - np.sum(w_[a_ == 0] * y_[a_ == 0]) / np.sum(w_[a_ == 0])
print("⟦restricted: women, effect by weighting, true average effect in the subset:|restrito: gestantes, efeito por ponderação, efeito médio verdadeiro no subconjunto:⟧", len(sub), round(est_sub, 3), round(effect[d["age"] >= 18].mean(), 3))

# 2. ⟦Effect by age: weighting against the truth|Efeito por idade: ponderação contra a verdade⟧
for lo_, hi_ in [(0, 19), (19, 34), (34, 99)]:
    m = ((d["age"] > lo_) & (d["age"] <= hi_)).to_numpy()
    est_g = np.sum(w[m & (a == 1)] * y[m & (a == 1)]) / np.sum(w[m & (a == 1)]) - np.sum(w[m & (a == 0)] * y[m & (a == 0)]) / np.sum(w[m & (a == 0)])
    print("(", lo_, ",", hi_, "] : n", int(m.sum()), ", ⟦enrolled|inscritas⟧", int((m & (a == 1)).sum()), ", ⟦weighted|ponderado⟧", round(est_g, 3), ", ⟦true|verdadeiro⟧", round(effect[m].mean(), 3))

# 3. ⟦Clinic in the score, and a bootstrap that resamples clinics|Clínica no escore e um bootstrap que reamostra clínicas⟧
sc, mc = add_score(d, ps_formula + " + C(clinic)")
pc = sc["ps"].to_numpy()
wc = np.where(a == 1, a.mean() / pc, (1 - a.mean()) / (1 - pc))
print("⟦effect with the clinic in the score:|efeito com a clínica no escore:⟧", round(np.sum(wc[a == 1] * y[a == 1]) / np.sum(wc[a == 1]) - np.sum(wc[a == 0] * y[a == 0]) / np.sum(wc[a == 0]), 3), "; ⟦share enrolled by clinic, min, max:|proporção inscrita por clínica, mín, máx:⟧", round(d.groupby("clinic")["program"].mean().min(), 3), round(d.groupby("clinic")["program"].mean().max(), 3))
rng = np.random.default_rng(5)
clinics = d["clinic"].unique()
boot_cl = []
for b in range(200):
    pick = rng.choice(clinics, len(clinics), replace=True)
    s = pd.concat([d[d["clinic"] == c] for c in pick], ignore_index=True)
    sp, m_ = add_score(s, ps_formula)
    p_ = sp["ps"].to_numpy()
    a_ = sp["program"].to_numpy()
    y_ = sp["birth_weight"].to_numpy()
    w_ = np.where(a_ == 1, a_.mean() / p_, (1 - a_.mean()) / (1 - p_))
    boot_cl.append(np.sum(w_[a_ == 1] * y_[a_ == 1]) / np.sum(w_[a_ == 1]) - np.sum(w_[a_ == 0] * y_[a_ == 0]) / np.sum(w_[a_ == 0]))
print("⟦clinic bootstrap se, interval:|ep do bootstrap de clínicas, intervalo:⟧", round(np.std(boot_cl, ddof=1), 3), np.round(np.percentile(boot_cl, [2.5, 97.5]), 3))

# 4. ⟦Intraclass correlation of the birth weight by clinic (one-way ANOVA estimator)|Correlação intraclasse do peso ao nascer por clínica (estimador de ANOVA de uma via)⟧
groups_ = [g["birth_weight"].to_numpy() for _, g in d.groupby("clinic")]
k_ = len(groups_[0])
msb = k_ * np.var([g.mean() for g in groups_], ddof=1)
msw = np.mean([g.var(ddof=1) for g in groups_])
print("⟦intraclass correlation of the birth weight:|correlação intraclasse do peso ao nascer:⟧", round((msb - msw) / (msb + (k_ - 1) * msw), 4))
''')
C["s7"] = R('''
# 1. ⟦The 2 x 2 table of means and the difference-in-differences|A tabela 2 x 2 de médias e a diferença em diferenças⟧
means = panel.groupby(["treated_clinic", "after"])["mean_bw"].mean()
c_before, c_after = means[0][0], means[0][1]
t_before, t_after = means[1][0], means[1][1]
did = (t_after - t_before) - (c_after - c_before)
print("⟦control before, after; treated before, after:|controle antes, depois; tratadas antes, depois:⟧", round(c_before, 3), round(c_after, 3), round(t_before, 3), round(t_after, 3))
print("⟦changes (other, program clinics); difference-in-differences; before and after in program clinics; program minus other after; difference of level before:|mudanças (outras, clínicas do programa); diferença em diferenças; antes e depois nas clínicas do programa; programa menos outras depois; diferença de nível antes:⟧", round(c_after - c_before, 3), round(t_after - t_before, 3), round(did, 3), round(t_after - t_before, 3), round(t_after - c_after, 3), round(t_before - c_before, 3))

# 2. ⟦Two-way fixed effects, clustered by clinic|Efeitos fixos bidirecionais, agrupados por clínica⟧
def twfe(data):
    model = smf.ols("mean_bw ~ program_on + C(clinic) + C(month)", data).fit(cov_type="cluster", cov_kwds={"groups": data["clinic"]})
    return model.params["program_on"], model.bse["program_on"]
b, se_b = twfe(panel)
print("⟦two-way fixed effects: estimate, se, interval (t, 39 df):|efeitos fixos bidirecionais: estimativa, ep, intervalo (t, 39 gl):⟧", round(b, 3), round(se_b, 3), round(b - stats.t.ppf(0.975, 39) * se_b, 3), round(b + stats.t.ppf(0.975, 39) * se_b, 3))

# 3. ⟦Event study relative to month 12, and the joint test of the pre-period|Estudo de eventos relativo ao mês 12 e o teste conjunto do pré-período⟧
def event_study(data):
    q = data.copy()
    names = []
    for k in range(1, 25):
        if k != 12:
            q["e" + str(k)] = ((q["month"] == k) & (q["treated_clinic"] == 1)).astype(int)
            names.append("e" + str(k))
    ev = smf.ols("mean_bw ~ " + " + ".join(names) + " + C(clinic) + C(month)", q).fit(cov_type="cluster", cov_kwds={"groups": q["clinic"]})
    pre = [nm for nm in names if int(nm[1:]) < 12]
    R_ = np.zeros((len(pre), len(ev.params)))
    for i, nm in enumerate(pre):
        R_[i, list(ev.params.index).index(nm)] = 1
    p_joint = float(ev.wald_test(R_, scalar=True).pvalue)
    return ev, names, pre, p_joint
ev, names, pre, p_joint = event_study(panel)
print("⟦pre-period coefficients (months 1-11):|coeficientes do pré-período (meses 1-11):⟧", [round(ev.params[nm], 3) for nm in pre])
print("⟦post-period coefficients (months 13-24):|coeficientes do pós-período (meses 13-24):⟧", [round(ev.params[nm], 3) for nm in names if int(nm[1:]) >= 13], "; ⟦joint test of the pre-period, p:|teste conjunto do pré-período, p:⟧", round(p_joint, 3))

# 4. ⟦Pre-period slope and the placebo (fake start in month 7, months 1-12)|Inclinação do pré-período e o placebo (início falso no mês 7, meses 1-12)⟧
def pre_slope(data):
    pr = data[data["month"] <= 12]
    sl = smf.ols("mean_bw ~ month + treated_clinic:month + C(clinic)", pr).fit(cov_type="cluster", cov_kwds={"groups": pr["clinic"]})
    return sl.params["treated_clinic:month"], sl.bse["treated_clinic:month"]
def placebo(data):
    pl = data[data["month"] <= 12].copy()
    pl["fake"] = ((pl["month"] >= 7) & (pl["treated_clinic"] == 1)).astype(int)
    mp = smf.ols("mean_bw ~ fake + C(clinic) + C(month)", pl).fit(cov_type="cluster", cov_kwds={"groups": pl["clinic"]})
    return mp.params["fake"], mp.bse["fake"]
print("⟦pre-period slope of the group difference (estimate, se); placebo (estimate, se):|inclinação pré-período da diferença entre grupos (estimativa, ep); placebo (estimativa, ep):⟧", np.round(pre_slope(panel), 4), np.round(placebo(panel), 3))

# 5. ⟦The panel with a different pre-trend|O painel com tendência prévia diferente⟧
means_t = panel_trend.groupby(["treated_clinic", "after"])["mean_bw"].mean()
did_t = (means_t[1][1] - means_t[1][0]) - (means_t[0][1] - means_t[0][0])
b_t, se_t = twfe(panel_trend)
ev_t, names_t, pre_t, p_t = event_study(panel_trend)
print("⟦difference-in-differences, two-way (se):|diferença em diferenças, bidirecional (ep):⟧", round(did_t, 3), round(b_t, 3), round(se_t, 3), "; ⟦error against the true +50 g:|erro contra o verdadeiro +50 g:⟧", round(b_t - 50, 3))
print("⟦event study pre-period coefficients; joint p:|coeficientes do pré-período do estudo de eventos; p conjunto:⟧", [round(ev_t.params[nm], 3) for nm in pre_t], round(p_t, 4), "; ⟦pre-period slope; placebo:|inclinação pré-período; placebo:⟧", np.round(pre_slope(panel_trend), 4), np.round(placebo(panel_trend), 3))

# 6. ⟦The joint test with the F distribution (11 and 39 degrees of freedom)|O teste conjunto com a distribuição F (11 e 39 graus de liberdade)⟧
for label, pj in [("⟦parallel trends|tendências paralelas⟧", p_joint), ("⟦different pre-trend|tendência prévia diferente⟧", p_t)]:
    chi2_ = stats.chi2.isf(pj, 11)
    print(label, ": p ⟦(chi-square)|(qui-quadrado)⟧", round(pj, 4), ", p ⟦(F)|(F)⟧", round(1 - stats.f.cdf(chi2_ / 11, 11, 39), 4))
''')
C["s8"] = R('''
# 1. ⟦What each design has: the patient file has one birth weight per woman, with no measurement before the program; the panel has 12 months before the program|O que cada desenho tem: o arquivo de pacientes tem um peso ao nascer por gestante, sem medida antes do programa; o painel tem 12 meses antes do programa⟧
print("⟦columns of the patient file:|colunas do arquivo de pacientes:⟧", list(d.columns))
print("⟦months before the program in the panel; program clinics; other clinics:|meses antes do programa no painel; clínicas do programa; outras clínicas:⟧", int(panel[panel["after"] == 0]["month"].nunique()), int(panel[panel["treated_clinic"] == 1]["clinic"].nunique()), int(panel[panel["treated_clinic"] == 0]["clinic"].nunique()))
''')
C["s9"] = R('''
# 1. ⟦The table of estimates of the report (grams)|A tabela de estimativas do relatório (gramas)⟧
table = [("⟦crude|bruta⟧", y1.mean() - y0.mean()), ("⟦linear regression|regressão linear⟧", reg.params["program"]), ("⟦stratification, fifths|estratificação, quintos⟧", np.mean(diffs)), ("⟦matching (matched enrolled)|pareamento (inscritas pareadas)⟧", effect_match), ("IPTW", weighted_diff(w)), ("⟦IPTW, in the enrolled|IPTW, nas inscritas⟧", weighted_diff(w_att)), ("AIPW", aipw), ("⟦difference-in-differences (clinics)|diferença em diferenças (clínicas)⟧", b)]
for label, est in table:
    print(label, ":", round(est, 3))
print("⟦true: average, in the enrolled, clinic program:|verdadeiros: médio, nas inscritas, programa das clínicas:⟧", round(true_ate, 3), round(true_att, 3), 50)
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Enrollment and covariate balance", "Inscrição e balanço das covariáveis", '''
# 1. ⟦Enrolled and SMD of each covariate (cell of Section 16.2)|Inscritos e DPM de cada covariável (célula da Seção 16.2)⟧
print(int(a.sum()), {c: round(smd(d, c, ones), 3) for c in cov})
''')
ex(2, "Crude comparison", "Comparação bruta", '''
# 1. ⟦Group means, crude difference, interval|Médias dos grupos, diferença bruta, intervalo⟧
print(round(y1.mean(), 2), round(y0.mean(), 2), round(y1.mean() - y0.mean(), 3), round(y1.mean() - y0.mean() - 1.96 * se, 3), round(y1.mean() - y0.mean() + 1.96 * se, 3))
''')
ex(3, "The truth by construction", "A verdade por construção", '''
# 1. ⟦True effects and means if all or none enrolled|Efeitos verdadeiros e médias se todas ou nenhuma se inscrevesse⟧
print(round(true_ate, 4), round(true_att, 4), round(effect[a == 0].mean(), 4), round(truth["bw_if_treated"].mean(), 3), round(truth["bw_if_untreated"].mean(), 3))
''')
ex(4, "Regression adjustment", "Ajuste por regressão", '''
# 1. ⟦Coefficient of the program and error against the truth|Coeficiente do programa e erro contra a verdade⟧
print(round(reg.params["program"], 3), round(reg.bse["program"], 3), round(reg.params["program"] - true_ate, 3))
''')
ex(5, "The propensity score", "O escore de propensão", '''
# 1. ⟦Coefficients, AUC, range, enrolled above the maximum of the not enrolled|Coeficientes, AUC, faixa, inscritas acima do máximo das não inscritas⟧
print(ps_model.params.round(3).to_dict(), round(roc_auc_score(a, dp["ps"]), 3), round(dp["ps"][a == 1].min(), 3), round(dp["ps"][a == 1].max(), 3), round(dp["ps"][a == 0].min(), 3), round(dp["ps"][a == 0].max(), 3), int(((dp["ps"] > top) & (a == 1)).sum()))
''')
ex(6, "Stratification on the score", "Estratificação no escore", '''
# 1. ⟦Differences by fifth and the average|Diferenças por quinto e a média⟧
print(np.round(diffs, 3), round(np.mean(diffs), 3))
''')
ex(7, "Matching", "Pareamento", '''
# 1. ⟦Pairs, effect, largest SMD after matching|Pares, efeito, maior DPM depois do pareamento⟧
print(len(t_idx), round(effect_match, 3), max(abs(v) for v in after.values()), round(effect[t_idx].mean(), 3))
''')
ex(8, "Bootstrap of the matching effect", "Bootstrap do efeito do pareamento", '''
# 1. ⟦Bootstrap se and interval (100 samples)|Erro padrão e intervalo bootstrap (100 amostras)⟧
print(round(np.std(boot_match, ddof=1), 3), np.round(np.percentile(boot_match, [2.5, 97.5]), 3))
''')
ex(9, "Weights and effective sample size", "Pesos e tamanho efetivo da amostra", '''
# 1. ⟦Weighted effect, weight range, effective sample sizes|Efeito ponderado, faixa dos pesos, tamanhos efetivos⟧
print(round(weighted_diff(w), 3), round(weighted_diff(w_un), 3), round(w.min(), 2), round(w.max(), 2), round(w_un.max(), 2), round(ess1), round(ess0))
''')
ex(10, "Balance and truncation", "Balanço e aparação", '''
# 1. ⟦SMD after weighting and the truncated effect|DPM depois da ponderação e o efeito truncado⟧
print({c: round(smd(dp, c, w), 3) for c in cov}, round(weighted_diff(np.clip(w, lo, hi)), 3))
''')
ex(11, "Effect in the enrolled", "Efeito nas inscritas", '''
# 1. ⟦Effect in the enrolled by weighting and its bootstrap|Efeito nas inscritas por ponderação e seu bootstrap⟧
print(round(weighted_diff(w_att), 3), round(np.std(boot_att, ddof=1), 3), np.round(np.percentile(boot_att, [2.5, 97.5]), 3), round(np.std(boot_ate, ddof=1), 3), np.round(np.percentile(boot_ate, [2.5, 97.5]), 3))
''')
ex(12, "A wrong score model", "Um modelo de escore errado", '''
# 1. ⟦Weighting with a score from BMI only (cell of Section 16.4)|Ponderação com um escore só do IMC (célula da Seção 16.4)⟧
s2, m2 = add_score(d, "program ~ bmi")
p2 = s2["ps"].to_numpy()
w2 = np.where(a == 1, a.mean() / p2, (1 - a.mean()) / (1 - p2))
print(round(weighted_diff(w2), 3), round(max(abs(smd(s2, c, w2)) for c in cov), 3))
''')
ex(13, "Doubly robust estimator", "Estimador duplamente robusto", '''
# 1. ⟦AIPW and its bootstrap|AIPW e seu bootstrap⟧
print(round(aipw, 3), round(np.std(boot_aipw, ddof=1), 3), np.round(np.percentile(boot_aipw, [2.5, 97.5]), 3))
''')
ex(14, "Restricted analysis and effect by age", "Análise restrita e efeito por idade", '''
# 1. ⟦Restricted effect and truth in the subset|Efeito restrito e verdade no subconjunto⟧
print(len(sub), round(est_sub, 3), round(effect[d["age"] >= 18].mean(), 3))
for lo_, hi_ in [(0, 19), (19, 34), (34, 99)]:
    m = ((d["age"] > lo_) & (d["age"] <= hi_)).to_numpy()
    print(lo_, hi_, int(m.sum()), round(effect[m].mean(), 3))
''')
ex(15, "The difference-in-differences table", "A tabela da diferença em diferenças", '''
# 1. ⟦Group means, difference-in-differences, and the two wrong comparisons|Médias por grupo, diferença em diferenças e as duas comparações erradas⟧
print(round(c_before, 3), round(c_after, 3), round(t_before, 3), round(t_after, 3), round(did, 3), round(t_after - t_before, 3), round(t_after - c_after, 3), round(t_before - c_before, 3))
''')
ex(16, "Two-way fixed effects, event study, placebo", "Efeitos fixos bidirecionais, estudo de eventos, placebo", '''
# 1. ⟦Estimate, joint test, placebo|Estimativa, teste conjunto, placebo⟧
print(round(b, 3), round(se_b, 3), round(p_joint, 3), np.round(placebo(panel), 3), np.round(pre_slope(panel), 4))
''')
ex(17, "The panel with a different pre-trend", "O painel com tendência prévia diferente", '''
# 1. ⟦Estimate, bias, joint test, placebo in the trend file|Estimativa, viés, teste conjunto, placebo no arquivo com tendência⟧
print(round(did_t, 3), round(b_t, 3), round(b_t - 50, 3), round(p_t, 4), np.round(placebo(panel_trend), 3), np.round(pre_slope(panel_trend), 4))
''')

SECTIONS = [
    ("16.1", "Introduction", "Introdução", "The department asks eight questions; the data are read below.", "O departamento faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("16.2", "Why the crude comparison fails, and the propensity score", "Por que a comparação bruta falha, e o escore de propensão", "Why does the comparison of enrolled and not enrolled not give the effect?", "Por que a comparação de inscritas e não inscritas não dá o efeito?", "s2"),
    ("16.3", "Matching", "Pareamento", "Can the women be made comparable by matching?", "As gestantes podem ser tornadas comparáveis por pareamento?", "s3"),
    ("16.4", "Weighting", "Ponderação", "Can they be made comparable by weighting?", "Podem ser tornadas comparáveis por ponderação?", "s4"),
    ("16.5", "An estimator that uses both models", "Um estimador que usa os dois modelos", "Is there an estimator less sensitive to a wrong model?", "Há um estimador menos sensível a um modelo errado?", "s5"),
    ("16.6", "When propensity score methods fail", "Quando os métodos de escore de propensão falham", "When does the analysis fail?", "Quando a análise falha?", "s6"),
    ("16.7", "Difference-in-differences", "Diferença em diferenças", "What if the clinics, and not the women, were exposed?", "E se as clínicas, e não as gestantes, foram expostas?", "s7"),
    ("16.8", "Choosing between the designs", "Escolher entre os desenhos", "Which design to use?", "Que desenho usar?", "s8"),
    ("16.9", "Reporting and what the department can conclude", "Relato e o que o departamento pode concluir", "What must the report state?", "O que o relatório deve informar?", "s9"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch16" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        part_a.append(("code", C[key]))
    exs = []
    for n_ in range(1, 18):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
