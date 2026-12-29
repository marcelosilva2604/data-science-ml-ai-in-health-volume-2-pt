"""All code cells of the notebook of the chapter on instrumental variables, mediation, and time-varying treatment (Volume 2, book chapter 17; folder ch17): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; one helper (two-stage least squares) because several sections reuse it.
The case: 2,400 adults with uncontrolled hypertension, a randomized reminder, program attendance, adherence, SBP at 3 and 6 months, intensification at 3 months; the truth by construction is in generate_data.py."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 17 · Instrumental Variables, Mediation, and Time-Varying Treatment: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, 2,400 adults with uncontrolled hypertension, a randomized text-message reminder, attendance at a nurse titration program, adherence, and intensification of treatment, through the health plan's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/hypertension.csv` has `patient_id`, `reminder` (randomized), `program`, `age`, `male`, `bmi`, `sbp0`, `adherence`, `sbp3`, `intensified`, and `sbp6`. `data/unpublished_by_construction.csv` holds the effects that the data generator implies (total, direct, and indirect effects of the program, the effect among compliers, the effects of the reminder and of the intensification), computed from 400,000 adults with counterfactual outcomes: it exists **by construction**; a real analyst never has it, and it is used here only to compare. The unmeasured motivation of the story is generated in `generate_data.py` and is not in the file.

**Methods.** Naive and adjusted regression, intention to treat, the Wald and two-stage least squares estimators, simulations of weak instruments and of a violated exclusion restriction, the product-of-coefficients method for mediation, and for the time-varying treatment: regression with and without the 3-month pressure, a weighted marginal structural model, and the parametric g-formula.
""") if LANG == "en" else R("""
# Capítulo 17 · Variáveis Instrumentais, Mediação e Tratamento que Varia no Tempo: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, 2.400 adultos com hipertensão não controlada, um lembrete por mensagem de texto randomizado, o comparecimento a um programa de titulação por enfermagem, a adesão e a intensificação do tratamento, pelas perguntas do plano de saúde. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/hypertension.csv` tem `patient_id`, `reminder` (randomizado), `program`, `age`, `male`, `bmi`, `sbp0`, `adherence`, `sbp3`, `intensified` e `sbp6`. `data/unpublished_by_construction.csv` traz os efeitos que o gerador dos dados implica (efeitos total, direto e indireto do programa, o efeito entre os cumpridores, os efeitos do lembrete e da intensificação), calculados de 400.000 adultos com desfechos contrafactuais: existe **por construção**; um analista real nunca o tem, e aqui serve só para comparar. A motivação não medida da história é gerada em `generate_data.py` e não está no arquivo.

**Métodos.** Regressão ingênua e ajustada, intenção de tratar, os estimadores de Wald e de mínimos quadrados em dois estágios, simulações de instrumentos fracos e de uma restrição de exclusão violada, o método do produto de coeficientes para a mediação e, para o tratamento que varia no tempo: regressão com e sem a pressão dos 3 meses, um modelo estrutural marginal ponderado e a fórmula g paramétrica.
""")
FOOT = R("---\n*⟦Synthetic data (seed 22, `generate_data.py`). Teaching values only; nothing here describes a real trial.|Dados sintéticos (semente 22, `generate_data.py`). Valores de ensino; nada aqui descreve um ensaio real.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the data and define the two-stage least squares helper|Leia os dados e defina o auxiliar de mínimos quadrados em dois estágios⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import generate_data as G

d = pd.read_csv("data/hypertension.csv")
truth = pd.read_csv("data/unpublished_by_construction.csv", index_col=0).iloc[:, 0]
n = len(d)
COVS = ["age", "male", "bmi", "sbp0"]

def tsls(y, x, z, W):
    # two-stage least squares for one treatment x, one instrument z, covariates W: estimate, corrected standard error, first-stage F, first-stage coefficient
    n_ = len(y)
    Xw = np.column_stack([np.ones(n_), W])
    Z1 = np.column_stack([Xw, z])
    X1 = np.column_stack([Xw, x])
    pi = np.linalg.lstsq(Z1, x, rcond=None)[0]
    xhat = Z1 @ pi
    X2 = np.column_stack([Xw, xhat])
    b = np.linalg.lstsq(X2, y, rcond=None)[0]
    res = y - X1 @ b
    s2 = res @ res / (n_ - X1.shape[1])
    se = np.sqrt((s2 * np.linalg.inv(X2.T @ X2))[-1, -1])
    r1 = x - xhat
    rss1 = r1 @ r1
    pi0 = np.linalg.lstsq(Xw, x, rcond=None)[0]
    r0 = x - Xw @ pi0
    F = (r0 @ r0 - rss1) / (rss1 / (n_ - Z1.shape[1]))
    return b[-1], se, F, pi[-1]

# 2. ⟦Describe the file and print the effects by construction|Descreva o arquivo e imprima os efeitos por construção⟧
print("⟦adults; reminder 0/1; program; intensified:|adultos; lembrete 0/1; programa; intensificado:⟧", n, d["reminder"].value_counts().sort_index().tolist(), int(d["program"].sum()), int(d["intensified"].sum()))
print("⟦means (age, male, bmi, sbp0, adherence, sbp3, sbp6):|médias (idade, sexo masculino, imc, pas0, adesão, pas3, pas6):⟧", d[["age", "male", "bmi", "sbp0", "adherence", "sbp3", "sbp6"]].mean().round(2).tolist())
print("⟦program attendance by reminder; balance by reminder (age, male, bmi, sbp0):|comparecimento por lembrete; equilíbrio por lembrete (idade, sexo masculino, imc, pas0):⟧", d.groupby("reminder")["program"].mean().round(3).tolist(), d.groupby("reminder")[COVS].mean().round(2).values.tolist())
print(truth.round(3).to_string())
''')
C["s2"] = R('''
# 1. ⟦Crude and adjusted comparison of attenders with non-attenders|Comparação bruta e ajustada de quem compareceu com quem não compareceu⟧
crude = d[d["program"] == 1]["sbp6"].mean() - d[d["program"] == 0]["sbp6"].mean()
m1 = sm.OLS(d["sbp6"], sm.add_constant(d[["program"] + COVS])).fit(cov_type="HC1")
ci = m1.conf_int().loc["program"]
print("⟦crude difference; adjusted coefficient and interval:|diferença bruta; coeficiente ajustado e intervalo:⟧", round(crude, 2), round(m1.params["program"], 2), round(ci[0], 2), round(ci[1], 2))
print("⟦baseline SBP by program (0, 1); adherence by program (0, 1):|PAS basal por programa (0, 1); adesão por programa (0, 1):⟧", d.groupby("program")["sbp0"].mean().round(2).tolist(), d.groupby("program")["adherence"].mean().round(1).tolist())
print("⟦effect of the program by construction:|efeito do programa por construção:⟧", round(truth["total_effect_program"], 2))
''')
C["s3"] = R('''
# 1. ⟦Intention-to-treat effect of the reminder and the first stage|Efeito de intenção de tratar do lembrete e o primeiro estágio⟧
itt0 = d[d["reminder"] == 1]["sbp6"].mean() - d[d["reminder"] == 0]["sbp6"].mean()
fs0 = d[d["reminder"] == 1]["program"].mean() - d[d["reminder"] == 0]["program"].mean()
mi = sm.OLS(d["sbp6"], sm.add_constant(d[["reminder"] + COVS])).fit(cov_type="HC1")
ci = mi.conf_int().loc["reminder"]
print("⟦crude ITT; adjusted ITT and interval; first-stage difference:|ITT bruto; ITT ajustado e intervalo; diferença do primeiro estágio:⟧", round(itt0, 2), round(mi.params["reminder"], 2), round(ci[0], 2), round(ci[1], 2), round(fs0, 3))
print("⟦adults by reminder and program:|adultos por lembrete e programa:⟧", d.groupby(["reminder", "program"]).size().to_dict())
''')
C["s4"] = R('''
# 1. ⟦Wald estimator and its bootstrap interval|Estimador de Wald e seu intervalo de bootstrap⟧
rng = np.random.default_rng(6)
bs_wald = []
for r in range(1000):
    s = d.iloc[rng.integers(0, n, n)]
    a = s[s["reminder"] == 1]
    b = s[s["reminder"] == 0]
    bs_wald.append((a["sbp6"].mean() - b["sbp6"].mean()) / (a["program"].mean() - b["program"].mean()))
print("⟦Wald estimate; bootstrap interval:|estimativa de Wald; intervalo de bootstrap:⟧", round(itt0 / fs0, 2), np.round(np.percentile(bs_wald, [2.5, 97.5]), 2).tolist())

# 2. ⟦Two-stage least squares with and without covariates|Mínimos quadrados em dois estágios com e sem covariáveis⟧
y = d["sbp6"].to_numpy()
x = d["program"].to_numpy(float)
z = d["reminder"].to_numpy(float)
b, se, F, pi = tsls(y, x, z, d[COVS].to_numpy())
print("⟦2SLS with covariates: estimate, standard error, interval, first-stage coefficient, F:|2SLS com covariáveis: estimativa, erro padrão, intervalo, coeficiente do primeiro estágio, F:⟧", round(b, 2), round(se, 2), round(b - 1.96 * se, 2), round(b + 1.96 * se, 2), round(pi, 3), round(F, 1))
b0, se0, F0, pi0 = tsls(y, x, z, np.zeros((n, 0)))
print("⟦2SLS without covariates: estimate, standard error, F:|2SLS sem covariáveis: estimativa, erro padrão, F:⟧", round(b0, 2), round(se0, 2), round(F0, 1))
print("⟦complier share by construction; effect among compliers by construction:|proporção de cumpridores por construção; efeito entre cumpridores por construção:⟧", round(truth["complier_share"], 3), round(truth["late_program"], 2))
# 3. ⟦Characteristics of always-takers, compliers, and never-takers (Table 17.2, first four rows)|Características dos sempre-tratados, cumpridores e nunca-tratados (Tabela 17.2, quatro primeiras linhas)⟧
A_ = d["program"].to_numpy(float)
Z_ = d["reminder"].to_numpy()
fs_obs = A_[Z_ == 1].mean() - A_[Z_ == 0].mean()
print("⟦share of always-takers; share of never-takers; observed first stage:|proporção de sempre-tratados; proporção de nunca-tratados; primeiro estágio observado:⟧", round(A_[Z_ == 0].mean(), 3), round(1 - A_[Z_ == 1].mean(), 3), round(fs_obs, 3))
for c_ in ["age", "male", "bmi", "sbp0"]:
    X_ = d[c_].to_numpy(float)
    cm_ = ((X_ * A_)[Z_ == 1].mean() - (X_ * A_)[Z_ == 0].mean()) / fs_obs
    print("⟦covariate; all; compliers; always-takers; never-takers:|covariável; todos; cumpridores; sempre-tratados; nunca-tratados:⟧", c_, round(X_.mean(), 2), round(cm_, 2), round(X_[(Z_ == 0) & (A_ == 1)].mean(), 2), round(X_[(Z_ == 1) & (A_ == 0)].mean(), 2))
print("⟦unadjusted Wald-type 2SLS interval:|intervalo 2SLS sem covariáveis:⟧", round(b0 - 1.96 * se0, 2), round(b0 + 1.96 * se0, 2))
print("⟦baseline SBP below 140 mmHg (count); minimum:|PAS basal abaixo de 140 mmHg (contagem); mínimo:⟧", int((d["sbp0"] < 140).sum()), round(d["sbp0"].min(), 1))
r9 = np.random.default_rng(99)
D9 = G.draw(r9, 400000)
A1z9 = {zz: (D9["u1"] < G.expit(G.P["a1_int"] + G.P["a1_z"] * zz + G.P["a1_u"] * D9["u"] + G.P["a1_l0"] * (D9["l0"] - 150))).astype(int) for zz in (0, 1)}
def y_set(v):
    a_ = np.full(400000, v)
    m_ = G.adherence(D9, a_)
    l_ = G.sbp3(D9, a_, m_)
    return G.sbp6(D9, l_, G.a2_rule(D9, l_), a_)
eff9 = y_set(1) - y_set(0)
c9 = (A1z9[1] == 1) & (A1z9[0] == 0)
al9 = (A1z9[1] == 1) & (A1z9[0] == 1)
nv9 = (A1z9[1] == 0) & (A1z9[0] == 0)
print("⟦400,000 adults: motivation mean overall; always-takers; compliers; never-takers:|400.000 adultos: média da motivação no total; sempre-tratados; cumpridores; nunca-tratados:⟧", round(D9["u"].mean(), 2), round(D9["u"][al9].mean(), 2), round(D9["u"][c9].mean(), 2), round(D9["u"][nv9].mean(), 2))
print("⟦400,000 adults: effect of the program in always-takers; compliers; never-takers:|400.000 adultos: efeito do programa em sempre-tratados; cumpridores; nunca-tratados:⟧", round(eff9[al9].mean(), 2), round(eff9[c9].mean(), 2), round(eff9[nv9].mean(), 2))
''')
C["s5"] = R('''
# 1. ⟦Weak instruments: 500 trials at each strength of the reminder (this cell takes about a minute)|Instrumentos fracos: 500 ensaios em cada força do lembrete (esta célula leva cerca de um minuto)⟧
for a1z in [1.5, 0.6, 0.3, 0.15, 0.08]:
    Pm = dict(G.P)
    Pm["a1_z"] = a1z
    ests = []
    Fs = []
    cover = []
    ols_ = []
    for r in range(500):
        rng = np.random.default_rng(5000 + r)
        D = G.draw(rng, n)
        a1 = G.a1_natural(D, Pm)
        m = G.adherence(D, a1, Pm)
        l3 = G.sbp3(D, a1, m, Pm)
        a2 = G.a2_rule(D, l3, Pm)
        yy = G.sbp6(D, l3, a2, a1, Pm)
        Wm = np.column_stack([D["age"], D["male"], D["bmi"], D["l0"]])
        bb, ss, FF, pp = tsls(yy, a1.astype(float), D["z"].astype(float), Wm)
        ests.append(bb)
        Fs.append(FF)
        cover.append(abs(bb - truth["late_program"]) <= 1.96 * ss)
        Xo = np.column_stack([np.ones(n), a1, D["age"], D["male"], D["bmi"], D["l0"]])
        ols_.append(np.linalg.lstsq(Xo, yy, rcond=None)[0][1])
    ests = np.array(ests)
    print("⟦first-stage coefficient setting; median F; median estimate; middle half; coverage; share beyond 50; median ordinary regression estimate:|configuração do primeiro estágio; F mediano; estimativa mediana; metade central; cobertura; proporção além de 50; estimativa mediana da regressão comum:⟧", a1z, round(np.median(Fs), 1), round(np.median(ests), 2), np.round(np.percentile(ests, [25, 75]), 2).tolist(), round(np.mean(cover), 3), round(np.mean(np.abs(ests) > 50), 3), round(np.median(ols_), 2))

# 2. ⟦A direct effect of the reminder on the outcome (exclusion restriction violated), 400,000 adults|Um efeito direto do lembrete sobre o desfecho (restrição de exclusão violada), 400.000 adultos⟧
w0 = None
for zy in [0.0, -1.0, -2.0]:
    Pm = dict(G.P)
    Pm["z_y"] = zy
    rng = np.random.default_rng(77)
    D = G.draw(rng, 400000)
    a1 = G.a1_natural(D, Pm)
    m = G.adherence(D, a1, Pm)
    l3 = G.sbp3(D, a1, m, Pm)
    a2 = G.a2_rule(D, l3, Pm)
    yy = G.sbp6(D, l3, a2, a1, Pm)
    w_ = (yy[D["z"] == 1].mean() - yy[D["z"] == 0].mean()) / (a1[D["z"] == 1].mean() - a1[D["z"] == 0].mean())
    fs_ = a1[D["z"] == 1].mean() - a1[D["z"] == 0].mean()
    w0 = w_ if w0 is None else w0
    print("⟦direct effect; Wald estimate; shift from the zero-direct-effect run; predicted shift (direct effect / first stage of this file):|efeito direto; estimativa de Wald; deslocamento em relação à execução sem efeito direto; deslocamento previsto (efeito direto / primeiro estágio deste arquivo):⟧", zy, round(w_, 2), round(w_ - w0, 2), round(zy / fs_, 2), round(fs_, 4))
''')
C["s6"] = R('''
# 1. ⟦Product of coefficients: indirect and direct effects through adherence|Produto de coeficientes: efeitos indireto e direto pela adesão⟧
ma = sm.OLS(d["adherence"], sm.add_constant(d[["program"] + COVS])).fit()
mb = sm.OLS(d["sbp6"], sm.add_constant(d[["program", "adherence"] + COVS])).fit()
a_ = ma.params["program"]
b_ = mb.params["adherence"]
print("⟦a; b; indirect effect a*b; direct effect; total:|a; b; efeito indireto a*b; efeito direto; total:⟧", round(a_, 2), round(b_, 3), round(a_ * b_, 2), round(mb.params["program"], 2), round(mb.params["program"] + a_ * b_, 2))
rng = np.random.default_rng(3)
bs = []
for r in range(1000):
    s = d.sample(n, replace=True, random_state=int(rng.integers(1e9)))
    aa = sm.OLS(s["adherence"], sm.add_constant(s[["program"] + COVS])).fit().params["program"]
    bb = sm.OLS(s["sbp6"], sm.add_constant(s[["program", "adherence"] + COVS])).fit().params
    bs.append((aa * bb["adherence"], bb["program"]))
bs = np.array(bs)
print("⟦bootstrap intervals: indirect; direct:|intervalos de bootstrap: indireto; direto:⟧", np.round(np.percentile(bs[:, 0], [2.5, 97.5]), 2).tolist(), np.round(np.percentile(bs[:, 1], [2.5, 97.5]), 2).tolist())
print("⟦by construction: indirect; direct; total; share through adherence:|por construção: indireto; direto; total; parcela pela adesão:⟧", round(truth["nie"], 2), round(truth["nde"], 2), round(truth["total_effect_program"], 2), round(truth["nie"] / truth["total_effect_program"], 2))
print("⟦share of the total effect attributed to adherence by the product method (%):|parcela do efeito total atribuída à adesão pelo método do produto (%):⟧", round(100 * a_ * b_ / (a_ * b_ + mb.params["program"]), 1))

# 2. ⟦The same with the motivation recorded (400,000 adults generated by the same program)|O mesmo com a motivação registrada (400.000 adultos gerados pelo mesmo programa)⟧
Dm = G.draw(np.random.default_rng(88), 400000)
a1 = G.a1_natural(Dm)
m = G.adherence(Dm, a1)
l3 = G.sbp3(Dm, a1, m)
a2 = G.a2_rule(Dm, l3)
yy = G.sbp6(Dm, l3, a2, a1)
df2 = pd.DataFrame({"y": yy, "a": a1, "m": m, "u": Dm["u"], "age": Dm["age"], "male": Dm["male"], "bmi": Dm["bmi"], "l0": Dm["l0"]})
aU = sm.OLS(df2["m"], sm.add_constant(df2[["a", "u", "age", "male", "bmi", "l0"]])).fit().params["a"]
bU = sm.OLS(df2["y"], sm.add_constant(df2[["a", "m", "u", "age", "male", "bmi", "l0"]])).fit().params
print("⟦with the motivation adjusted: a; b; indirect; direct:|com a motivação ajustada: a; b; indireto; direto:⟧", round(aU, 2), round(bU["m"], 3), round(aU * bU["m"], 2), round(bU["a"], 2))
''')
C["s7"] = R('''
# 1. ⟦Regression with and without the 3-month SBP|Regressão com e sem a PAS dos 3 meses⟧
m_no = sm.OLS(d["sbp6"], sm.add_constant(d[["reminder", "intensified"] + COVS])).fit(cov_type="HC1")
m_l3 = sm.OLS(d["sbp6"], sm.add_constant(d[["reminder", "intensified", "sbp3"] + COVS])).fit(cov_type="HC1")
ci = m_l3.conf_int()
print("⟦without the 3-month SBP: reminder; intensification:|sem a PAS dos 3 meses: lembrete; intensificação:⟧", round(m_no.params["reminder"], 2), round(m_no.params["intensified"], 2))
print("⟦with the 3-month SBP: reminder and interval; intensification and interval; coefficient of the 3-month SBP:|com a PAS dos 3 meses: lembrete e intervalo; intensificação e intervalo; coeficiente da PAS dos 3 meses:⟧", round(m_l3.params["reminder"], 2), np.round(ci.loc["reminder"].values, 2).tolist(), round(m_l3.params["intensified"], 2), np.round(ci.loc["intensified"].values, 2).tolist(), round(m_l3.params["sbp3"], 3))

# 2. ⟦Stabilized inverse-probability weights for the intensification and the weighted regression|Pesos estabilizados pelo inverso da probabilidade para a intensificação e a regressão ponderada⟧
Xden = sm.add_constant(d[["reminder", "sbp3"] + COVS])
den = sm.Logit(d["intensified"], Xden).fit(disp=0)
pden = den.predict(Xden)
num = sm.Logit(d["intensified"], sm.add_constant(d[["reminder"]])).fit(disp=0)
pnum = num.predict(sm.add_constant(d[["reminder"]]))
sw = np.where(d["intensified"] == 1, pnum / pden, (1 - pnum) / (1 - pden))
print("⟦odds ratio per 10 mmHg of the 3-month SBP; weights: mean, sd, min, max; effective sample size:|razão de chances por 10 mmHg da PAS dos 3 meses; pesos: média, dp, mín, máx; tamanho efetivo da amostra:⟧", round(np.exp(10 * den.params["sbp3"]), 2), round(sw.mean(), 3), round(sw.std(), 3), round(sw.min(), 3), round(sw.max(), 3), round(sw.sum() ** 2 / (sw ** 2).sum()))
msm = sm.WLS(d["sbp6"], sm.add_constant(d[["reminder", "intensified"]]), weights=sw).fit(cov_type="HC1")
ci = msm.conf_int()
print("⟦weighted regression: reminder and interval; intensification and interval:|regressão ponderada: lembrete e intervalo; intensificação e intervalo:⟧", round(msm.params["reminder"], 2), np.round(ci.loc["reminder"].values, 2).tolist(), round(msm.params["intensified"], 2), np.round(ci.loc["intensified"].values, 2).tolist())

# 3. ⟦Bootstrap that re-estimates the weights (500 resamples)|Bootstrap que reestima os pesos (500 reamostragens)⟧
rng = np.random.default_rng(11)
bsm = []
for r in range(500):
    s = d.sample(n, replace=True, random_state=int(rng.integers(1e9)))
    Xs = sm.add_constant(s[["reminder", "sbp3"] + COVS])
    pd_ = sm.Logit(s["intensified"], Xs).fit(disp=0).predict(Xs)
    Xn = sm.add_constant(s[["reminder"]])
    pn_ = sm.Logit(s["intensified"], Xn).fit(disp=0).predict(Xn)
    w_ = np.where(s["intensified"] == 1, pn_ / pd_, (1 - pn_) / (1 - pd_))
    mm_ = sm.WLS(s["sbp6"], sm.add_constant(s[["reminder", "intensified"]]), weights=w_).fit()
    bsm.append((mm_.params["reminder"], mm_.params["intensified"]))
bsm = np.array(bsm)
print("⟦bootstrap intervals: reminder; intensification:|intervalos de bootstrap: lembrete; intensificação:⟧", np.round(np.percentile(bsm[:, 0], [2.5, 97.5]), 2).tolist(), np.round(np.percentile(bsm[:, 1], [2.5, 97.5]), 2).tolist())

# 4. ⟦Parametric g-formula: a model for the 3-month SBP and a model for the 6-month SBP|Fórmula g paramétrica: um modelo para a PAS dos 3 meses e um para a PAS dos 6 meses⟧
ml3 = sm.OLS(d["sbp3"], sm.add_constant(d[["reminder"] + COVS])).fit()
Xy = sm.add_constant(d[["reminder", "sbp3", "intensified"] + COVS])
my = sm.OLS(d["sbp6"], Xy).fit()
g = {}
for zz in [0, 1]:
    for aa in [0, 1]:
        dd2 = d.copy()
        dd2["reminder"] = zz
        l3hat = ml3.predict(sm.add_constant(dd2[["reminder"] + COVS], has_constant="add"))
        X_ = pd.DataFrame({"const": 1.0, "reminder": zz, "sbp3": l3hat.values, "intensified": aa})
        for c in COVS:
            X_[c] = dd2[c].values
        g[(zz, aa)] = float(my.predict(X_[list(Xy.columns)]).mean())
print("⟦expected 6-month SBP for (reminder, intensification) = (0,0), (0,1), (1,0), (1,1):|PAS esperada aos 6 meses para (lembrete, intensificação) = (0,0), (0,1), (1,0), (1,1):⟧", [round(g[k], 2) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]])
print("⟦reminder with intensification fixed at 0; intensification; joint; by construction:|lembrete com intensificação fixa em 0; intensificação; conjunto; por construção:⟧", round(g[(1, 0)] - g[(0, 0)], 2), round(g[(0, 1)] - g[(0, 0)], 2), round(g[(1, 1)] - g[(0, 0)], 2), round(truth["effect_z_a2fixed"], 2), round(truth["effect_a2_z0"], 2), round(truth["joint_z1a21_vs_z0a20"], 2))
''')
C["s8"] = R('''
# 1. ⟦Quantities the report should state|Quantidades que o relato deve informar⟧
print("⟦first-stage F; weights: mean, range, effective sample size:|F do primeiro estágio; pesos: média, faixa, tamanho efetivo da amostra:⟧", round(F, 1), round(sw.mean(), 2), [round(float(sw.min()), 2), round(float(sw.max()), 2)], round(sw.sum() ** 2 / (sw ** 2).sum()))
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Counts and balance", "Contagens e equilíbrio", '''
# 1. ⟦Counts, attendance by reminder, balance (cell of Section 17.1)|Contagens, comparecimento por lembrete, equilíbrio (célula da Seção 17.1)⟧
print(d.groupby(["reminder", "program"]).size().to_dict(), d.groupby("reminder")["program"].mean().round(3).to_dict())
print(d.groupby("reminder")[COVS].mean().round(2).to_string())
''')
ex(2, "Crude and adjusted comparison", "Comparação bruta e ajustada", '''
# 1. ⟦Estimates (cell of Section 17.2)|Estimativas (célula da Seção 17.2)⟧
print(round(crude, 2), round(m1.params["program"], 2), d.groupby("program")["sbp0"].mean().round(2).tolist())
''')
ex(3, "Intention to treat and first stage", "Intenção de tratar e primeiro estágio", '''
# 1. ⟦Estimates (cell of Section 17.3)|Estimativas (célula da Seção 17.3)⟧
print(round(itt0, 2), round(mi.params["reminder"], 2), round(fs0, 3))
''')
ex(4, "Wald estimator", "Estimador de Wald", '''
# 1. ⟦Wald estimate and bootstrap interval (cell of Section 17.4)|Estimativa de Wald e intervalo de bootstrap (célula da Seção 17.4)⟧
print(round(itt0 / fs0, 2), np.round(np.percentile(bs_wald, [2.5, 97.5]), 2).tolist())
''')
ex(5, "Two-stage least squares", "Mínimos quadrados em dois estágios", '''
# 1. ⟦Estimates (cell of Section 17.4)|Estimativas (célula da Seção 17.4)⟧
print(round(b, 2), round(se, 2), round(F, 1), round(b0, 2), round(se0, 2))
Xw = np.column_stack([np.ones(n), d[COVS].to_numpy()])
xh = np.column_stack([Xw, z]) @ np.linalg.lstsq(np.column_stack([Xw, z]), x, rcond=None)[0]
print("⟦standard error of an ordinary second stage (wrong):|erro padrão de um segundo estágio comum (errado):⟧", round(sm.OLS(y, np.column_stack([Xw, xh])).fit().bse[-1], 2))
''')
ex(6, "Compliers", "Cumpridores", '''
# 1. ⟦Proportion of compliers (cell of Section 17.4)|Proporção de cumpridores (célula da Seção 17.4)⟧
print(round(fs0, 3), round(truth["complier_share"], 3), round(b, 2), round(truth["late_program"], 2))
''')
ex(7, "Weak instruments", "Instrumentos fracos", '''
# 1. ⟦See the lines printed in the cell of Section 17.5|Veja as linhas impressas na célula da Seção 17.5⟧
print("⟦the five lines of the cell of Section 17.5|as cinco linhas da célula da Seção 17.5⟧")
''')
ex(8, "Violated exclusion", "Exclusão violada", '''
# 1. ⟦See the lines printed in the cell of Section 17.5|Veja as linhas impressas na célula da Seção 17.5⟧
print("⟦the three lines of the second part of the cell of Section 17.5|as três linhas da segunda parte da célula da Seção 17.5⟧")
''')
ex(9, "Product of coefficients", "Produto de coeficientes", '''
# 1. ⟦Estimates (cell of Section 17.6)|Estimativas (célula da Seção 17.6)⟧
print(round(a_, 2), round(b_, 3), round(a_ * b_, 2), round(mb.params["program"], 2), np.round(np.percentile(bs[:, 0], [2.5, 97.5]), 2).tolist(), np.round(np.percentile(bs[:, 1], [2.5, 97.5]), 2).tolist())
''')
ex(10, "With the motivation recorded", "Com a motivação registrada", '''
# 1. ⟦Estimates (cell of Section 17.6)|Estimativas (célula da Seção 17.6)⟧
print(round(aU, 2), round(bU["m"], 3), round(aU * bU["m"], 2), round(bU["a"], 2))
''')
ex(11, "Regression with and without the 3-month SBP", "Regressão com e sem a PAS dos 3 meses", '''
# 1. ⟦Coefficients (cell of Section 17.7)|Coeficientes (célula da Seção 17.7)⟧
print(round(m_no.params["reminder"], 2), round(m_no.params["intensified"], 2), round(m_l3.params["reminder"], 2), round(m_l3.params["intensified"], 2), round(m_l3.params["sbp3"], 3))
''')
ex(12, "Stabilized weights", "Pesos estabilizados", '''
# 1. ⟦Weights (cell of Section 17.7)|Pesos (célula da Seção 17.7)⟧
print(round(np.exp(10 * den.params["sbp3"]), 2), round(sw.mean(), 3), round(sw.std(), 3), round(sw.min(), 3), round(sw.max(), 3), round(sw.sum() ** 2 / (sw ** 2).sum()))
''')
ex(13, "Weighted regression", "Regressão ponderada", '''
# 1. ⟦Estimates and intervals (cell of Section 17.7)|Estimativas e intervalos (célula da Seção 17.7)⟧
print(round(msm.params["reminder"], 2), round(msm.params["intensified"], 2), np.round(np.percentile(bsm[:, 0], [2.5, 97.5]), 2).tolist(), np.round(np.percentile(bsm[:, 1], [2.5, 97.5]), 2).tolist())
''')
ex(14, "Parametric g-formula", "Fórmula g paramétrica", '''
# 1. ⟦Effects (cell of Section 17.7)|Efeitos (célula da Seção 17.7)⟧
print([round(g[k], 2) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]], round(g[(1, 0)] - g[(0, 0)], 2), round(g[(0, 1)] - g[(0, 0)], 2), round(g[(1, 1)] - g[(0, 0)], 2))
''')

SECTIONS = [
    ("17.1", "Introduction", "Introdução", "The health plan asks seven questions; the data are read below.", "O plano de saúde faz sete perguntas; os dados são lidos abaixo.", "load"),
    ("17.2", "Comparing attenders with non-attenders", "Comparando quem compareceu com quem não compareceu", "Can attenders be compared with non-attenders?", "Quem compareceu pode ser comparado com quem não compareceu?", "s2"),
    ("17.3", "What the randomized reminder shows", "O que o lembrete randomizado mostra", "What is the intention-to-treat effect?", "Qual é o efeito de intenção de tratar?", "s3"),
    ("17.4", "Instrumental variables", "Variáveis instrumentais", "What is the effect of the program among compliers?", "Qual é o efeito do programa entre os cumpridores?", "s4"),
    ("17.5", "Weak instruments and a violated exclusion restriction", "Instrumentos fracos e uma restrição de exclusão violada", "Is the instrument strong and valid enough?", "O instrumento é forte e válido o bastante?", "s5"),
    ("17.6", "Mediation", "Mediação", "How much passes through adherence?", "Quanto passa pela adesão?", "s6"),
    ("17.7", "Treatment that changes over time", "Tratamento que muda ao longo do tempo", "Did the intensification help?", "A intensificação ajudou?", "s7"),
    ("17.8", "Reporting", "Relato", "What must the report state?", "O que o relato deve informar?", "s8"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch17" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        part_a.append(("code", C[key]))
    exs = []
    for n_ in range(1, 15):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
