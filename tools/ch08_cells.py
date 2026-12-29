"""All code cells of the Chapter 8 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; the partial likelihood, the Breslow baseline, the Aalen-Johansen estimate and the subsets are written out in loops.
The case: time to the first catheter-related bloodstream infection in 600 central venous catheters in children."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 8 · The Cox Proportional-Hazards Model: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the time to the first catheter-related bloodstream infection in 600 central venous catheters, through the hospital's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/catheters.csv`: 600 rows, one per catheter, and nine columns: `patient_id`, `age`, `male`, `pn` (parenteral nutrition), `tunneled`, `neutropenia`, `lock_start` (day an antibiotic lock was started, 0 if none), `time_days` and `status` (0 censored, 1 infection, 2 removal or death).

**Methods.** The Cox model is fitted with `statsmodels`; the partial likelihood, the Breslow baseline, the Schoenfeld test, the Aalen-Johansen estimate, the split of follow-up and the subsets are written out in loops. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 8 · O Modelo de Riscos Proporcionais de Cox: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, o tempo até a primeira infecção de corrente sanguínea relacionada ao cateter em 600 cateteres venosos centrais, pelas perguntas do hospital. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/catheters.csv`: 600 linhas, uma por cateter, e nove colunas: `patient_id`, `age`, `male`, `pn` (nutrição parenteral), `tunneled`, `neutropenia`, `lock_start` (dia em que uma trava de antibiótico foi iniciada, 0 se nenhuma), `time_days` e `status` (0 censurado, 1 infecção, 2 retirada ou óbito).

**Métodos.** O modelo de Cox é ajustado com o `statsmodels`; a verossimilhança parcial, o basal de Breslow, o teste de Schoenfeld, a estimativa de Aalen-Johansen, a divisão do seguimento e os subconjuntos são escritos em laços. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 10, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any catheter practice.|Dados sintéticos (semente 10, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de prática alguma de cateteres.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the file: one row is one catheter|Leia o arquivo: uma linha é um cateter⟧
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats, optimize

d = pd.read_csv("data/catheters.csv")
d["inf"] = (d["status"] == 1).astype(int)
d["rem"] = (d["status"] == 2).astype(int)
d["age5"] = (d["age"] - 6) / 5
d["lock_ever"] = (d["lock_start"] > 0).astype(int)
X = ["age5", "pn", "tunneled", "neutropenia"]
T = d["time_days"].to_numpy()
n = len(d)

# 2. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Catheters:|Cateteres:⟧", n, "; status:", d["status"].value_counts().sort_index().to_dict())
print("⟦catheter-days:|cateteres-dia:⟧", int(T.sum()), "; ⟦infections per 1,000 catheter-days:|infecções por 1.000 cateteres-dia:⟧", round(1000 * d["inf"].sum() / T.sum(), 2), "; ⟦removals or deaths:|retiradas ou óbitos:⟧", round(1000 * d["rem"].sum() / T.sum(), 2))
print("⟦age mean, sd, range:|idade média, dp, faixa:⟧", round(d["age"].mean(), 1), round(d["age"].std(), 1), d["age"].min(), d["age"].max(), "; ⟦under 2:|menores de 2:⟧", int((d["age"] < 2).sum()))
print("pn", int(d["pn"].sum()), "; tunneled", int(d["tunneled"].sum()), "; neutropenia", int(d["neutropenia"].sum()), "; ⟦lock received:|trava recebida:⟧", int(d["lock_ever"].sum()), "; ⟦median start day:|dia mediano de início:⟧", d[d["lock_ever"] == 1]["lock_start"].median())
''')
C["s2"] = R('''
# 1. ⟦Partial likelihood of the model with only the tunneled catheter, Newton's method from zero|Verossimilhança parcial do modelo só com o cateter tunelizado, método de Newton a partir de zero⟧
x = d["tunneled"].to_numpy().astype(float)
ev = d["inf"].to_numpy()
times_inf = np.unique(T[ev == 1])
b = 0.0
for it in range(5):
    loglik = 0.0
    score = 0.0
    info = 0.0
    for t in times_inf:
        at_risk = T >= t
        w = np.exp(b * x[at_risk])
        s0 = w.sum()
        s1 = (w * x[at_risk]).sum()
        s2 = (w * x[at_risk] ** 2).sum()
        died = (T == t) & (ev == 1)
        dj = died.sum()
        loglik = loglik + b * x[died].sum() - dj * np.log(s0)
        score = score + x[died].sum() - dj * s1 / s0
        info = info + dj * (s2 / s0 - (s1 / s0) ** 2)
    print("⟦iteration|iteração⟧", it, ": b =", round(b, 5), ", ⟦log partial likelihood|log-verossimilhança parcial⟧ =", round(loglik, 3), ", ⟦score|escore⟧ =", round(score, 3), ", ⟦information|informação⟧ =", round(info, 3))
    b = b + score / info
newton_b = b
newton_info = info

# 2. ⟦Check against the software|Confira com o programa⟧
fit1 = sm.PHReg(d["time_days"], d[["tunneled"]], status=d["inf"], ties="breslow").fit()
print("statsmodels: b =", round(fit1.params[0], 5), ", se =", round(fit1.bse[0], 5), "; ⟦own se:|erro padrão próprio:⟧", round(1 / np.sqrt(info), 5))
''')
C["s3"] = R('''
# 1. ⟦The Cox model with four covariates (Efron ties)|O modelo de Cox com quatro covariáveis (empates de Efron)⟧
fit = sm.PHReg(d["time_days"], d[X], status=d["inf"], ties="efron").fit()
ci = fit.conf_int()
for i in range(4):
    print(X[i], ": b =", round(fit.params[i], 3), ", HR =", round(np.exp(fit.params[i]), 3), "(", round(np.exp(ci[i, 0]), 3), ",", round(np.exp(ci[i, 1]), 3), ") , p =", "%.2g" % fit.pvalues[i])
null_ll = fit.model.loglike(np.zeros(4))
print("⟦log partial likelihood:|log-verossimilhança parcial:⟧", round(fit.llf, 3), ", ⟦null:|nula:⟧", round(null_ll, 3), ", ⟦LR statistic:|estatística da razão de verossimilhanças:⟧", round(2 * (fit.llf - null_ll), 2), ", p =", stats.chi2.sf(2 * (fit.llf - null_ll), 4))

# 2. ⟦Ties: Efron against Breslow, distinct event times|Empates: Efron contra Breslow, tempos distintos de evento⟧
fit_b = sm.PHReg(d["time_days"], d[X], status=d["inf"], ties="breslow").fit()
print("Efron", np.round(np.exp(fit.params), 3), "Breslow", np.round(np.exp(fit_b.params), 3), "; ⟦distinct infection days:|dias distintos de infecção:⟧", d[d["inf"] == 1]["time_days"].nunique(), "⟦of|de⟧", int(d["inf"].sum()))

# 3. ⟦Harrell concordance|Concordância de Harrell⟧
lp = d[X].to_numpy() @ fit.params
conc = 0.0
pairs = 0
for i in np.where(d["inf"].to_numpy() == 1)[0]:
    later = T > T[i]
    conc = conc + ((lp[i] > lp[later]) + 0.5 * (lp[i] == lp[later])).sum()
    pairs = pairs + later.sum()
print("C =", round(conc / pairs, 3))

# 4. ⟦Breslow baseline and the probability of being infection-free for four profiles|Basal de Breslow e a probabilidade de estar sem infecção em quatro perfis⟧
infection_days = np.unique(T[d["inf"].to_numpy() == 1])
weights_b = np.exp(d[X].to_numpy() @ fit_b.params)
H0_all = []
for u in infection_days:
    H0_all.append(((T == u) & (d["inf"].to_numpy() == 1)).sum() / weights_b[T >= u].sum())
H0_all = np.cumsum(H0_all)
profiles = {"6y, no PN, non-tunneled": [0, 0, 0, 0], "6y, no PN, tunneled": [0, 0, 1, 0], "6y, PN, tunneled": [0, 1, 1, 0], "6y, PN, neutropenia, non-tunneled": [0, 1, 0, 1]}
for label in profiles:
    risk = np.exp(np.array(profiles[label]) @ fit_b.params)
    probs = []
    for day in [90, 180, 365]:
        H0 = H0_all[infection_days <= day][-1]
        probs.append(round(float(np.exp(-H0 * risk)), 3))
    print(label, probs)

# 5. ⟦Linearity of age: square and four age groups|Linearidade da idade: quadrado e quatro faixas⟧
d["age_sq"] = d["age5"] ** 2
fit_sq = sm.PHReg(d["time_days"], d[X + ["age_sq"]], status=d["inf"], ties="efron").fit()
print("age^2:", round(fit_sq.params[-1], 3), round(fit_sq.bse[-1], 3), ", LR =", round(2 * (fit_sq.llf - fit.llf), 2), ", p =", round(stats.chi2.sf(2 * (fit_sq.llf - fit.llf), 1), 3))
d["age_group"] = pd.cut(d["age"], [0, 2, 6, 12, 18], right=False, labels=["<2", "2-5", "6-11", "12-17"])
dummies = pd.get_dummies(d["age_group"], prefix="a", dtype=float).drop(columns=["a_<2"])
fit_g = sm.PHReg(d["time_days"], pd.concat([dummies, d[["pn", "tunneled", "neutropenia"]]], axis=1), status=d["inf"], ties="efron").fit()
print("⟦age groups against under 2, HR:|faixas etárias contra menores de 2, HR:⟧", np.round(np.exp(fit_g.params[:3]), 3))

# 6. ⟦Logistic regression instead of Cox: complete follow-up only|Regressão logística em vez de Cox: só seguimento completo⟧
complete = d[(d["time_days"] >= 365) | (d["inf"] == 1)].copy()
complete["y"] = ((complete["inf"] == 1) & (complete["time_days"] <= 365)).astype(int)
logit = sm.GLM(complete["y"], sm.add_constant(complete[X]), family=sm.families.Binomial()).fit()
print("n =", len(complete), ", ⟦infections:|infecções:⟧", int(complete["y"].sum()), ", OR:", np.round(np.exp(logit.params[X]), 3).to_dict())

# 7. ⟦Nested comparisons by the partial likelihood|Comparações aninhadas pela verossimilhança parcial⟧
ll_base = sm.PHReg(d["time_days"], d[["pn", "tunneled"]], status=d["inf"], ties="efron").fit().llf
for label, cols in [("+age", ["pn", "tunneled", "age5"]), ("+neutropenia", ["pn", "tunneled", "neutropenia"]), ("+age+neutropenia", X), ("+age+neutropenia+male", X + ["male"])]:
    ll_new = sm.PHReg(d["time_days"], d[cols], status=d["inf"], ties="efron").fit().llf
    print(label, ": ⟦log partial likelihood|log-verossimilhança parcial⟧", round(ll_new, 3), ", AIC", round(-2 * ll_new + 2 * len(cols), 2), ", LR vs pn+tunneled", round(2 * (ll_new - ll_base), 2))
''')
C["s4"] = R('''
# 1. ⟦Schoenfeld residuals, scaled, and the Grambsch-Therneau test against log time|Resíduos de Schoenfeld, escalados, e o teste de Grambsch-Therneau contra o log do tempo⟧
Xf = d[X].to_numpy()
beta = fit.params
w_all = np.exp(Xf @ beta)
event_rows = np.where(d["inf"].to_numpy() == 1)[0]
resid = []
event_times = []
for i in event_rows:
    at_risk = T >= T[i]
    xbar = (w_all[at_risk, None] * Xf[at_risk]).sum(axis=0) / w_all[at_risk].sum()
    resid.append(Xf[i] - xbar)
    event_times.append(T[i])
resid = np.array(resid)
event_times = np.array(event_times)
n_events = len(event_times)
cov_b = fit.cov_params()
scaled = n_events * resid @ cov_b + beta
g = np.log(event_times) - np.log(event_times).mean()
for i in range(4):
    stat = (g @ scaled[:, i]) ** 2 / (n_events * cov_b[i, i] * (g @ g))
    print(X[i], ": chi2 =", round(stat, 2), ", p =", round(stats.chi2.sf(stat, 1), 3), ", ⟦slope per unit of log time:|inclinação por unidade de log do tempo:⟧", round((g @ scaled[:, i]) / (g @ g), 3))

# 2. ⟦Split follow-up at day 30 and give neutropenia one coefficient per period|Divida o seguimento no dia 30 e dê à neutropenia um coeficiente por período⟧
rows = []
for r in d.itertuples():
    if r.time_days > 30:
        rows.append((0, 30, 0, r.age5, r.pn, r.tunneled, r.neutropenia, 1))
        rows.append((30, r.time_days, r.inf, r.age5, r.pn, r.tunneled, r.neutropenia, 0))
    else:
        rows.append((0, r.time_days, r.inf, r.age5, r.pn, r.tunneled, r.neutropenia, 1))
split30 = pd.DataFrame(rows, columns=["start", "stop", "event", "age5", "pn", "tunneled", "neutropenia", "early"])
split30["neu_early"] = split30["neutropenia"] * split30["early"]
split30["neu_late"] = split30["neutropenia"] * (1 - split30["early"])
cols_split = ["age5", "pn", "tunneled", "neu_early", "neu_late"]
fit_split = sm.PHReg(split30["stop"], split30[cols_split], status=split30["event"], entry=split30["start"] + 0.5, ties="efron").fit()
ci_s = fit_split.conf_int()
for i in [3, 4]:
    print(cols_split[i], ": HR =", round(np.exp(fit_split.params[i]), 2), "(", round(np.exp(ci_s[i, 0]), 2), ",", round(np.exp(ci_s[i, 1]), 2), ")")
fit_same = sm.PHReg(split30["stop"], split30[["age5", "pn", "tunneled", "neutropenia"]], status=split30["event"], entry=split30["start"] + 0.5, ties="efron").fit()
lr_split = 2 * (fit_split.llf - fit_same.llf)
print("⟦LR for equal effects:|RV para efeitos iguais:⟧", round(lr_split, 2), ", p =", round(stats.chi2.sf(lr_split, 1), 4))
print("⟦infections in the first 30 days:|infecções nos primeiros 30 dias:⟧", int(split30[split30["early"] == 1]["event"].sum()), "; ⟦with neutropenia:|com neutropenia:⟧", int(split30[(split30["early"] == 1) & (split30["neutropenia"] == 1)]["event"].sum()))
for early_flag in [1, 0]:
    for neu in [1, 0]:
        part = split30[(split30["early"] == early_flag) & (split30["neutropenia"] == neu)]
        print("early", early_flag, "neutropenia", neu, ": ⟦rate per 1,000 catheter-days:|taxa por 1.000 cateteres-dia:⟧", round(1000 * part["event"].sum() / (part["stop"] - part["start"]).sum(), 2))
''')
C["s5"] = R('''
# 1. ⟦Stratified Cox model by the type of catheter|Modelo de Cox estratificado pelo tipo de cateter⟧
fit_strat = sm.PHReg(d["time_days"], d[["age5", "pn", "neutropenia"]], status=d["inf"], strata=d["tunneled"], ties="efron").fit()
print("⟦stratified HR (age, pn, neutropenia):|HR estratificadas (idade, pn, neutropenia):⟧", np.round(np.exp(fit_strat.params), 3), ", se:", np.round(fit_strat.bse, 3))
''')
C["s6"] = R('''
# 1. ⟦Exponential and Weibull proportional hazards models by maximum likelihood|Modelos exponencial e de Weibull de riscos proporcionais por máxima verossimilhança⟧
Xm = d[X].to_numpy()
tt = T.astype(float)
dd = d["inf"].to_numpy()

def neg_loglik(par, shape_fixed):
    # par: intercept, [log shape], four coefficients; time is divided by 1000 for stability
    if shape_fixed is None:
        k = np.exp(par[1])
        coefs = par[2:]
    else:
        k = shape_fixed
        coefs = par[1:]
    eta = par[0] + Xm @ coefs
    H = np.exp(eta) * (tt / 1000) ** k
    h = k * tt ** (k - 1) / 1000 ** k * np.exp(eta)
    return -np.sum(dd * np.log(h) - H)

weib = optimize.minimize(neg_loglik, np.r_[-1, 0, np.zeros(4)], args=(None,), method="BFGS")
expo = optimize.minimize(neg_loglik, np.r_[-1, np.zeros(4)], args=(1.0,), method="BFGS")
print("Weibull: ⟦shape|forma⟧", round(np.exp(weib.x[1]), 3), ", ⟦log-likelihood|log-verossimilhança⟧", round(-weib.fun, 2), ", AIC", round(2 * weib.fun + 12, 1), ", HR", np.round(np.exp(weib.x[2:]), 3))
print("⟦exponential:|exponencial:⟧ ⟦log-likelihood|log-verossimilhança⟧", round(-expo.fun, 2), ", AIC", round(2 * expo.fun + 10, 1), "; ⟦LR statistic for shape 1:|estatística RV para forma 1:⟧", round(2 * (expo.fun - weib.fun), 2), ", p =", round(stats.chi2.sf(2 * (expo.fun - weib.fun), 1), 3))
print("Cox HR:", np.round(np.exp(fit.params), 3), "; ⟦time ratios (tunneled, PN):|razões de tempo (tunelizado, PN):⟧", round(float(np.exp(weib.x[2:][2]) ** (-1 / np.exp(weib.x[1]))), 2), round(float(np.exp(weib.x[2:][1]) ** (-1 / np.exp(weib.x[1]))), 2))
''')
C["s7"] = R('''
# 1. ⟦Aalen-Johansen cumulative incidence against 1 - Kaplan-Meier with removals censored|Incidência acumulada de Aalen-Johansen contra 1 - Kaplan-Meier com retiradas censuradas⟧
st = d["status"].to_numpy()
ut = np.unique(T[st > 0])
S_all = 1.0
S_inf = 1.0
cif1 = 0.0
cif2 = 0.0
table = []
for u in ut:
    n_risk = (T >= u).sum()
    d1 = ((T == u) & (st == 1)).sum()
    d2 = ((T == u) & (st == 2)).sum()
    cif1 = cif1 + S_all * d1 / n_risk
    cif2 = cif2 + S_all * d2 / n_risk
    S_all = S_all * (1 - (d1 + d2) / n_risk)
    S_inf = S_inf * (1 - d1 / n_risk)
    table.append((u, 1 - S_inf, cif1, cif2, S_all))
table = pd.DataFrame(table, columns=["t", "one_minus_KM", "CIF_inf", "CIF_rem", "free"])
for day in [90, 180, 365]:
    row = table[table["t"] <= day].iloc[-1]
    print(day, ": 1-KM =", round(row["one_minus_KM"], 3), ", ⟦CIF infection =|CIF infecção =⟧", round(row["CIF_inf"], 3), ", ⟦CIF removal =|CIF retirada =⟧", round(row["CIF_rem"], 3), ", ⟦free =|livre =⟧", round(row["free"], 3), ", ⟦sum =|soma =⟧", round(row["CIF_inf"] + row["CIF_rem"] + row["free"], 3))

# 2. ⟦By type of catheter at 365 days|Por tipo de cateter aos 365 dias⟧
for tun in [0, 1]:
    part = d[d["tunneled"] == tun]
    tp = part["time_days"].to_numpy()
    sp = part["status"].to_numpy()
    S_all = 1.0
    S_inf = 1.0
    c1 = 0.0
    c2 = 0.0
    for u in np.unique(tp[sp > 0]):
        n_risk = (tp >= u).sum()
        d1 = ((tp == u) & (sp == 1)).sum()
        d2 = ((tp == u) & (sp == 2)).sum()
        c1 = c1 + S_all * d1 / n_risk
        c2 = c2 + S_all * d2 / n_risk
        S_all = S_all * (1 - (d1 + d2) / n_risk)
        S_inf = S_inf * (1 - d1 / n_risk)
    print("tunneled", tun, ": CIF =", round(c1, 3), ", 1-KM =", round(1 - S_inf, 3), ", ⟦removal =|retirada =⟧", round(c2, 3))

# 3. ⟦Cause-specific Cox model for removal or death|Modelo de Cox específico de causa para retirada ou óbito⟧
fit_rem = sm.PHReg(d["time_days"], d[X], status=d["rem"], ties="efron").fit()
ci_r = fit_rem.conf_int()
for i in range(4):
    print(X[i], ": HR =", round(np.exp(fit_rem.params[i]), 3), "(", round(np.exp(ci_r[i, 0]), 3), ",", round(np.exp(ci_r[i, 1]), 3), ")")

# 4. ⟦Absolute risk from the two cause-specific models, Breslow baselines|Risco absoluto a partir dos dois modelos específicos de causa, basais de Breslow⟧
fit_inf_b = sm.PHReg(d["time_days"], d[X], status=d["inf"], ties="breslow").fit()
fit_rem_b = sm.PHReg(d["time_days"], d[X], status=d["rem"], ties="breslow").fit()
w1 = np.exp(d[X].to_numpy() @ fit_inf_b.params)
w2 = np.exp(d[X].to_numpy() @ fit_rem_b.params)
dH1 = []
dH2 = []
for u in ut:
    risk_set = T >= u
    dH1.append(((T == u) & (st == 1)).sum() / w1[risk_set].sum())
    dH2.append(((T == u) & (st == 2)).sum() / w2[risk_set].sum())
for label, xprof in [("non-tunneled, no PN", [0, 0, 0, 0]), ("tunneled, no PN", [0, 0, 1, 0]), ("non-tunneled, PN", [0, 1, 0, 0]), ("tunneled, PN", [0, 1, 1, 0])]:
    e1 = np.exp(np.array(xprof) @ fit_inf_b.params)
    e2 = np.exp(np.array(xprof) @ fit_rem_b.params)
    H1 = 0.0
    H2 = 0.0
    c_inf = 0.0
    c_rem = 0.0
    S_now = 1.0
    for j in range(len(ut)):
        if ut[j] > 365:
            break
        c_inf = c_inf + S_now * dH1[j] * e1
        c_rem = c_rem + S_now * dH2[j] * e2
        S_now = S_now * (1 - dH1[j] * e1 - dH2[j] * e2)
        H1 = H1 + dH1[j] * e1
        H2 = H2 + dH2[j] * e2
    print(label, ": 365 ⟦days: CIF infection|dias: CIF infecção⟧", round(c_inf, 3), ", ⟦removal|retirada⟧", round(c_rem, 3), ", 1 - S ⟦infection only|só infecção⟧", round(1 - np.exp(-H1), 3))
''')
C["s8"] = R('''
# 1. ⟦The naive comparison: lock ever received as a fixed covariate|A comparação ingênua: trava alguma vez recebida como covariável fixa⟧
print("⟦infections with a lock:|infecções com trava:⟧", int(d[d["lock_ever"] == 1]["inf"].sum()), "⟦of|de⟧", int(d["lock_ever"].sum()), "; ⟦without:|sem:⟧", int(d[d["lock_ever"] == 0]["inf"].sum()), "⟦of|de⟧", int((d["lock_ever"] == 0).sum()))
print("⟦immortal catheter-days before the lock starts:|cateteres-dia imortais antes do início da trava:⟧", int(d[d["lock_ever"] == 1]["lock_start"].sum()))
fit_naive = sm.PHReg(d["time_days"], d[X + ["lock_ever"]], status=d["inf"], ties="efron").fit()
ci_n = fit_naive.conf_int()
print("⟦naive HR of the lock:|HR ingênua da trava:⟧", round(np.exp(fit_naive.params[-1]), 3), "(", round(np.exp(ci_n[-1, 0]), 3), ",", round(np.exp(ci_n[-1, 1]), 3), ")")

# 2. ⟦The lock as a time-dependent covariate: one row before and one after the start|A trava como covariável dependente do tempo: uma linha antes e outra depois do início⟧
rows = []
for r in d.itertuples():
    if r.lock_start > 0 and r.time_days > r.lock_start:
        rows.append((r.patient_id, 0, r.lock_start, 0, 0, r.age5, r.pn, r.tunneled, r.neutropenia))
        rows.append((r.patient_id, r.lock_start, r.time_days, 1, r.inf, r.age5, r.pn, r.tunneled, r.neutropenia))
    else:
        rows.append((r.patient_id, 0, r.time_days, 0, r.inf, r.age5, r.pn, r.tunneled, r.neutropenia))
long = pd.DataFrame(rows, columns=["id", "start", "stop", "lock", "event", "age5", "pn", "tunneled", "neutropenia"])
fit_td = sm.PHReg(long["stop"], long[X + ["lock"]], status=long["event"], entry=long["start"] + 0.5, ties="efron").fit()
ci_t = fit_td.conf_int()
print("⟦time-dependent HR of the lock:|HR da trava dependente do tempo:⟧", round(np.exp(fit_td.params[-1]), 3), "(", round(np.exp(ci_t[-1, 0]), 3), ",", round(np.exp(ci_t[-1, 1]), 3), ") , p =", round(fit_td.pvalues[-1], 3))
on = long[long["lock"] == 1]
off = long[long["lock"] == 0]
print("⟦on lock:|com trava:⟧", int(on["event"].sum()), "⟦infections in|infecções em⟧", int((on["stop"] - on["start"]).sum()), "⟦catheter-days; off lock:|cateteres-dia; sem trava:⟧", int(off["event"].sum()), "⟦in|em⟧", int((off["stop"] - off["start"]).sum()))

# 3. ⟦Landmark analyses at days 60 and 100|Análises de marco nos dias 60 e 100⟧
for landmark in [60, 100]:
    lm = d[d["time_days"] > landmark].copy()
    lm["lock_by"] = ((lm["lock_start"] > 0) & (lm["lock_start"] <= landmark)).astype(int)
    lm["t_after"] = lm["time_days"] - landmark
    fit_l = sm.PHReg(lm["t_after"], lm[X + ["lock_by"]], status=lm["inf"], ties="efron").fit()
    ci_l = fit_l.conf_int()
    print("⟦landmark day|marco, dia⟧", landmark, ": n =", len(lm), ", ⟦events|eventos⟧", int(lm["inf"].sum()), ", ⟦exposed|expostos⟧", int(lm["lock_by"].sum()), ", HR =", round(np.exp(fit_l.params[-1]), 3), "(", round(np.exp(ci_l[-1, 0]), 3), ",", round(np.exp(ci_l[-1, 1]), 3), ")")
''')
C["s9"] = R('''
# 1. ⟦Events per coefficient|Eventos por coeficiente⟧
print("⟦events:|eventos:⟧", int(d["inf"].sum()), "; ⟦per 5 coefficients:|por 5 coeficientes:⟧", round(d["inf"].sum() / 5, 1), "; ⟦per 12 candidates:|por 12 candidatas:⟧", round(d["inf"].sum() / 12, 1))

# 2. ⟦Subsets of the file: instability of the tunneled coefficient with fewer events|Subconjuntos do arquivo: instabilidade do coeficiente do tunelizado com menos eventos⟧
rng = np.random.default_rng(88)
for size in [100, 200, 400]:
    estimates = []
    n_events_sub = []
    for draw in range(500):
        sub = d.iloc[rng.choice(n, size, replace=False)]
        n_events_sub.append(sub["inf"].sum())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                one_fit = sm.PHReg(sub["time_days"], sub[X], status=sub["inf"], ties="efron").fit()
            estimates.append(one_fit.params[2])
        except Exception:
            pass
    estimates = np.array(estimates)
    print(size, "⟦catheters, mean infections|cateteres, infecções em média⟧", round(np.mean(n_events_sub), 1), ", sd =", round(estimates.std(), 3), ", ⟦middle 95%:|95% centrais:⟧", np.round(np.percentile(estimates, [2.5, 97.5]), 2))

# 3. ⟦Events needed for a binary covariate with half the children in each group|Eventos necessários para uma covariável binária com metade das crianças em cada grupo⟧
for hr in [0.43, 0.62, 0.80]:
    print("HR", hr, ":", int(np.ceil(4 * (1.96 + 0.8416) ** 2 / np.log(hr) ** 2)), "⟦events|eventos⟧")
''')
C["s10"] = R('''
# 1. ⟦The table of the report: model with age, PN, tunneled catheter, neutropenia by period, and the lock as time-dependent|A tabela do relatório: modelo com idade, PN, cateter tunelizado, neutropenia por período e a trava dependente do tempo⟧
rows = []
for r in long.itertuples():
    pieces = [(r.start, min(r.stop, 30), 1), (max(r.start, 30), r.stop, 0)]
    for a, b, flag in pieces:
        if b > a:
            rows.append((a, b, r.event if b == r.stop else 0, r.age5, r.pn, r.tunneled, r.neutropenia * flag, r.neutropenia * (1 - flag), r.lock))
final = pd.DataFrame(rows, columns=["start", "stop", "event", "age5", "pn", "tunneled", "neu_early", "neu_late", "lock"])
cols_final = ["age5", "pn", "tunneled", "neu_early", "neu_late", "lock"]
fit_final = sm.PHReg(final["stop"], final[cols_final], status=final["event"], entry=final["start"] + 0.5, ties="efron").fit()
ci_f = fit_final.conf_int()
for i in range(6):
    print(cols_final[i], ": HR =", round(np.exp(fit_final.params[i]), 2), "(", round(np.exp(ci_f[i, 0]), 2), "to", round(np.exp(ci_f[i, 1]), 2), ")")
''')

EX = {}
def ex(k, en, pt, code): EX[k] = (en, pt, R(code))
ex(1, "Counts and rates", "Contagens e taxas", '''
# 1. ⟦Counts, catheter-days and infection rate by type, nutrition and neutropenia|Contagens, cateteres-dia e taxa de infecção por tipo, nutrição e neutropenia⟧
for col in ["tunneled", "pn", "neutropenia"]:
    for value in [0, 1]:
        part = d[d[col] == value]
        print(col, value, ": n =", len(part), ", ⟦infections|infecções⟧", int(part["inf"].sum()), ", ⟦catheter-days|cateteres-dia⟧", int(part["time_days"].sum()), ", ⟦rate per 1,000:|taxa por 1.000:⟧", round(1000 * part["inf"].sum() / part["time_days"].sum(), 2))
''')
ex(2, "Cumulative incidence and 1 - Kaplan-Meier", "Incidência acumulada e 1 - Kaplan-Meier", '''
# 1. ⟦See the cell of Section 8.7; the three probabilities at 365 days|Veja a célula da Seção 8.7; as três probabilidades aos 365 dias⟧
row = table[table["t"] <= 365].iloc[-1]
print(round(row["CIF_inf"], 3), round(row["CIF_rem"], 3), round(row["free"], 3), round(row["CIF_inf"] + row["CIF_rem"] + row["free"], 3))
''')
ex(3, "Cox model, ties and concordance", "Modelo de Cox, empates e concordância", '''
# 1. ⟦Hazard ratios with Efron and Breslow ties (cell of Section 8.3)|Razões de riscos com empates de Efron e de Breslow (célula da Seção 8.3)⟧
print(np.round(np.exp(fit.params), 3), np.round(np.exp(fit_b.params), 3), round(fit.llf, 3), round(conc / pairs, 3))
''')
ex(4, "Partial likelihood and Newton", "Verossimilhança parcial e Newton", '''
# 1. ⟦Final estimate and standard error (cell of Section 8.2)|Estimativa final e erro padrão (célula da Seção 8.2)⟧
print(round(newton_b, 5), round(1 / np.sqrt(newton_info), 4))
''')
ex(5, "Baseline and predicted probabilities", "Basal e probabilidades previstas", '''
# 1. ⟦Probabilities of being infection-free for a 6-year-old child with PN, with and without a tunneled catheter|Probabilidades de estar sem infecção para uma criança de 6 anos com PN, com e sem cateter tunelizado⟧
for tun in [0, 1]:
    risk = np.exp(np.array([0, 1, tun, 0]) @ fit_b.params)
    print("tunneled", tun, [round(float(np.exp(-H0_all[infection_days <= day][-1] * risk)), 3) for day in [90, 180, 365]])
''')
ex(6, "Schoenfeld test", "Teste de Schoenfeld", '''
# 1. ⟦Slope of the scaled residual of neutropenia on log time (cell of Section 8.4)|Inclinação do resíduo escalado da neutropenia sobre o log do tempo (célula da Seção 8.4)⟧
print(round((g @ scaled[:, 3]) / (g @ g), 3))
''')
ex(7, "Split at day 30", "Divisão no dia 30", '''
# 1. ⟦Hazard ratios by period and the LR test (cell of Section 8.4)|Razões de riscos por período e o teste RV (célula da Seção 8.4)⟧
print(np.round(np.exp(fit_split.params[3:]), 2), round(lr_split, 2))
''')
ex(8, "Stratified model", "Modelo estratificado", '''
# 1. ⟦Stratified against unstratified hazard ratios|Razões de riscos estratificadas contra não estratificadas⟧
print(np.round(np.exp(fit_strat.params), 3), np.round(np.exp(fit.params[[0, 1, 3]]), 3))
''')
ex(9, "Exponential and Weibull", "Exponencial e Weibull", '''
# 1. ⟦Shape, log-likelihoods and LR statistic (cell of Section 8.6)|Forma, log-verossimilhanças e estatística RV (célula da Seção 8.6)⟧
print(round(np.exp(weib.x[1]), 3), round(-weib.fun, 2), round(-expo.fun, 2), round(2 * (expo.fun - weib.fun), 2))
''')
ex(10, "Cause-specific model for removal", "Modelo específico de causa para retirada", '''
# 1. ⟦Hazard ratios for removal or death and for infection|Razões de riscos para retirada ou óbito e para infecção⟧
print(np.round(np.exp(fit_rem.params), 3), np.round(np.exp(fit.params), 3))
''')
ex(11, "Immortal time and the lock", "Tempo imortal e a trava", '''
# 1. ⟦Naive and time-dependent hazard ratios of the lock (cell of Section 8.8)|Razões de riscos ingênua e dependente do tempo da trava (célula da Seção 8.8)⟧
print(round(np.exp(fit_naive.params[-1]), 3), round(np.exp(fit_td.params[-1]), 3))
''')
ex(12, "Landmark analyses", "Análises de marco", '''
# 1. ⟦See the cell of Section 8.8|Veja a célula da Seção 8.8⟧
print(len(lm), int(lm["lock_by"].sum()), round(np.exp(fit_l.params[-1]), 3))
''')
ex(13, "Linearity of age", "Linearidade da idade", '''
# 1. ⟦Square of age and age groups (cell of Section 8.3)|Quadrado da idade e faixas etárias (célula da Seção 8.3)⟧
print(round(fit_sq.params[-1], 3), np.round(np.exp(fit_g.params[:3]), 3))
''')
ex(14, "Cumulative incidence for four profiles", "Incidência acumulada para quatro perfis", '''
# 1. ⟦See the last cell of Section 8.7|Veja a última célula da Seção 8.7⟧
print(round(c_inf, 3), round(c_rem, 3), round(1 - np.exp(-H1), 3))
''')
ex(15, "Events per coefficient", "Eventos por coeficiente", '''
# 1. ⟦Events per coefficient|Eventos por coeficiente⟧
print(round(d["inf"].sum() / 5, 1), round(d["inf"].sum() / 12, 1))
''')
ex(16, "Logistic regression instead of Cox", "Regressão logística em vez de Cox", '''
# 1. ⟦Odds ratios of the complete-follow-up logistic model (cell of Section 8.3)|Razões de chances do modelo logístico de seguimento completo (célula da Seção 8.3)⟧
print(len(complete), np.round(np.exp(logit.params[X]), 3).to_dict())
''')
ex(17, "Nested models", "Modelos aninhados", '''
# 1. ⟦Sex added to the four-covariate model|Sexo acrescentado ao modelo de quatro covariáveis⟧
fit_male = sm.PHReg(d["time_days"], d[X + ["male"]], status=d["inf"], ties="efron").fit()
print(round(np.exp(fit_male.params[-1]), 3), np.round(np.exp(fit_male.conf_int()[-1]), 3), round(2 * (fit_male.llf - fit.llf), 2))
''')
ex(18, "Subsets of the file", "Subconjuntos do arquivo", '''
# 1. ⟦Standard deviation and middle 95% of the tunneled coefficient (cell of Section 8.9)|Desvio padrão e 95% centrais do coeficiente do tunelizado (célula da Seção 8.9)⟧
print(size, "⟦fits that converged:|ajustes que convergiram:⟧", len(estimates), round(estimates.std(), 3), np.round(np.percentile(estimates, [2.5, 97.5]), 2))
''')

SECTIONS = [
    ("8.1", "Introduction", "Introdução", "The hospital asks eight questions; the data are read below.", "O hospital faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("8.2", "The Cox model and its partial likelihood", "O modelo de Cox e sua verossimilhança parcial", "How is the model estimated without specifying the baseline hazard?", "Como o modelo é estimado sem especificar o risco basal?", "s2"),
    ("8.3", "Fitting and reading the model", "Ajustar e ler o modelo", "How is the hazard of infection related to the characteristics?", "Como o risco de infecção se relaciona às características?", "s3"),
    ("8.4", "Checking proportional hazards", "Verificar riscos proporcionais", "Is the hazard ratio constant over time?", "A razão de riscos é constante no tempo?", "s4"),
    ("8.5", "Time-varying coefficients and stratification", "Coeficientes variáveis no tempo e estratificação", "What does a stratified model give?", "O que dá um modelo estratificado?", "s5"),
    ("8.6", "Parametric models: exponential and Weibull", "Modelos paramétricos: exponencial e de Weibull", "What does a parametric model add?", "O que um modelo paramétrico acrescenta?", "s6"),
    ("8.7", "Competing risks", "Riscos competitivos", "What if the catheter is removed before an infection?", "E se o cateter for retirado antes de uma infecção?", "s7"),
    ("8.8", "Time-dependent exposures and immortal time bias", "Exposições dependentes do tempo e viés do tempo imortal", "Does the antibiotic lock reduce infections?", "A trava de antibiótico reduz as infecções?", "s8"),
    ("8.9", "Events per variable", "Eventos por variável", "How many variables can the model carry?", "Quantas variáveis o modelo pode carregar?", "s9"),
    ("8.10", "Reporting a Cox analysis", "Relatar uma análise de Cox", "What must the report state?", "O que o relatório deve informar?", "s10"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch08" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 19):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
