"""All code cells of the Chapter 6 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings. The only function is the likelihood that scipy needs to maximize (exercise 9 and Section 6.5).
The case: a stroke rehabilitation unit, 900 patients; ordinal, multinomial, Poisson and negative binomial models with statsmodels."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 6 · Ordinal, Multinomial, and Count Regression: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, a stroke rehabilitation unit with 900 patients, through the committee's seven questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/stroke.csv`: 900 rows, one per patient, and twelve columns: `patient_id`, `age`, `male`, `nihss`, `aphasia`, `lives_alone`, `sedative`, `therapy_hours`, `los_days`, `mrs_discharge` (Rankin 0 to 5), `destination` and `falls`.

**Models.** Multinomial and proportional-odds logistic models for the destination and the Rankin score, and Poisson and negative binomial models for the falls, with the days of stay as exposure. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 6 · Regressão Ordinal, Multinomial e de Contagem: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, uma unidade de reabilitação de AVC com 900 pacientes, pelas sete perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/stroke.csv`: 900 linhas, uma por paciente, e doze colunas: `patient_id`, `age`, `male`, `nihss`, `aphasia`, `lives_alone`, `sedative`, `therapy_hours`, `los_days`, `mrs_discharge` (Rankin de 0 a 5), `destination` e `falls`.

**Modelos.** Modelos logísticos multinomial e de chances proporcionais para o destino e o escore de Rankin, e modelos de Poisson e binomial negativo para as quedas, com os dias de internação como exposição. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 8, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any rehabilitation unit.|Dados sintéticos (semente 8, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de qualquer unidade de reabilitação.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the file: one row is one patient|Leia o arquivo: uma linha é um paciente⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.discrete.discrete_model import NegativeBinomial
from scipy import stats

d = pd.read_csv("data/stroke.csv")
d["age10"] = (d["age"] - 70) / 10
d["nih5"] = (d["nihss"] - 8) / 5
d["thr"] = d["therapy_hours"] - 9
n = len(d)
X_ORD = ["age10", "nih5", "aphasia", "lives_alone", "thr", "male"]

# 2. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Patients:|Pacientes:⟧", n, "; ⟦men:|homens:⟧", int(d["male"].sum()), "; ⟦aphasia:|afasia:⟧", int(d["aphasia"].sum()), "; ⟦lives alone:|moram sozinhos:⟧", int(d["lives_alone"].sum()), "; ⟦sedative:|sedativo:⟧", int(d["sedative"].sum()))
for c in ["age", "nihss", "therapy_hours", "los_days"]:
    print(c, ": ⟦mean|média⟧", round(d[c].mean(), 1), ", ⟦standard deviation|desvio padrão⟧", round(d[c].std(), 1), ", ⟦range|faixa⟧", d[c].min(), "-", d[c].max())
print("⟦Rankin scores:|escores de Rankin:⟧", d["mrs_discharge"].value_counts().sort_index().to_dict())
print("⟦destinations:|destinos:⟧", d["destination"].value_counts().to_dict())
print("⟦falls:|quedas:⟧", int(d["falls"].sum()), ", ⟦patient-days:|pacientes-dia:⟧", int(d["los_days"].sum()), ", ⟦rate per 1,000:|taxa por 1.000:⟧", round(1000 * d["falls"].sum() / d["los_days"].sum(), 2), ", ⟦with a fall:|com queda:⟧", int((d["falls"] > 0).sum()))
''')
C["s2"] = R('''
# 1. ⟦Treat the Rankin score as a number: linear regression|Trate o escore de Rankin como número: regressão linear⟧
lm = smf.ols("mrs_discharge ~ " + " + ".join(X_ORD), d).fit()
print("R2 =", round(lm.rsquared, 3), "; ⟦coefficients|coeficientes⟧", lm.params.round(3).to_dict())

# 2. ⟦Dichotomize at 3 or more: logistic regression|Dicotomize em 3 ou mais: regressão logística⟧
d["hi3"] = (d["mrs_discharge"] >= 3).astype(int)
g = smf.glm("hi3 ~ " + " + ".join(X_ORD), d, family=sm.families.Binomial()).fit()
ci = g.conf_int()
print("⟦events:|eventos:⟧", int(d["hi3"].sum()))
for name in ["age10", "nih5"]:
    print(name, ": OR", round(np.exp(g.params[name]), 3), "(", round(np.exp(ci.loc[name, 0]), 3), "-", round(np.exp(ci.loc[name, 1]), 3), "), ⟦standard error|erro padrão⟧", round(g.bse[name], 3))
print(pd.crosstab(d["aphasia"], d["mrs_discharge"]))
''')
C["s3"] = R('''
# 1. ⟦Multinomial logistic regression of the destination (reference: home)|Regressão logística multinomial do destino (referência: casa)⟧
d["dest"] = d["destination"].map({"home": 0, "home_services": 1, "institution": 2})
mn = smf.mnlogit("dest ~ mrs_discharge + age10 + lives_alone", d).fit(disp=False)
print("⟦log-likelihood =|log-verossimilhança =⟧", round(mn.llf, 2), "; AIC =", round(mn.aic, 1), "; LR =", round(2 * (mn.llf - smf.mnlogit("dest ~ 1", d).fit(disp=False).llf), 2))
for j, name in [(0, "home_services"), (1, "institution")]:
    for k in ["mrs_discharge", "age10", "lives_alone"]:
        b = mn.params.loc[k].iloc[j]
        se = mn.bse.loc[k].iloc[j]
        print(name, k, ": OR", round(np.exp(b), 3), "(", round(np.exp(b - 1.96 * se), 3), "-", round(np.exp(b + 1.96 * se), 3), ")")
print("⟦institution vs home with services:|instituição contra casa com serviços:⟧", round(np.exp(mn.params.loc["mrs_discharge"].iloc[1] - mn.params.loc["mrs_discharge"].iloc[0]), 2), round(np.exp(mn.params.loc["lives_alone"].iloc[1] - mn.params.loc["lives_alone"].iloc[0]), 2))

# 2. ⟦Predicted probabilities (age 70)|Probabilidades previstas (70 anos)⟧
for alone in [0, 1]:
    for score in [0, 3, 5]:
        print("⟦lives alone|mora sozinho⟧", alone, ", Rankin", score, mn.predict(pd.DataFrame({"mrs_discharge": [score], "age10": [0.0], "lives_alone": [float(alone)]})).iloc[0].round(3).tolist())

# 3. ⟦The score equations: predicted counts equal observed counts|As equações de escore: contagens previstas iguais às observadas⟧
P = mn.predict(d)
print("⟦predicted, observed:|previstos, observados:⟧", P.sum().round(1).tolist(), d["dest"].value_counts().sort_index().tolist())
print("⟦living with others:|morando com outras pessoas:⟧", P[d["lives_alone"] == 0].sum().round(1).tolist(), "; ⟦alone:|sozinhos:⟧", P[d["lives_alone"] == 1].sum().round(1).tolist())
print("⟦share correct with the most probable destination, institution predicted:|acerto com o destino mais provável, instituição prevista:⟧", round((P.to_numpy().argmax(axis=1) == d["dest"].to_numpy()).mean(), 3), int((P.to_numpy().argmax(axis=1) == 2).sum()))

# 4. ⟦The destination treated as ordered|O destino tratado como ordenado⟧
omd = OrderedModel(d["dest"], d[["mrs_discharge", "age10", "lives_alone"]], distr="logit").fit(method="bfgs", disp=False)
print("⟦ordered model: log-likelihood, AIC|modelo ordenado: log-verossimilhança, AIC⟧", round(omd.llf, 2), round(omd.aic, 1), omd.params.iloc[:3].round(3).to_dict(), "; ⟦multinomial:|multinomial:⟧", round(mn.llf, 2), round(mn.aic, 1))
''')
C["s4"] = R('''
# 1. ⟦Proportional-odds model for the Rankin score (statsmodels: P(y <= k) = F(threshold - x'b))|Modelo de chances proporcionais para o escore de Rankin (statsmodels: P(y <= k) = F(limiar - x'b))⟧
om = OrderedModel(d["mrs_discharge"], d[X_ORD], distr="logit").fit(method="bfgs", disp=False, maxiter=500)
ci = om.conf_int()
for k in X_ORD:
    print(k, ": b", round(om.params[k], 4), ", OR", round(np.exp(om.params[k]), 3), "(", round(np.exp(ci.loc[k, 0]), 3), "-", round(np.exp(ci.loc[k, 1]), 3), ")")
b = om.params[X_ORD].to_numpy()
thresholds = np.cumsum(np.concatenate([[om.params["0/1"]], np.exp(om.params[["1/2", "2/3", "3/4", "4/5"]].to_numpy())]))
counts = np.bincount(d["mrs_discharge"])
null_ll = np.sum(counts * np.log(counts / n))
print("⟦thresholds:|limiares:⟧", thresholds.round(2), "; ⟦log-likelihood:|log-verossimilhança:⟧", round(om.llf, 2), "; LR =", round(2 * (om.llf - null_ll), 2), "; AIC =", round(om.aic, 1))

# 2. ⟦Predicted probabilities of the six scores|Probabilidades previstas dos seis escores⟧
profiles = [[0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 1], [1, 2, 1, 1, 0, 1], [-1, -1, 0, 0, 0, 1]]
for x in profiles:
    cum = 1 / (1 + np.exp(-(thresholds - np.dot(x, b))))
    p = np.diff(np.concatenate([[0], cum, [1]]))
    print(x, p.round(3).tolist(), "P(>=3) =", round(p[3:].sum(), 3))
mean_p3 = 0
for row in d[X_ORD].to_numpy():
    cum = 1 / (1 + np.exp(-(thresholds - np.dot(row, b))))
    mean_p3 = mean_p3 + (1 - cum[2])
print("⟦mean predicted P(>=3), observed:|P(>=3) previsto médio, observado:⟧", round(mean_p3 / n, 3), round(d["hi3"].mean(), 3))
''')
C["s5"] = R('''
# 1. ⟦Five binary logistic regressions, score >= k: the coefficient of each predictor by cut point|Cinco regressões logísticas binárias, escore >= k: o coeficiente de cada preditor por ponto de corte⟧
fits = {}
for k in [1, 2, 3, 4, 5]:
    fits[k] = sm.GLM((d["mrs_discharge"] >= k).astype(int), sm.add_constant(d[X_ORD]), family=sm.families.Binomial()).fit()
    print(k, ": ⟦events|eventos⟧", int((d["mrs_discharge"] >= k).sum()))
for name in ["aphasia", "nih5", "age10"]:
    print(name, "OR:", [round(float(np.exp(fits[k].params[name])), 2) for k in fits], "; ⟦common|comum⟧", round(float(np.exp(om.params[name])), 2))
print("⟦aphasia 95% intervals:|aphasia, intervalos de 95%:⟧", [tuple(np.exp(fits[k].conf_int().loc["aphasia"]).round(2)) for k in fits])

# 2. ⟦Partial proportional odds for aphasia: maximize the likelihood with a cut-point-specific coefficient|Chances proporcionais parciais para a afasia: maximize a verossimilhança com um coeficiente específico por ponto de corte⟧
from scipy.optimize import minimize
others = ["age10", "nih5", "lives_alone", "thr", "male"]
Xo = d[others].to_numpy()
aph = d["aphasia"].to_numpy()
yv = d["mrs_discharge"].to_numpy()

def neg_loglik(par):
    # the only function of the notebook: the likelihood that the optimizer needs
    cum = np.column_stack([1 / (1 + np.exp(-(par[k] - Xo @ par[5:10] - par[10 + k] * aph))) for k in range(5)] + [np.ones(n)])
    p = np.diff(np.column_stack([np.zeros(n), cum]), axis=1)
    if (p <= 0).any():
        return 1e10
    return -np.sum(np.log(p[np.arange(n), yv]))

start = np.concatenate([thresholds, om.params[others].to_numpy(), np.full(5, om.params["aphasia"])])
res = minimize(neg_loglik, start, method="BFGS", options={"maxiter": 2000, "gtol": 1e-6})
res = minimize(neg_loglik, res.x, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-7, "fatol": 1e-9})
res = minimize(neg_loglik, res.x, method="BFGS", options={"maxiter": 2000})
print("⟦log-likelihood, partial and proportional:|log-verossimilhança, parcial e proporcional:⟧", round(-res.fun, 3), round(om.llf, 3), "; LR =", round(2 * (-res.fun - om.llf), 2), ", p =", round(stats.chi2.sf(2 * (-res.fun - om.llf), 4), 4), "; AIC", round(30 + 2 * res.fun, 1), round(om.aic, 1))
print("⟦aphasia odds ratios by cut point:|razões de chances da afasia por ponto de corte:⟧", np.exp(res.x[10:15]).round(2))
for ap in [0, 1]:
    cum = 1 / (1 + np.exp(-(res.x[:5] - np.dot([0, 0, 0, 0, 1], res.x[5:10]) - res.x[10:15] * ap)))
    p = np.diff(np.concatenate([[0], cum, [1]]))
    print("⟦aphasia =|afasia =⟧", ap, p.round(3).tolist(), "P(5) =", round(p[5], 3))
''')
C["s6"] = R('''
# 1. ⟦Overall rate with an exact Poisson interval, and the crude rates by sedative|Taxa geral com intervalo exato de Poisson e as taxas brutas por sedativo⟧
events = d["falls"].sum()
days = d["los_days"].sum()
print("⟦rate per 1,000 patient-days:|taxa por 1.000 pacientes-dia:⟧", round(1000 * events / days, 2), "(", round(1000 * stats.chi2.ppf(0.025, 2 * events) / 2 / days, 2), "-", round(1000 * stats.chi2.ppf(0.975, 2 * (events + 1)) / 2 / days, 2), ")")
for s in [0, 1]:
    g0 = d[d["sedative"] == s]
    print("⟦sedative|sedativo⟧", s, ": ⟦falls|quedas⟧", int(g0["falls"].sum()), ", ⟦days|dias⟧", int(g0["los_days"].sum()), ", ⟦rate|taxa⟧", round(1000 * g0["falls"].sum() / g0["los_days"].sum(), 2), ", ⟦patients|pacientes⟧", len(g0))
g1 = d[d["sedative"] == 1]
g0 = d[d["sedative"] == 0]
rr = (g1["falls"].sum() / g1["los_days"].sum()) / (g0["falls"].sum() / g0["los_days"].sum())
se = np.sqrt(1 / g1["falls"].sum() + 1 / g0["falls"].sum())
print("⟦crude rate ratio:|razão de taxas bruta:⟧", round(rr, 3), "(", round(np.exp(np.log(rr) - 1.96 * se), 3), "-", round(np.exp(np.log(rr) + 1.96 * se), 3), ")")
print("⟦mean stay with and without aphasia:|internação média com e sem afasia:⟧", d.groupby("aphasia")["los_days"].mean().round(1).to_dict(), "; ⟦correlation NIHSS-stay:|correlação NIHSS-internação:⟧", round(np.corrcoef(d["los_days"], d["nih5"])[0, 1], 2))

# 2. ⟦Poisson regression with the logarithm of the days as offset|Regressão de Poisson com o logaritmo dos dias como deslocamento⟧
F = "falls ~ age10 + nih5 + aphasia + sedative + thr"
po = smf.glm(F, d, family=sm.families.Poisson(), offset=np.log(d["los_days"])).fit()
ci = po.conf_int()
for k in po.params.index:
    print(k, ": ⟦rate ratio|razão de taxas⟧", round(np.exp(po.params[k]), 3), "(", round(np.exp(ci.loc[k, 0]), 3), "-", round(np.exp(ci.loc[k, 1]), 3), "), ⟦standard error|erro padrão⟧", round(po.bse[k], 4))
print("⟦sum of fitted, observed:|soma dos ajustados, observado:⟧", round(po.mu.sum(), 2), int(d["falls"].sum()), "; ⟦baseline rate per 1,000 days, with a sedative:|taxa basal por 1.000 dias, com sedativo:⟧", round(1000 * np.exp(po.params["Intercept"]), 1), round(1000 * np.exp(po.params["Intercept"] + po.params["sedative"]), 1))

# 3. ⟦Without the offset, and with the log of the days as a covariate|Sem o deslocamento, e com o log dos dias como covariável⟧
pn = smf.glm(F, d, family=sm.families.Poisson()).fit()
print("⟦no offset, rate ratios NIHSS, sedative, aphasia:|sem deslocamento, razões de taxas NIHSS, sedativo, afasia:⟧", np.exp(pn.params[["nih5", "sedative", "aphasia"]]).round(3).tolist())
pe = smf.glm(F + " + np.log(los_days)", d, family=sm.families.Poisson()).fit()
print("⟦coefficient of log(days):|coeficiente de log(dias):⟧", round(pe.params["np.log(los_days)"], 3), ", ⟦standard error|erro padrão⟧", round(pe.bse["np.log(los_days)"], 3))
''')
C["s7"] = R('''
# 1. ⟦Overdispersion: Pearson statistic, auxiliary regression, robust and quasi-Poisson standard errors|Superdispersão: estatística de Pearson, regressão auxiliar, erros padrão robustos e quase-Poisson⟧
print("Pearson =", round(po.pearson_chi2, 1), "; df =", int(po.df_resid), "; ⟦ratio|razão⟧ =", round(po.pearson_chi2 / po.df_resid, 3), "; ⟦deviance ratio|razão da deviance⟧ =", round(po.deviance / po.df_resid, 3))
aux = ((d["falls"] - po.mu) ** 2 - d["falls"]) / po.mu
ols = sm.OLS(aux, po.mu).fit()
print("⟦auxiliary regression: alpha, se, t|regressão auxiliar: alfa, ep, t⟧", round(ols.params.iloc[0], 3), round(ols.bse.iloc[0], 3), round(ols.tvalues.iloc[0], 2))
rob = smf.glm(F, d, family=sm.families.Poisson(), offset=np.log(d["los_days"])).fit(cov_type="HC0")
qp = smf.glm(F, d, family=sm.families.Poisson(), offset=np.log(d["los_days"])).fit(scale="X2")
for k in po.params.index:
    print(k, ": ⟦usual, robust, quasi-Poisson|usual, robusto, quase-Poisson⟧", round(po.bse[k], 3), round(rob.bse[k], 3), round(qp.bse[k], 3))

# 2. ⟦Negative binomial regression with the offset|Regressão binomial negativa com o deslocamento⟧
nb = NegativeBinomial.from_formula(F, d, offset=np.log(d["los_days"])).fit(disp=False, maxiter=500)
ci = nb.conf_int()
for k in po.params.index:
    print(k, ": ⟦rate ratio|razão de taxas⟧", round(np.exp(nb.params[k]), 3), "(", round(np.exp(ci.loc[k, 0]), 3), "-", round(np.exp(ci.loc[k, 1]), 3), "), ⟦se ratio to Poisson|razão do ep ao de Poisson⟧", round(nb.bse[k] / po.bse[k], 2))
lr = 2 * (nb.llf - po.llf)
print("alpha =", round(nb.params["alpha"], 3), ", se", round(nb.bse["alpha"], 3), "; ⟦log-likelihood NB, Poisson:|log-verossimilhança BN, Poisson:⟧", round(nb.llf, 2), round(po.llf, 2), "; AIC", round(nb.aic, 1), round(po.aic, 1), "; LR =", round(lr, 1), ", p/2 =", 0.5 * stats.chi2.sf(lr, 1))

# 3. ⟦Expected number of patients with 0 to 5 and 6+ falls|Número esperado de pacientes com 0 a 5 e 6+ quedas⟧
mu_nb = np.exp(np.asarray(nb.model.exog @ nb.params[:-1]) + np.log(d["los_days"]))
r = 1 / nb.params["alpha"]
obs = [int((d["falls"] == k).sum()) for k in range(6)] + [int((d["falls"] >= 6).sum())]
pp = [np.sum(stats.poisson.pmf(k, po.mu)) for k in range(6)]
pn_ = [np.sum(stats.nbinom.pmf(k, r, r / (r + mu_nb))) for k in range(6)]
pp.append(n - sum(pp))
pn_.append(n - sum(pn_))
print("⟦observed|observado⟧", obs)
print("Poisson", np.round(pp, 1).tolist())
print("⟦negative binomial|binomial negativa⟧", np.round(pn_, 1).tolist())

# 4. ⟦Gamma-Poisson mixture: mean, variance and zeros against the formulas|Mistura gama-Poisson: média, variância e zeros contra as fórmulas⟧
rng = np.random.default_rng(3)
frailty = rng.gamma(1 / 1.4, 1.4, 2000000)
y = rng.poisson(0.4 * frailty)
print("⟦simulation: mean, variance, zeros|simulação: média, variância, zeros⟧", round(y.mean(), 4), round(y.var(), 4), round((y == 0).mean(), 4), "; ⟦formulas|fórmulas⟧", 0.4 + 1.4 * 0.4 ** 2, round((1 + 1.4 * 0.4) ** (-1 / 1.4), 4))

# 5. ⟦Predicted rates in the negative binomial model|Taxas previstas no modelo binomial negativo⟧
for name, prof in [("NIHSS 8", dict(age10=0, nih5=0, aphasia=0, sedative=0, thr=0)), ("⟦NIHSS 8, sedative|NIHSS 8, sedativo⟧", dict(age10=0, nih5=0, aphasia=0, sedative=1, thr=0)), ("⟦NIHSS 18, sedative, aphasia|NIHSS 18, sedativo, afasia⟧", dict(age10=0, nih5=2, aphasia=1, sedative=1, thr=0))]:
    xb = nb.params["Intercept"] + sum(nb.params[k] * v for k, v in prof.items())
    print(name, ": ⟦rate per 1,000 days|taxa por 1.000 dias⟧", round(1000 * np.exp(xb), 1), ", ⟦expected falls in 26 days|quedas esperadas em 26 dias⟧", round(26 * np.exp(xb), 2))
''')
C["s8"] = R('''
# 1. ⟦The two models of the final table|Os dois modelos da tabela final⟧
NB_X = ["age10", "nih5", "aphasia", "sedative", "thr"]
fmt = lambda m, names: pd.Series(["%.2f (%.3g to %.3g)" % (np.exp(m.params[k]), np.exp(m.conf_int().loc[k, 0]), np.exp(m.conf_int().loc[k, 1])) for k in names], index=names)
table = pd.DataFrame({"OR Rankin (PO)": fmt(om, X_ORD), "RR falls (NB)": fmt(nb, NB_X)}).fillna("")
print(table)
''')

EX = {}
EX[1] = ("Distribution and linear regression", "Distribuição e regressão linear", R('''
# 1. ⟦Scores, patients with 3 or more, scores by aphasia, and the linear regression|Escores, pacientes com 3 ou mais, escores por afasia e a regressão linear⟧
print(d["mrs_discharge"].value_counts().sort_index().to_dict(), int(d["hi3"].sum()))
print(pd.crosstab(d["aphasia"], d["mrs_discharge"]))
print(round(lm.rsquared, 3), round(lm.params["nih5"], 3), round(lm.params["age10"], 3))
'''))
EX[2] = ("Dichotomized logistic regression", "Regressão logística dicotomizada", R('''
# 1. ⟦Odds ratios and standard errors against the ordinal model|Razões de chances e erros padrão contra o modelo ordinal⟧
for name in ["age10", "nih5"]:
    print(name, round(np.exp(g.params[name]), 3), round(g.bse[name], 3), "|", round(np.exp(om.params[name]), 3), round(om.bse[name], 3))
'''))
EX[3] = ("Multinomial model", "Modelo multinomial", R('''
# 1. ⟦Odds ratios against home and institution against home with services|Razões de chances contra casa e instituição contra casa com serviços⟧
print(np.exp(mn.params).round(3))
print(round(np.exp(mn.params.loc["mrs_discharge"].iloc[1] - mn.params.loc["mrs_discharge"].iloc[0]), 2), round(np.exp(mn.params.loc["age10"].iloc[1] - mn.params.loc["age10"].iloc[0]), 2), round(np.exp(mn.params.loc["lives_alone"].iloc[1] - mn.params.loc["lives_alone"].iloc[0]), 2), round(mn.llf, 2), round(mn.aic, 1))
'''))
EX[4] = ("Predicted destinations", "Destinos previstos", R('''
# 1. ⟦Probabilities for scores 0, 3, 5 living with others and alone|Probabilidades para escores 0, 3, 5 morando com outras pessoas e sozinho⟧
for alone in [0, 1]:
    for score in [0, 3, 5]:
        print(alone, score, mn.predict(pd.DataFrame({"mrs_discharge": [score], "age10": [0.0], "lives_alone": [float(alone)]})).iloc[0].round(3).tolist())
'''))
EX[5] = ("Ordered model for the destination", "Modelo ordenado para o destino", R('''
# 1. ⟦Log-likelihood and AIC of the ordered and the multinomial models|Log-verossimilhança e AIC dos modelos ordenado e multinomial⟧
print(round(omd.llf, 2), round(omd.aic, 1), round(mn.llf, 2), round(mn.aic, 1), round(2 * (mn.llf - omd.llf), 2))
'''))
EX[6] = ("Proportional-odds model", "Modelo de chances proporcionais", R('''
# 1. ⟦Odds ratios, thresholds and likelihood-ratio statistic|Razões de chances, limiares e estatística da razão de verossimilhanças⟧
print(np.exp(om.params[X_ORD]).round(3).to_dict(), thresholds.round(2), round(om.llf, 2), round(null_ll, 2), round(2 * (om.llf - null_ll), 2), round(om.aic, 1))
'''))
EX[7] = ("Predicted probabilities of the scores", "Probabilidades previstas dos escores", R('''
# 1. ⟦Two patients|Dois pacientes⟧
for x in [[0, 0, 0, 0, 0, 1], [1, 2, 1, 1, 0, 1]]:
    cum = 1 / (1 + np.exp(-(thresholds - np.dot(x, b))))
    p = np.diff(np.concatenate([[0], cum, [1]]))
    print(p.round(3).tolist(), round(p[3:].sum(), 3))
'''))
EX[8] = ("Odds ratios by cut point", "Razões de chances por ponto de corte", R('''
# 1. ⟦Aphasia, NIHSS and age by cut point|Afasia, NIHSS e idade por ponto de corte⟧
for name in ["aphasia", "nih5", "age10"]:
    print(name, [round(float(np.exp(fits[k].params[name])), 2) for k in fits])
'''))
EX[9] = ("Partial proportional odds", "Chances proporcionais parciais", R('''
# 1. ⟦Likelihood ratio and the probability of the highest score with and without aphasia|Razão de verossimilhanças e a probabilidade do escore mais alto com e sem afasia⟧
print(round(-res.fun, 2), round(om.llf, 2), round(2 * (-res.fun - om.llf), 1), np.exp(res.x[10:15]).round(2))
'''))
EX[10] = ("Rates with an exact interval", "Taxas com intervalo exato", R('''
# 1. ⟦Overall and crude rates|Taxas geral e brutas⟧
print(round(1000 * events / days, 2), round(1000 * g1["falls"].sum() / g1["los_days"].sum(), 2), round(1000 * g0["falls"].sum() / g0["los_days"].sum(), 2), round(rr, 3))
'''))
EX[11] = ("Poisson regression with an offset", "Regressão de Poisson com deslocamento", R('''
# 1. ⟦Rate ratios, Pearson statistic and the sum of the fitted values|Razões de taxas, estatística de Pearson e a soma dos valores ajustados⟧
print(np.exp(po.params).round(3).to_dict(), round(po.pearson_chi2, 1), round(po.pearson_chi2 / po.df_resid, 3), round(po.mu.sum(), 2))
'''))
EX[12] = ("Without the offset", "Sem o deslocamento", R('''
# 1. ⟦Rate ratios without the offset and the coefficient of log(days)|Razões de taxas sem o deslocamento e o coeficiente de log(dias)⟧
print(np.exp(pn.params).round(3).to_dict(), pe.params.round(3).to_dict(), round(pe.bse["np.log(los_days)"], 3))
'''))
EX[13] = ("Three standard errors", "Três erros padrão", R('''
# 1. ⟦Usual, robust and quasi-Poisson standard errors|Erros padrão usual, robusto e quase-Poisson⟧
print(po.bse.round(3).to_dict(), rob.bse.round(3).to_dict(), qp.bse.round(3).to_dict(), round(qp.scale, 3))
'''))
EX[14] = ("Negative binomial regression", "Regressão binomial negativa", R('''
# 1. ⟦alpha, rate ratios, log-likelihood and AIC against Poisson|alfa, razões de taxas, log-verossimilhança e AIC contra Poisson⟧
print(round(nb.params["alpha"], 3), np.exp(nb.params[po.params.index]).round(3).to_dict(), round(nb.llf, 2), round(nb.aic, 1), round(po.llf, 2), round(po.aic, 1))
'''))
EX[15] = ("Expected counts", "Contagens esperadas", R('''
# 1. ⟦Observed and expected patients with 0 to 3 falls|Pacientes observados e esperados com 0 a 3 quedas⟧
print(obs[:4], np.round(pp[:4], 1).tolist(), np.round(pn_[:4], 1).tolist())
'''))
EX[16] = ("The gamma-Poisson mixture", "A mistura gama-Poisson", R('''
# 1. ⟦Simulation against the formulas of the proposition|Simulação contra as fórmulas da proposição⟧
print(round(y.mean(), 4), round(y.var(), 4), round((y == 0).mean(), 4), 0.4 + 1.4 * 0.4 ** 2, round((1 + 1.4 * 0.4) ** (-1 / 1.4), 4))
'''))

SECTIONS = [
    ("6.1", "Introduction", "Introdução", "The committee asks seven questions; the data are read below.", "O comitê faz sete perguntas; os dados são lidos abaixo.", "load"),
    ("6.2", "Ordered categories: what the Rankin score is", "Categorias ordenadas: o que é o escore de Rankin", "How should an ordered outcome such as the Rankin score be analyzed?", "Como analisar um desfecho ordenado como o escore de Rankin?", "s2"),
    ("6.3", "Unordered categories: the multinomial logistic model", "Categorias não ordenadas: o modelo logístico multinomial", "How is a destination with three unordered categories modeled?", "Como se modela um destino com três categorias não ordenadas?", "s3"),
    ("6.4", "The proportional-odds model", "O modelo de chances proporcionais", "What does the proportional-odds model estimate?", "O que o modelo de chances proporcionais estima?", "s4"),
    ("6.5", "Checking the proportional odds assumption", "Verificar o pressuposto de chances proporcionais", "Does the proportional odds assumption hold, and what is reported if it does not?", "O pressuposto de chances proporcionais vale, e o que se relata se não valer?", "s5"),
    ("6.6", "Counts and rates: Poisson regression with an offset", "Contagens e taxas: regressão de Poisson com deslocamento", "How are falls, counted over stays of different length, modeled?", "Como se modelam as quedas, contadas em internações de duração diferente?", "s6"),
    ("6.7", "Overdispersion and the negative binomial model", "Superdispersão e o modelo binomial negativo", "What if the variance of the counts is larger than the mean?", "E se a variância das contagens for maior que a média?", "s7"),
    ("6.8", "Reporting the models", "Relatar os modelos", "What must the report of these models state?", "O que o relatório desses modelos deve informar?", "s8"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch06" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 17):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
