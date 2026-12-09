"""All code cells of the Chapter 5 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments,
output as plain sentences. Beginner-friendly Python: print with commas, round(), no f-strings, no helper functions (Newton's method, the Firth correction
and the bootstrap are written out in loops). The case: 30-day readmission after a hospital stay for a COPD exacerbation, 1,400 patients; models with statsmodels formulas."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 5 · Logistic Regression: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the 30-day readmission after a hospital stay for a COPD exacerbation, through the committee's ten questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/copd.csv`: 1,400 rows, one per patient, and thirteen columns: `patient_id`, `year` (2023 development, 2024 new patients), `age`, `male`, `fev1_pct`, `current_smoker`, `prior_admissions`, `charlson`, `los_days`, `lives_alone`, `rehab_referral`, `home_niv` and `readmit30` (the outcome).

**Models.** A linear probability model, then logistic regressions fitted by maximum likelihood to the 1,000 patients of 2023, and checked on the 400 of 2024. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 5 · Regressão Logística: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, a readmissão em 30 dias após internação por exacerbação de DPOC, pelas dez perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/copd.csv`: 1.400 linhas, uma por paciente, e treze colunas: `patient_id`, `year` (2023 desenvolvimento, 2024 pacientes novos), `age`, `male`, `fev1_pct`, `current_smoker`, `prior_admissions`, `charlson`, `los_days`, `lives_alone`, `rehab_referral`, `home_niv` e `readmit30` (o desfecho).

**Modelos.** Um modelo de probabilidade linear e depois regressões logísticas ajustadas por máxima verossimilhança aos 1.000 pacientes de 2023 e verificadas nos 400 de 2024. Execute as células em ordem.
""")

FOOT = R("---\n*⟦Synthetic data (seed 7, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any rehabilitation or ventilation program.|Dados sintéticos (semente 7, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de qualquer programa de reabilitação ou ventilação.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the file: one row is one patient|Leia o arquivo: uma linha é um paciente⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss

df = pd.read_csv("data/copd.csv")
df["age10"] = (df["age"] - 72) / 10
df["fev10"] = (df["fev1_pct"] - 50) / 10
dev = df[df["year"] == 2023].copy()
new = df[df["year"] == 2024].copy()

# 2. ⟦Describe the development cohort|Descreva a coorte de desenvolvimento⟧
print("⟦Patients 2023:|Pacientes 2023:⟧", len(dev), "; ⟦readmitted:|readmitidos:⟧", int(dev["readmit30"].sum()), "(", round(100 * dev["readmit30"].mean(), 1), "% ) ; 2024:", len(new), ",", int(new["readmit30"].sum()), "(", round(100 * new["readmit30"].mean() + 1e-9, 1), "% )")
print("⟦men:|homens:⟧", int(dev["male"].sum()), "; ⟦smokers:|fumantes:⟧", int(dev["current_smoker"].sum()), "; ⟦lives alone:|moram sozinhos:⟧", int(dev["lives_alone"].sum()), "; ⟦referred:|encaminhados:⟧", int(dev["rehab_referral"].sum()), "; ⟦home NIV:|VNI domiciliar:⟧", int(dev["home_niv"].sum()))
for c in ["age", "fev1_pct", "prior_admissions", "charlson", "los_days"]:
    print(c, ": ⟦mean|média⟧", round(dev[c].mean(), 1), ", ⟦standard deviation|desvio padrão⟧", round(dev[c].std(), 1), ", ⟦range|faixa⟧", dev[c].min(), "-", dev[c].max())
''')
C["s2"] = R('''
# 1. ⟦Linear probability model with seven predictors|Modelo de probabilidade linear com sete preditores⟧
lpm = smf.ols("readmit30 ~ fev10 + prior_admissions + charlson + los_days + lives_alone + rehab_referral + age10", dev).fit()
fitted = lpm.fittedvalues
print("R2 =", round(lpm.rsquared, 3), "; ⟦fitted values below 0:|valores ajustados abaixo de 0:⟧", int((fitted < 0).sum()), "; ⟦minimum, maximum:|mínimo, máximo:⟧", round(fitted.min(), 3), round(fitted.max(), 3))

# 2. ⟦Straight line and logistic curve on the admissions alone|Reta e curva logística só nas internações⟧
line = smf.ols("readmit30 ~ prior_admissions", dev).fit()
curve = smf.glm("readmit30 ~ prior_admissions", dev, family=sm.families.Binomial()).fit()
print("⟦line: intercept, slope|reta: intercepto, inclinação⟧", round(line.params.iloc[0], 4), round(line.params.iloc[1], 4), "; ⟦fitted at 6 admissions:|ajustado com 6 internações:⟧", round(line.params.iloc[0] + 6 * line.params.iloc[1], 3))
print("⟦logistic: intercept, slope, odds ratio|logística: intercepto, inclinação, razão de chances⟧", round(curve.params.iloc[0], 4), round(curve.params.iloc[1], 4), round(np.exp(curve.params.iloc[1]), 3))
dev["adm4"] = np.minimum(dev["prior_admissions"], 4)
print("⟦observed proportion by admissions (4 = 4 or more):|proporção observada por internações (4 = 4 ou mais):⟧", dev.groupby("adm4")["readmit30"].mean().round(3).to_dict())

# 3. ⟦The two fits against the observed proportions|As duas curvas contra as proporções observadas⟧
import matplotlib.pyplot as plt
x = np.linspace(-1, 8, 100)
plt.figure(figsize=(5, 3.2))
plt.scatter(dev.groupby("adm4")["readmit30"].mean().index, dev.groupby("adm4")["readmit30"].mean(), color="black")
plt.plot(x, line.params.iloc[0] + line.params.iloc[1] * x, "--", color="gray", label="⟦straight line|reta⟧")
plt.plot(x, 1 / (1 + np.exp(-(curve.params.iloc[0] + curve.params.iloc[1] * x))), color="black", label="⟦logistic curve|curva logística⟧")
plt.ylim(-0.1, 1.1)
plt.xlabel("⟦admissions in the previous year|internações no ano anterior⟧")
plt.ylabel("⟦probability of readmission|probabilidade de readmissão⟧")
plt.legend()
plt.show()
''')
C["s3"] = R('''
# 1. ⟦The two-by-two table of referral and readmission|A tabela dois por dois de encaminhamento e readmissão⟧
a = int(((dev["rehab_referral"] == 1) & (dev["readmit30"] == 1)).sum())
b = int(((dev["rehab_referral"] == 1) & (dev["readmit30"] == 0)).sum())
c = int(((dev["rehab_referral"] == 0) & (dev["readmit30"] == 1)).sum())
d = int(((dev["rehab_referral"] == 0) & (dev["readmit30"] == 0)).sum())
risk1 = a / (a + b)
risk0 = c / (c + d)
odds_ratio = (a * d) / (b * c)
se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
print(a, b, c, d, "; ⟦risks|riscos⟧", round(risk1, 4), round(risk0, 4), "; ⟦risk ratio, difference|razão de riscos, diferença⟧", round(risk1 / risk0, 3), round(risk1 - risk0, 4))
print("⟦odds|chances⟧", round(a / b, 4), round(c / d, 4), "; ⟦odds ratio|razão de chances⟧", round(odds_ratio, 3), ", 95%:", round(np.exp(np.log(odds_ratio) - 1.96 * se), 3), round(np.exp(np.log(odds_ratio) + 1.96 * se), 3), "; log =", round(np.log(odds_ratio), 4), ", ⟦standard error|erro padrão⟧", round(se, 4))

# 2. ⟦The logistic regression on the referral alone returns the same numbers|A regressão logística só no encaminhamento devolve os mesmos números⟧
g = smf.glm("readmit30 ~ rehab_referral", dev, family=sm.families.Binomial()).fit()
print(g.params.round(4).to_dict(), round(np.exp(g.params.iloc[0]), 4), round(np.exp(g.params.iloc[1]), 3), round(g.bse.iloc[1], 4))

# 3. ⟦The model with nine predictors|O modelo com nove preditores⟧
formula = "readmit30 ~ age10 + male + fev10 + current_smoker + prior_admissions + charlson + los_days + lives_alone + rehab_referral"
M = smf.glm(formula, dev, family=sm.families.Binomial()).fit()
ci = M.conf_int()
for name in M.params.index:
    print(name, ": ⟦coefficient|coeficiente⟧", round(M.params[name], 4), ", ⟦odds ratio|razão de chances⟧", round(np.exp(M.params[name]), 3), "(", round(np.exp(ci.loc[name, 0]), 3), "-", round(np.exp(ci.loc[name, 1]), 3), ")")
print("⟦Two admissions:|Duas internações:⟧", round(np.exp(2 * M.params["prior_admissions"]), 2), "; ⟦five days of stay:|cinco dias de internação:⟧", round(np.exp(5 * M.params["los_days"]), 2))

# 4. ⟦Predicted probabilities for two patients, with and without the referral|Probabilidades previstas para dois pacientes, com e sem o encaminhamento⟧
p1 = pd.DataFrame({"age10": [0, 0], "male": [1, 1], "fev10": [0, 0], "current_smoker": [0, 0], "prior_admissions": [1, 1], "charlson": [2, 2], "los_days": [6, 6], "lives_alone": [0, 0], "rehab_referral": [0, 1]})
p2 = pd.DataFrame({"age10": [0, 0], "male": [1, 1], "fev10": [-2, -2], "current_smoker": [1, 1], "prior_admissions": [3, 3], "charlson": [3, 3], "los_days": [9, 9], "lives_alone": [1, 1], "rehab_referral": [0, 1]})
print(M.predict(p1).round(3).tolist(), M.predict(p2).round(3).tolist())
''')
C["s4"] = R('''
# 1. ⟦The score equations: X'(y - p) is zero at the maximum, and the predicted risks add up to the events|As equações de escore: X'(y - p) é zero no máximo, e os riscos previstos somam os eventos⟧
cols = ["age10", "male", "fev10", "current_smoker", "prior_admissions", "charlson", "los_days", "lives_alone", "rehab_referral"]
X = sm.add_constant(dev[cols]).to_numpy(dtype=float)
y = dev["readmit30"].to_numpy(dtype=float)
p = M.predict(dev).to_numpy()
print("⟦largest |X'(y - p)|:|maior |X'(y - p)|:⟧", np.abs(X.T @ (y - p)).max(), "; ⟦sum of p, sum of y:|soma de p, soma de y:⟧", round(p.sum(), 3), int(y.sum()))

# 2. ⟦Newton's method for the regression on the referral alone, from zero|Método de Newton para a regressão só no encaminhamento, a partir de zero⟧
Xs = sm.add_constant(dev[["rehab_referral"]]).to_numpy(dtype=float)
beta = np.zeros(2)
for step in range(6):
    prob = 1 / (1 + np.exp(-Xs @ beta))
    loglik = np.sum(y * np.log(prob) + (1 - y) * np.log(1 - prob))
    print(step, round(beta[0], 4), round(beta[1], 4), round(loglik, 3))
    W = prob * (1 - prob)
    information = Xs.T @ (Xs * W[:, None])
    beta = beta + np.linalg.solve(information, Xs.T @ (y - prob))

# 3. ⟦The inverse of the information matrix gives the standard errors|A inversa da matriz de informação dá os erros padrão⟧
W = p * (1 - p)
information = X.T @ (X * W[:, None])
print(np.allclose(np.sqrt(np.diag(np.linalg.inv(information))), M.bse.to_numpy()))
print("⟦log-likelihood, null, deviance, LR chi-square (9 df):|log-verossimilhança, nula, deviance, qui-quadrado da RV (9 gl):⟧", round(M.llf, 2), round(M.llnull, 2), round(-2 * M.llf, 2), round(2 * (M.llf - M.llnull), 2))
''')
C["s5"] = R('''
# 1. ⟦Wald and likelihood-ratio tests of three predictors|Testes de Wald e da razão de verossimilhanças de três preditores⟧
for name in ["rehab_referral", "lives_alone", "fev10"]:
    reduced = smf.glm(formula.replace(" + " + name, ""), dev, family=sm.families.Binomial()).fit()
    lr = 2 * (M.llf - reduced.llf)
    print(name, ": Wald z^2 =", round(M.tvalues[name] ** 2, 2), "; ⟦likelihood ratio|razão de verossimilhanças⟧ =", round(lr, 2), ", p =", round(stats.chi2.sf(lr, 1), 3))

# 2. ⟦Profile-likelihood interval of the referral coefficient: twice the drop of the log-likelihood on a fine grid near the two ends|Intervalo de verossimilhança perfilada do coeficiente do encaminhamento: o dobro da queda da log-verossimilhança em uma grade fina perto dos dois extremos⟧
others = formula.replace(" + rehab_referral", "")
inside = []
for b0 in list(np.arange(-0.96, -0.92, 0.0001)) + list(np.arange(-0.12, -0.09, 0.0001)):
    fit = smf.glm(others, dev, family=sm.families.Binomial(), offset=b0 * dev["rehab_referral"].to_numpy()).fit()
    if 2 * (M.llf - fit.llf) < 3.84:
        inside.append(b0)
b_hat = M.params["rehab_referral"]
print("⟦profile interval:|intervalo perfilado:⟧", round(min(inside), 3), round(max(inside), 3), "→ ⟦odds ratio|razão de chances⟧", round(np.exp(min(inside)), 3), round(np.exp(max(inside)), 3))
print("Wald:", round(b_hat - 1.96 * M.bse["rehab_referral"], 3), round(b_hat + 1.96 * M.bse["rehab_referral"], 3), "→", round(np.exp(b_hat - 1.96 * M.bse["rehab_referral"]), 3), round(np.exp(b_hat + 1.96 * M.bse["rehab_referral"]), 3))
''')
C["s6"] = R('''
# 1. ⟦The odds ratio of the referral as covariates are added|A razão de chances do encaminhamento à medida que covariáveis entram⟧
steps = ["rehab_referral", "rehab_referral + age10", "rehab_referral + fev10", "rehab_referral + charlson", "rehab_referral + age10 + fev10 + charlson", "rehab_referral + prior_admissions"]
for s in steps:
    g = smf.glm("readmit30 ~ " + s, dev, family=sm.families.Binomial()).fit()
    lo, hi = np.exp(g.conf_int().loc["rehab_referral"])
    print(s, ":", round(np.exp(g.params["rehab_referral"]), 3), "(", round(lo, 3), "-", round(hi, 3), ")")
print("⟦all nine predictors:|os nove preditores:⟧", round(np.exp(M.params["rehab_referral"]), 3))
print(dev.groupby("rehab_referral")[["age", "fev1_pct", "charlson"]].mean().round(2).to_dict())

# 2. ⟦A randomized replica: resample 200,000 patients, assign the referral by a coin, generate the outcome from the model|Uma réplica randomizada: reamostre 200.000 pacientes, atribua o encaminhamento por moeda, gere o desfecho a partir do modelo⟧
rng = np.random.default_rng(55)
big = dev.sample(200000, replace=True, random_state=3).reset_index(drop=True)
Xb = sm.add_constant(big[cols]).to_numpy(dtype=float)
for target in [0.60, 0.30]:
    coef = M.params.to_numpy().copy()
    coef[-1] = np.log(target)
    big["coin"] = rng.binomial(1, 0.5, len(big))
    Xb[:, -1] = big["coin"].to_numpy()
    big["yy"] = rng.binomial(1, 1 / (1 + np.exp(-Xb @ coef)))
    crude = smf.glm("yy ~ coin", big, family=sm.families.Binomial()).fit()
    adjusted = smf.glm("yy ~ coin + age10 + male + fev10 + current_smoker + prior_admissions + charlson + los_days + lives_alone", big, family=sm.families.Binomial()).fit()
    Xb[:, -1] = 1
    r1 = (1 / (1 + np.exp(-Xb @ coef))).mean()
    Xb[:, -1] = 0
    r0 = (1 / (1 + np.exp(-Xb @ coef))).mean()
    print("⟦conditional odds ratio|razão de chances condicional⟧", target, ": ⟦crude|bruta⟧", round(np.exp(crude.params["coin"]), 3), ", ⟦adjusted|ajustada⟧", round(np.exp(adjusted.params["coin"]), 3), ", ⟦marginal risks|riscos marginais⟧", round(r1, 4), round(r0, 4), ", RR", round(r1 / r0, 3), ", RD", round(r1 - r0, 4))

# 3. ⟦Standardization in the observed cohort and a bootstrap interval|Padronização na coorte observada e um intervalo bootstrap⟧
all1 = M.predict(dev.assign(rehab_referral=1)).mean()
all0 = M.predict(dev.assign(rehab_referral=0)).mean()
print("⟦risk with referral for all, for none:|risco com encaminhamento para todos, para ninguém:⟧", round(all1, 4), round(all0, 4), "; RR", round(all1 / all0, 3), "; RD", round(all1 - all0, 4), "; ⟦marginal odds ratio|razão de chances marginal⟧", round((all1 / (1 - all1)) / (all0 / (1 - all0)), 3))
rng = np.random.default_rng(12)
rr_list = []
rd_list = []
for k in range(2000):
    bs = dev.iloc[rng.integers(0, len(dev), len(dev))]
    mb = smf.glm(formula, bs, family=sm.families.Binomial()).fit()
    b1 = mb.predict(bs.assign(rehab_referral=1)).mean()
    b0 = mb.predict(bs.assign(rehab_referral=0)).mean()
    rr_list.append(b1 / b0)
    rd_list.append(b1 - b0)
print("⟦bootstrap 95%: RR|bootstrap de 95%: RR⟧", np.percentile(rr_list, [2.5, 97.5]).round(3), "RD", np.percentile(rd_list, [2.5, 97.5]).round(4))
for r in [0.05, 0.20, 0.40]:
    odds1 = 0.60 * r / (1 - r)
    print("⟦baseline risk|risco basal⟧", r, "→ RR", round((odds1 / (1 + odds1)) / r, 3))
''')
C["s7"] = R('''
# 1. ⟦Interaction between the referral and living alone|Interação entre o encaminhamento e morar sozinho⟧
MI = smf.glm(formula + " + rehab_referral:lives_alone", dev, family=sm.families.Binomial()).fit()
lr = 2 * (MI.llf - M.llf)
ci = MI.conf_int().loc["rehab_referral:lives_alone"]
print("⟦interaction:|interação:⟧", round(MI.params["rehab_referral:lives_alone"], 4), ", se", round(MI.bse["rehab_referral:lives_alone"], 4), ", 95% (", round(ci[0], 3), ",", round(ci[1], 3), "), LR", round(lr, 3), ", p", round(stats.chi2.sf(lr, 1), 3), ", ⟦ratio of odds ratios|razão de razões de chances⟧", round(np.exp(MI.params["rehab_referral:lives_alone"]), 3))
V = MI.cov_params()
bR = MI.params["rehab_referral"]
bI = MI.params["rehab_referral:lives_alone"]
se_alone = np.sqrt(V.loc["rehab_referral", "rehab_referral"] + V.loc["rehab_referral:lives_alone", "rehab_referral:lives_alone"] + 2 * V.loc["rehab_referral", "rehab_referral:lives_alone"])
print("⟦with others:|com outras pessoas:⟧", round(np.exp(bR), 3), round(np.exp(bR - 1.96 * MI.bse["rehab_referral"]), 3), round(np.exp(bR + 1.96 * MI.bse["rehab_referral"]), 3), "; ⟦alone:|sozinho:⟧", round(np.exp(bR + bI), 3), round(np.exp(bR + bI - 1.96 * se_alone), 3), round(np.exp(bR + bI + 1.96 * se_alone), 3))
print(dev.groupby(["lives_alone", "rehab_referral"])["readmit30"].agg(["sum", "count", "mean"]).round(3))

# 2. ⟦Linearity: squared terms and the observed proportions by fifths of FEV1|Linearidade: termos quadráticos e as proporções observadas por quintos de VEF1⟧
MQ = smf.glm(formula + " + I(fev10**2)", dev, family=sm.families.Binomial()).fit()
print("⟦square of FEV1:|quadrado do VEF1:⟧", round(MQ.params["I(fev10 ** 2)"], 4), ", LR", round(2 * (MQ.llf - M.llf), 3), ", p", round(stats.chi2.sf(2 * (MQ.llf - M.llf), 1), 3))
MP = smf.glm(formula + " + I(prior_admissions**2)", dev, family=sm.families.Binomial()).fit()
print("⟦square of admissions:|quadrado das internações:⟧", round(MP.params["I(prior_admissions ** 2)"], 4), ", LR", round(2 * (MP.llf - M.llf), 3), ", p", round(stats.chi2.sf(2 * (MP.llf - M.llf), 1), 3))
MC = smf.glm(formula + " + I(age10**2) + I(charlson**2) + I(los_days**2)", dev, family=sm.families.Binomial()).fit()
print("⟦squares of age, Charlson, stay (3 df): p|quadrados de idade, Charlson, internação (3 gl): p⟧", round(stats.chi2.sf(2 * (MC.llf - M.llf), 3), 3))
print(dev.groupby(pd.qcut(dev["fev1_pct"], 5), observed=True)["readmit30"].mean().round(3).tolist())
''')
C["s8"] = R('''
# 1. ⟦Discrimination, Brier score and the Hosmer-Lemeshow statistic with 5, 10 and 20 groups|Discriminação, escore de Brier e estatística de Hosmer-Lemeshow com 5, 10 e 20 grupos⟧
pdev = M.predict(dev)
print("AUC =", round(roc_auc_score(dev["readmit30"], pdev), 4), "; Brier =", round(brier_score_loss(dev["readmit30"], pdev), 4), "; ⟦constant prediction:|previsão constante:⟧", round(dev["readmit30"].mean() * (1 - dev["readmit30"].mean()), 4))
for g in [5, 10, 20]:
    groups = pd.qcut(pdev, g, duplicates="drop")
    t = pd.DataFrame({"y": dev["readmit30"], "p": pdev, "g": groups}).groupby("g", observed=True).agg(o=("y", "sum"), e=("p", "sum"), n=("y", "size"))
    chi = (((t["o"] - t["e"]) ** 2) / (t["e"] * (1 - t["e"] / t["n"]))).sum()
    print("⟦groups|grupos⟧", g, ": HL =", round(chi, 2), ", p =", round(stats.chi2.sf(chi, len(t) - 2), 3))

# 2. ⟦Optimism: repeat the whole fit in 200 bootstrap samples|Otimismo: repita todo o ajuste em 200 amostras bootstrap⟧
rng = np.random.default_rng(21)
optimism = []
slopes = []
for k in range(200):
    bs = dev.iloc[rng.integers(0, len(dev), len(dev))]
    mb = smf.glm(formula, bs, family=sm.families.Binomial()).fit()
    optimism.append(roc_auc_score(bs["readmit30"], mb.predict(bs)) - roc_auc_score(dev["readmit30"], mb.predict(dev)))
    po = mb.predict(dev)
    slopes.append(sm.GLM(dev["readmit30"], sm.add_constant(np.log(po / (1 - po))), family=sm.families.Binomial()).fit().params.iloc[1])
print("⟦AUC optimism:|otimismo da AUC:⟧", round(np.mean(optimism), 4), "→ ⟦corrected AUC|AUC corrigida⟧", round(roc_auc_score(dev["readmit30"], pdev) - np.mean(optimism), 4), "; ⟦mean calibration slope:|inclinação de calibração média:⟧", round(np.mean(slopes), 3))

# 3. ⟦The 400 patients of 2024: the model of 2023 is applied without refitting|Os 400 pacientes de 2024: o modelo de 2023 é aplicado sem reajuste⟧
pnew = M.predict(new)
lp = np.log(pnew / (1 - pnew))
slope = sm.GLM(new["readmit30"], sm.add_constant(lp), family=sm.families.Binomial()).fit()
citl = sm.GLM(new["readmit30"], np.ones(len(new)), family=sm.families.Binomial(), offset=lp).fit()
print("AUC =", round(roc_auc_score(new["readmit30"], pnew), 3), "; ⟦mean predicted, observed:|previsto médio, observado:⟧", round(pnew.mean(), 3), round(new["readmit30"].mean(), 3), "; O/E", round(new["readmit30"].mean() / pnew.mean(), 2))
print("⟦calibration slope:|inclinação de calibração:⟧", round(slope.params.iloc[1], 3), slope.conf_int().iloc[1].round(3).tolist(), "; ⟦calibration-in-the-large:|calibração no geral:⟧", round(citl.params.iloc[0], 3), citl.conf_int().iloc[0].round(3).tolist())
recal = slope.predict(sm.add_constant(lp))
print("Brier:", round(brier_score_loss(new["readmit30"], pnew), 4), "→ ⟦after recalibration|após recalibração⟧", round(brier_score_loss(new["readmit30"], recal), 4))

# 4. ⟦Calibration plot: development (tenths) and 2024 (fifths)|Gráfico de calibração: desenvolvimento (décimos) e 2024 (quintos)⟧
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, dat, pr, g in [(axes[0], dev, pdev, 10), (axes[1], new, pnew, 5)]:
    t = pd.DataFrame({"y": dat["readmit30"], "p": pr, "g": pd.qcut(pr, g)}).groupby("g", observed=True).agg(o=("y", "mean"), e=("p", "mean"), n=("y", "size"))
    ax.plot([0, 0.8], [0, 0.8], "--", color="gray")
    ax.errorbar(t["e"], t["o"], yerr=1.96 * np.sqrt(t["o"] * (1 - t["o"]) / t["n"]), fmt="o", color="black")
    ax.set_xlabel("⟦predicted probability|probabilidade prevista⟧")
axes[0].set_ylabel("⟦observed proportion|proporção observada⟧")
plt.tight_layout()
plt.show()
''')
C["s9"] = R('''
# 1. ⟦Home noninvasive ventilation: 14 patients, none readmitted|Ventilação não invasiva domiciliar: 14 pacientes, nenhum readmitido⟧
print(dev.groupby("home_niv")["readmit30"].agg(["sum", "count"]).to_dict())
sep = smf.glm("readmit30 ~ home_niv", dev, family=sm.families.Binomial()).fit()
print("⟦maximum likelihood, alone:|máxima verossimilhança, isolado:⟧", round(sep.params["home_niv"], 2), ", se", round(sep.bse["home_niv"], 0))
sepm = smf.glm(formula + " + home_niv", dev, family=sm.families.Binomial()).fit()
print("⟦in the main model:|no modelo principal:⟧", round(sepm.params["home_niv"], 2), ", se", round(sepm.bse["home_niv"], 0), "; ⟦referral coefficient:|coeficiente do encaminhamento:⟧", round(sepm.params["rehab_referral"], 4), "vs", round(M.params["rehab_referral"], 4))
print("⟦referral odds ratio without the 14:|razão de chances do encaminhamento sem os 14:⟧", round(np.exp(smf.glm(formula, dev[dev["home_niv"] == 0], family=sm.families.Binomial()).fit().params["rehab_referral"]), 3))
print("⟦probability of 14 patients without readmission at the cohort risk, at the model risks:|probabilidade de 14 pacientes sem readmissão ao risco da coorte, aos riscos do modelo:⟧", round((1 - 207 / 1000) ** 14, 3), round(np.prod(1 - pdev[dev["home_niv"] == 1]), 3), "; ⟦mean predicted:|previsto médio:⟧", round(pdev[dev["home_niv"] == 1].mean(), 3))

# 2. ⟦Firth correction written out: Jeffreys-prior penalized Newton iterations|Correção de Firth escrita por extenso: iterações de Newton com penalização de Jeffreys⟧
Xf = sm.add_constant(dev[cols + ["home_niv"]]).to_numpy(dtype=float)
yv = dev["readmit30"].to_numpy(dtype=float)
bf = np.zeros(Xf.shape[1])
for it in range(100):
    prob = 1 / (1 + np.exp(-Xf @ bf))
    W = prob * (1 - prob)
    inverse = np.linalg.inv(Xf.T @ (Xf * W[:, None]))
    h = np.einsum("ij,jk,ik->i", Xf, inverse, Xf) * W
    step = inverse @ (Xf.T @ (yv - prob + h * (0.5 - prob)))
    biggest = np.max(np.abs(step))
    if biggest > 5:
        step = step * 5 / biggest
    bf = bf + step
    if np.max(np.abs(step)) < 1e-9:
        break
se_f = np.sqrt(np.diag(inverse))
print("Firth: home_niv", round(bf[-1], 3), ", se", round(se_f[-1], 3), ", ⟦odds ratio|razão de chances⟧", round(np.exp(bf[-1]), 3), "(Wald", round(np.exp(bf[-1] - 1.96 * se_f[-1]), 3), "-", round(np.exp(bf[-1] + 1.96 * se_f[-1]), 2), "); ⟦referral:|encaminhamento:⟧", round(bf[cols.index("rehab_referral") + 1], 4))

# 3. ⟦Penalized profile interval for the home ventilation coefficient: refit with the coefficient fixed on a grid and keep the values with twice the drop of the penalized log-likelihood below 3.84|Intervalo perfilado penalizado do coeficiente da ventilação domiciliar: reajuste com o coeficiente fixo em uma grade e guarde os valores com o dobro da queda da log-verossimilhança penalizada abaixo de 3,84⟧
prob = 1 / (1 + np.exp(-Xf @ bf))
W = prob * (1 - prob)
pen_max = np.sum(yv * np.log(prob) + (1 - yv) * np.log(1 - prob)) + 0.5 * np.linalg.slogdet(Xf.T @ (Xf * W[:, None]))[1]
inside_niv = []
for fixed in np.concatenate([np.arange(-7.5, -6.5, 0.02), np.arange(-0.35, -0.28, 0.001)]):
    bg = np.zeros(Xf.shape[1])
    bg[-1] = fixed
    for it in range(200):
        prob = 1 / (1 + np.exp(-Xf @ bg))
        W = prob * (1 - prob)
        info = Xf.T @ (Xf * W[:, None])
        inverse = np.linalg.inv(info)
        h = np.einsum("ij,jk,ik->i", Xf, inverse, Xf) * W
        score = Xf.T @ (yv - prob + h * (0.5 - prob))
        step = np.linalg.solve(info[:-1, :-1], score[:-1])
        biggest = np.max(np.abs(step))
        if biggest > 3:
            step = step * 3 / biggest
        bg[:-1] = bg[:-1] + step
        if biggest < 1e-10:
            break
    prob = 1 / (1 + np.exp(-Xf @ bg))
    W = prob * (1 - prob)
    pen = np.sum(yv * np.log(prob) + (1 - yv) * np.log(1 - prob)) + 0.5 * np.linalg.slogdet(Xf.T @ (Xf * W[:, None]))[1]
    if 2 * (pen_max - pen) < 3.84:
        inside_niv.append(fixed)
print("⟦penalized profile interval, odds ratio:|intervalo perfilado penalizado, razão de chances:⟧", round(np.exp(min(inside_niv)), 4), round(np.exp(max(inside_niv)), 3))

# 4. ⟦Minimum sample size for 9 parameters (shrinkage 0.9) and for the overall risk|Tamanho mínimo da amostra para 9 parâmetros (encolhimento 0,9) e para o risco geral⟧
r2cs = 1 - np.exp(2 * (M.llnull - M.llf) / len(dev))
n_shrink = 9 / ((0.9 - 1) * np.log(1 - r2cs / 0.9))
prev = dev["readmit30"].mean()
print("Cox-Snell R2 =", round(r2cs, 4), "; n =", round(n_shrink), ", ⟦events|eventos⟧", round(n_shrink * prev), ", ⟦per parameter|por parâmetro⟧", round(n_shrink * prev / 9, 1), "; ⟦overall risk within 0.05:|risco geral com precisão de 0,05:⟧", int(np.ceil((1.96 / 0.05) ** 2 * prev * (1 - prev))), "; ⟦events per parameter:|eventos por parâmetro:⟧", round(dev["readmit30"].sum() / 9, 1))

# 5. ⟦Simulation: calibration slope by events per predictor (ten normal predictors)|Simulação: inclinação de calibração por eventos por preditor (dez preditores normais)⟧
rng = np.random.default_rng(2024)
P = 10
beta_true = np.array([0.45, 0.45, 0.45, 0.45, 0.45, 0.25, 0.25, 0.25, 0.25, 0.25])
Xn = rng.normal(size=(100000, P))
pn = 1 / (1 + np.exp(-(-1.9 + Xn @ beta_true)))
yn = rng.binomial(1, pn)
prev_sim = yn.mean()
print("⟦prevalence|prevalência⟧", round(prev_sim, 3), ", AUC", round(roc_auc_score(yn, -1.9 + Xn @ beta_true), 3))
for epv in [2, 3, 5, 10, 20, 30]:
    n_sim = int(round(epv * P / prev_sim))
    sim_slopes = []
    for r in range(400):
        Xsim = rng.normal(size=(n_sim, P))
        ys = rng.binomial(1, 1 / (1 + np.exp(-(-1.9 + Xsim @ beta_true))))
        fit = sm.GLM(ys, sm.add_constant(Xsim), family=sm.families.Binomial()).fit(maxiter=50)
        lp_new = fit.params[0] + Xn @ fit.params[1:]
        sim_slopes.append(sm.GLM(yn, sm.add_constant(lp_new), family=sm.families.Binomial()).fit().params[1])
    print(epv, n_sim, "⟦median slope|inclinação mediana⟧", round(np.median(sim_slopes), 2), ", 10-90%:", round(np.percentile(sim_slopes, 10), 2), round(np.percentile(sim_slopes, 90), 2))
''')
C["s10"] = R('''
# 1. ⟦A case-control sample: all 207 readmissions and 207 random controls|Uma amostra de caso-controle: as 207 readmissões e 207 controles aleatórios⟧
cases = dev[dev["readmit30"] == 1]
controls = dev[dev["readmit30"] == 0].sample(len(cases), random_state=5)
cc = pd.concat([cases, controls])
Mcc = smf.glm(formula, cc, family=sm.families.Binomial()).fit()
fraction = len(cases) / (dev["readmit30"] == 0).sum()
print("⟦sampling fraction of controls:|fração de amostragem dos controles:⟧", round(fraction, 3))
print("⟦intercept, cohort and case-control:|intercepto, coorte e caso-controle:⟧", round(M.params["Intercept"], 3), round(Mcc.params["Intercept"], 3), "; ⟦difference|diferença⟧", round(Mcc.params["Intercept"] - M.params["Intercept"], 3), "; ⟦expected -log(fraction)|esperado -log(fração)⟧", round(-np.log(fraction), 3), "; se", round(Mcc.bse["Intercept"], 3))
for name in ["rehab_referral", "fev10", "prior_admissions"]:
    print(name, ": ⟦case-control|caso-controle⟧", round(np.exp(Mcc.params[name]), 3), ", ⟦cohort|coorte⟧", round(np.exp(M.params[name]), 3))
print("⟦referral 95%:|encaminhamento 95%:⟧", np.exp(Mcc.conf_int().loc["rehab_referral"]).round(3).tolist(), "; ⟦se ratio|razão dos erros padrão⟧", round(Mcc.bse["rehab_referral"] / M.bse["rehab_referral"], 2), "; ⟦mean predicted risk in the sample:|risco previsto médio na amostra:⟧", round(Mcc.predict(cc).mean(), 2))
''')
C["s11"] = R('''
# 1. ⟦The table of the final model: coefficients and odds ratios with 95% Wald intervals|A tabela do modelo final: coeficientes e razões de chances com intervalos de Wald de 95%⟧
table = pd.DataFrame({"coef": M.params.round(3), "OR": np.exp(M.params).round(2), "lower": np.exp(M.conf_int()[0]).round(2), "upper": np.exp(M.conf_int()[1]).round(2)})
print(table)
print("⟦events per parameter:|eventos por parâmetro:⟧", round(dev["readmit30"].sum() / 9, 1))
''')

EX = {}
EX[1] = ("Linear probability model", "Modelo de probabilidade linear", R('''
# 1. ⟦Count of fitted values below 0 and the fit at six admissions|Contagem de valores ajustados abaixo de 0 e o ajuste com seis internações⟧
lpm = smf.ols("readmit30 ~ fev10 + prior_admissions + charlson + los_days + lives_alone + rehab_referral + age10", dev).fit()
line = smf.ols("readmit30 ~ prior_admissions", dev).fit()
print(int((lpm.fittedvalues < 0).sum()), round(lpm.rsquared, 3), round(line.params.iloc[0] + 6 * line.params.iloc[1], 3))
'''))
EX[2] = ("The two-by-two table", "A tabela dois por dois", R('''
# 1. ⟦Risks, odds, odds ratio and its interval from the table|Riscos, chances, razão de chances e seu intervalo a partir da tabela⟧
print(pd.crosstab(dev["rehab_referral"], dev["readmit30"]))
print(round(risk1, 4), round(risk0, 4), round(risk1 / risk0, 3), round(a / b, 4), round(c / d, 4), round(odds_ratio, 3), round(np.exp(np.log(odds_ratio) - 1.96 * se), 3), round(np.exp(np.log(odds_ratio) + 1.96 * se), 3))
print(np.exp(smf.glm("readmit30 ~ rehab_referral", dev, family=sm.families.Binomial()).fit().params).round(4).to_dict())
'''))
EX[3] = ("The nine-predictor model", "O modelo de nove preditores", R('''
# 1. ⟦Odds ratios and the odds ratio of FEV1 for 25 points|Razões de chances e a razão de chances do VEF1 para 25 pontos⟧
print(np.exp(M.params).round(3).to_dict())
print(round(np.exp(2.5 * M.params["fev10"]), 3))
'''))
EX[4] = ("Predicted probabilities", "Probabilidades previstas", R('''
# 1. ⟦Two profiles, with and without the referral|Dois perfis, com e sem o encaminhamento⟧
r1 = M.predict(p1)
r2 = M.predict(p2)
print(r1.round(3).tolist(), round(100 * (r1.iloc[1] - r1.iloc[0]), 1), r2.round(3).tolist(), round(100 * (r2.iloc[1] - r2.iloc[0]), 1))
'''))
EX[5] = ("Score equations and Newton's method", "Equações de escore e método de Newton", R('''
# 1. ⟦Score at the maximum and the sum of the predicted probabilities|Escore no máximo e a soma das probabilidades previstas⟧
print(np.abs(X.T @ (y - p)).max(), round(p.sum(), 3))
# 2. ⟦Newton's method for the referral alone, five steps|Método de Newton para o encaminhamento isolado, cinco passos⟧
beta = np.zeros(2)
for step in range(5):
    prob = 1 / (1 + np.exp(-Xs @ beta))
    beta = beta + np.linalg.solve(Xs.T @ (Xs * (prob * (1 - prob))[:, None]), Xs.T @ (y - prob))
    prob2 = 1 / (1 + np.exp(-Xs @ beta))
    print(step + 1, beta.round(5), round(np.sum(y * np.log(prob2) + (1 - y) * np.log(1 - prob2)), 4))
'''))
EX[6] = ("Wald, likelihood-ratio and profile intervals", "Wald, razão de verossimilhanças e intervalos perfilados", R('''
# 1. ⟦Tests and intervals of the referral|Testes e intervalos do encaminhamento⟧
print(round(M.tvalues["rehab_referral"], 3), round(M.pvalues["rehab_referral"], 3), "; profile", round(min(inside), 3), round(max(inside), 3), "; Wald", round(b_hat - 1.96 * M.bse["rehab_referral"], 3), round(b_hat + 1.96 * M.bse["rehab_referral"], 3))
'''))
EX[7] = ("Randomized replica of the cohort", "Réplica randomizada da coorte", R('''
# 1. ⟦The crude and adjusted odds ratios for conditional values 0.60 and 0.30 (see the cell of Section 5.6)|As razões de chances bruta e ajustada para valores condicionais 0,60 e 0,30 (veja a célula da Seção 5.6)⟧
rng = np.random.default_rng(55)
for target in [0.60, 0.30]:
    coef = M.params.to_numpy().copy()
    coef[-1] = np.log(target)
    big["coin"] = rng.binomial(1, 0.5, len(big))
    Xb[:, -1] = big["coin"].to_numpy()
    big["yy"] = rng.binomial(1, 1 / (1 + np.exp(-Xb @ coef)))
    crude = smf.glm("yy ~ coin", big, family=sm.families.Binomial()).fit()
    print(target, round(np.exp(crude.params["coin"]), 3))
'''))
EX[8] = ("Standardized risks", "Riscos padronizados", R('''
# 1. ⟦Risk if all and if none are referred|Risco se todos e se ninguém forem encaminhados⟧
print(round(all1, 4), round(all0, 4), round(all1 / all0, 3), round(all1 - all0, 4))
'''))
EX[9] = ("Interaction", "Interação", R('''
# 1. ⟦Interaction and the two odds ratios of the referral|Interação e as duas razões de chances do encaminhamento⟧
print(round(MI.params["rehab_referral:lives_alone"], 4), round(np.exp(bR), 3), round(np.exp(bR + bI), 3), round(stats.chi2.sf(2 * (MI.llf - M.llf), 1), 3))
'''))
EX[10] = ("AUC, Brier, Hosmer-Lemeshow and optimism", "AUC, Brier, Hosmer-Lemeshow e otimismo", R('''
# 1. ⟦Summary of the fit and of the bootstrap optimism|Resumo do ajuste e do otimismo bootstrap⟧
print(round(roc_auc_score(dev["readmit30"], pdev), 4), round(brier_score_loss(dev["readmit30"], pdev), 4), round(np.mean(optimism), 4), round(np.mean(slopes), 3))
'''))
EX[11] = ("The new year of patients", "O novo ano de pacientes", R('''
# 1. ⟦Performance of the 2023 model in 2024|Desempenho do modelo de 2023 em 2024⟧
print(round(roc_auc_score(new["readmit30"], pnew), 3), round(pnew.mean(), 3), round(slope.params.iloc[1], 3), round(citl.params.iloc[0], 3), round(brier_score_loss(new["readmit30"], pnew), 4), round(brier_score_loss(new["readmit30"], recal), 4))
'''))
EX[12] = ("Separation and the Firth correction", "Separação e a correção de Firth", R('''
# 1. ⟦Maximum likelihood and Firth for the home ventilation indicator|Máxima verossimilhança e Firth para o indicador de ventilação domiciliar⟧
print(round(sepm.params["home_niv"], 2), round(sepm.bse["home_niv"], 0), round(0.793 ** 14, 3), round(bf[-1], 3), round(se_f[-1], 3))
'''))
EX[13] = ("A case-control sample", "Uma amostra de caso-controle", R('''
# 1. ⟦Odds ratios and intercept of the case-control sample against the cohort|Razões de chances e intercepto da amostra de caso-controle contra a coorte⟧
print(np.exp(Mcc.params).round(3).to_dict())
print(round(M.params["Intercept"], 3), round(Mcc.params["Intercept"], 3))
'''))

SECTIONS = [
    ("5.1", "Introduction", "Introdução", "The committee asks ten questions; the data are read below.", "O comitê faz dez perguntas; os dados são lidos abaixo.", "load"),
    ("5.2", "Why a straight line fails for a yes-or-no outcome", "Por que uma reta falha para um desfecho do tipo sim ou não", "Why not fit the straight line of the previous chapters to a yes-or-no outcome?", "Por que não ajustar a reta dos capítulos anteriores a um desfecho do tipo sim ou não?", "s2"),
    ("5.3", "Odds, log odds, and the logistic model", "Chance, log da chance e o modelo logístico", "What does a logistic model estimate, and how is a coefficient read?", "O que um modelo logístico estima e como se lê um coeficiente?", "s3"),
    ("5.4", "Maximum likelihood", "Máxima verossimilhança", "How are the coefficients found?", "Como os coeficientes são encontrados?", "s4"),
    ("5.5", "Wald tests, likelihood-ratio tests, and intervals", "Testes de Wald, testes da razão de verossimilhanças e intervalos", "How are a coefficient tested and given an interval?", "Como se testa um coeficiente e se dá a ele um intervalo?", "s5"),
    ("5.6", "Adjustment, confounding, and non-collapsibility", "Ajuste, confusão e não colapsibilidade", "Is the association with rehabilitation referral distorted by who is referred, and can an odds ratio be read as a change in risk?", "A associação com o encaminhamento à reabilitação é distorcida por quem é encaminhado, e uma razão de chances pode ser lida como mudança de risco?", "s6"),
    ("5.7", "Interaction and the shape of the continuous predictors", "Interação e a forma dos preditores contínuos", "Are the effects the same for patients who live alone, and are the continuous predictors linear on the log odds scale?", "Os efeitos são os mesmos para pacientes que moram sozinhos, e os preditores contínuos são lineares na escala do log da chance?", "s7"),
    ("5.8", "Calibration, discrimination, and a new year of patients", "Calibração, discriminação e um novo ano de pacientes", "Does the model predict well, and does it still predict in 2024?", "O modelo prevê bem, e continua prevendo em 2024?", "s8"),
    ("5.9", "Separation, sparse data, and the number of events", "Separação, dados esparsos e o número de eventos", "Are there enough patients and events, and what happens when a group has none?", "Há pacientes e eventos suficientes, e o que acontece quando um grupo não tem nenhum?", "s9"),
    ("5.10", "Case-control sampling", "Amostragem de caso-controle", "Could a case-control sample have answered the same question?", "Uma amostra de caso-controle teria respondido à mesma pergunta?", "s10"),
    ("5.11", "Reporting a logistic model", "Relatar um modelo logístico", "What must the report of the model state?", "O que o relatório do modelo deve informar?", "s11"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch05" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 14):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
