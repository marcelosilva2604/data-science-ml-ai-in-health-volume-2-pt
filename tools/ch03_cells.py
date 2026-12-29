"""All code cells of the Chapter 3 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments,
output as plain sentences. Beginner-friendly Python: print with commas, round(), no f-strings, no helper functions.
The model: bmd ~ age (simple) and bmd ~ age + bmi + smoker + moderate + active (multiple); least squares by hand and with statsmodels."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 3 · Simple and Multiple Linear Regression: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the bone density clinic and the lumbar spine BMD of postmenopausal women, through the clinic's nine questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/bonedensity.csv`: 360 rows, one per woman, and seven columns: `woman_id`, `age`, `years_since_menopause`, `bmi`, `smoker` (1 or 0), `activity` (sedentary, moderate, or active) and `bmd` (lumbar spine bone mineral density, g/cm²).

**Model.** `bmd` is a linear function of the predictors plus an error with the same variance for every woman. The simple regression uses `age` only; the multiple regression adds `bmi`, `smoker` and two indicators of `activity` (sedentary is the reference). Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 3 · Regressão Linear Simples e Múltipla: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, o ambulatório de saúde óssea e a DMO da coluna lombar de mulheres na pós-menopausa, pelas nove perguntas do ambulatório. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/bonedensity.csv`: 360 linhas, uma por mulher, e sete colunas: `woman_id`, `age`, `years_since_menopause`, `bmi`, `smoker` (1 ou 0), `activity` (sedentary, moderate ou active) e `bmd` (densidade mineral óssea da coluna lombar, g/cm²).

**Modelo.** `bmd` é uma função linear dos preditores mais um erro de mesma variância para toda mulher. A regressão simples usa só `age`; a múltipla acrescenta `bmi`, `smoker` e duas indicadoras de `activity` (sedentary é a referência). Execute as células em ordem.
""")

FOOT = R("---\n*⟦Synthetic data (seed 5, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any bone health program.|Dados sintéticos (semente 5, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de qualquer programa de saúde óssea.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the bone density file: one row is one woman|Leia o arquivo de densidade óssea: uma linha é uma mulher⟧
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

df = pd.read_csv("data/bonedensity.csv")
age = df["age"].to_numpy(dtype=float)
bmd = df["bmd"].to_numpy(dtype=float)
n = len(df)

# 2. ⟦Indicators of activity (sedentary is the reference) and the other columns|Indicadoras de atividade (sedentária é a referência) e as demais colunas⟧
moderate = (df["activity"] == "moderate").to_numpy(dtype=float)
active = (df["activity"] == "active").to_numpy(dtype=float)
smoker = df["smoker"].to_numpy(dtype=float)
bmi = df["bmi"].to_numpy(dtype=float)
ysm = df["years_since_menopause"].to_numpy(dtype=float)

# 3. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Women:|Mulheres:⟧", n, "; ⟦smokers:|fumantes:⟧", int(smoker.sum()), "(", round(100 * smoker.mean(), 1), "%)")
print("⟦Activity:|Atividade:⟧", df["activity"].value_counts().to_dict())
print("⟦Age: mean|Idade: média⟧", round(age.mean(), 2), "⟦, standard deviation|, desvio padrão⟧", round(age.std(ddof=1), 2))
print("BMD: ⟦mean|média⟧", round(bmd.mean(), 4), "⟦, standard deviation|, desvio padrão⟧", round(bmd.std(ddof=1), 4), "⟦, minimum|, mínimo⟧", bmd.min(), "⟦, maximum|, máximo⟧", bmd.max())
''')

C["s3"] = R('''
# 1. ⟦Least squares by hand: sums of squares and products around the means|Mínimos quadrados à mão: somas de quadrados e produtos em torno das médias⟧
xbar = age.mean()
ybar = bmd.mean()
Sxx = ((age - xbar) ** 2).sum()
Sxy = ((age - xbar) * (bmd - ybar)).sum()

# 2. ⟦Slope and intercept|Inclinação e intercepto⟧
b1 = Sxy / Sxx
b0 = ybar - b1 * xbar
print("xbar =", round(xbar, 4), "; ybar =", round(ybar, 4), "; Sxx =", round(Sxx, 1), "; Sxy =", round(Sxy, 3))
print("⟦Slope:|Inclinação:⟧", round(b1, 6), "g/cm2 ⟦per year; intercept:|por ano; intercepto:⟧", round(b0, 4))

# 3. ⟦The slope is the correlation rescaled to the units of the two variables|A inclinação é a correlação reescalada para as unidades das duas variáveis⟧
r = np.corrcoef(age, bmd)[0, 1]
print("⟦Correlation:|Correlação:⟧", round(r, 4), "; r * sy / sx =", round(r * bmd.std(ddof=1) / age.std(ddof=1), 6))

# 4. ⟦Check against statsmodels|Confira com o statsmodels⟧
X1 = sm.add_constant(age)
fit1 = sm.OLS(bmd, X1).fit()
print("statsmodels:", fit1.params.round(6))
''')

C["s4"] = R('''
# 1. ⟦Fitted values at three ages|Valores ajustados em três idades⟧
for a in [50, 64, 80]:
    print("⟦Age|Idade⟧", a, ":", round(b0 + b1 * a, 4))

# 2. ⟦Ten years of age|Dez anos de idade⟧
print("⟦Difference in mean BMD per 10 years:|Diferença na DMO média por 10 anos:⟧", round(10 * b1, 4), "; ⟦as a share of the mean BMD:|como parcela da DMO média:⟧", round(100 * abs(10 * b1) / ybar, 1), "%")

# 3. ⟦Centering age at 64: the slope does not change, the intercept becomes the mean at 64|Centrando a idade em 64: a inclinação não muda, o intercepto vira a média aos 64⟧
fit_c = sm.OLS(bmd, sm.add_constant(age - 64)).fit()
print("⟦Intercept at 64:|Intercepto aos 64:⟧", round(fit_c.params[0], 5), "; ⟦slope:|inclinação:⟧", round(fit_c.params[1], 6))
''')

C["s5"] = R('''
# 1. ⟦Fitted values, residuals and the three sums of squares|Valores ajustados, resíduos e as três somas de quadrados⟧
fitted = b0 + b1 * age
resid = bmd - fitted
TSS = ((bmd - ybar) ** 2).sum()
RSS = (resid ** 2).sum()
ESS = ((fitted - ybar) ** 2).sum()
print("TSS =", round(TSS, 4), "; ESS =", round(ESS, 4), "; RSS =", round(RSS, 4), "; ESS + RSS - TSS =", round(ESS + RSS - TSS, 10))

# 2. ⟦Residual standard error, R-squared and adjusted R-squared|Erro padrão residual, R-quadrado e R-quadrado ajustado⟧
s = np.sqrt(RSS / (n - 2))
R2 = 1 - RSS / TSS
R2_adj = 1 - (RSS / (n - 2)) / (TSS / (n - 1))
print("⟦Residual standard error:|Erro padrão residual:⟧", round(s, 4), "; R2 =", round(R2, 4), "; ⟦adjusted R2 =|R2 ajustado =⟧", round(R2_adj, 4), "; r2 =", round(r ** 2, 4))
''')

C["s6"] = R('''
# 1. ⟦Standard error, t statistic and 95% confidence interval of the slope|Erro padrão, estatística t e intervalo de confiança de 95% da inclinação⟧
se_b1 = s / np.sqrt(Sxx)
t_b1 = b1 / se_b1
q = stats.t.ppf(0.975, n - 2)
print("⟦Standard error:|Erro padrão:⟧", round(se_b1, 5), "; t =", round(t_b1, 2), "; p =", float("%.2g" % (stats.t.sf(abs(t_b1), n - 2) * 2)))
print("⟦95% interval per year:|Intervalo de 95% por ano:⟧", round(b1 - q * se_b1, 5), "⟦to|a⟧", round(b1 + q * se_b1, 5))
print("⟦95% interval per decade:|Intervalo de 95% por década:⟧", round(10 * (b1 - q * se_b1), 3), "⟦to|a⟧", round(10 * (b1 + q * se_b1), 3))

# 2. ⟦Resampling check: 2,000 bootstrap samples of the 360 women|Verificação por reamostragem: 2.000 amostras bootstrap das 360 mulheres⟧
rng = np.random.default_rng(31)
slopes = []
for k in range(2000):
    i = rng.integers(0, n, n)
    xi = age[i]
    yi = bmd[i]
    slopes.append(((xi - xi.mean()) * (yi - yi.mean())).sum() / ((xi - xi.mean()) ** 2).sum())
print("⟦Bootstrap standard deviation of the slope:|Desvio padrão bootstrap da inclinação:⟧", round(np.std(slopes), 5), "; ⟦percentile interval:|intervalo percentílico:⟧", np.percentile(slopes, [2.5, 97.5]).round(5))

# 3. ⟦Interval for the mean and prediction interval at age 64 and 80|Intervalo da média e intervalo de predição aos 64 e 80 anos⟧
for a in [64, 80]:
    fv = b0 + b1 * a
    se_mean = s * np.sqrt(1 / n + (a - xbar) ** 2 / Sxx)
    se_new = s * np.sqrt(1 + 1 / n + (a - xbar) ** 2 / Sxx)
    print("⟦Age|Idade⟧", a, ": ⟦fit|ajuste⟧", round(fv, 4), "; ⟦mean:|média:⟧", round(fv - q * se_mean, 4), "⟦to|a⟧", round(fv + q * se_mean, 4), "; ⟦one woman:|uma mulher:⟧", round(fv - q * se_new, 4), "⟦to|a⟧", round(fv + q * se_new, 4))
''')

C["s7"] = R('''
# 1. ⟦F test of the regression: explained variation over residual variation|Teste F da regressão: variação explicada sobre variação residual⟧
F = (ESS / 1) / (RSS / (n - 2))
print("F =", round(F, 2), "⟦on 1 and|com 1 e⟧", n - 2, "⟦degrees of freedom; p =|graus de liberdade; p =⟧", float("%.2g" % stats.f.sf(F, 1, n - 2)), "; t^2 =", round(t_b1 ** 2, 2))
''')

C["s8"] = R('''
# 1. ⟦Crude difference between smokers and non-smokers, and what else differs|Diferença bruta entre fumantes e não fumantes, e o que mais difere⟧
print("⟦Mean BMD, smokers and non-smokers:|DMO média, fumantes e não fumantes:⟧", round(bmd[smoker == 1].mean(), 3), round(bmd[smoker == 0].mean(), 3))
print("⟦Mean age:|Idade média:⟧", round(age[smoker == 1].mean(), 1), round(age[smoker == 0].mean(), 1), "; BMI:", round(bmi[smoker == 1].mean(), 1), round(bmi[smoker == 0].mean(), 1), "; ⟦years since menopause:|anos desde a menopausa:⟧", round(ysm[smoker == 1].mean(), 1), round(ysm[smoker == 0].mean(), 1))

# 2. ⟦Multiple regression: age, BMI and smoking|Regressão múltipla: idade, IMC e tabagismo⟧
X3 = sm.add_constant(np.column_stack([age, bmi, smoker]))
fit3 = sm.OLS(bmd, X3).fit()
for name, b, lo, hi in zip(["intercept", "age", "bmi", "smoker"], fit3.params, fit3.conf_int()[:, 0], fit3.conf_int()[:, 1]):
    print(name, ":", round(b, 5), "( 95% CI", round(lo, 5), "⟦to|a⟧", round(hi, 5), ")")
print("R2 =", round(fit3.rsquared, 4), "; ⟦residual standard error =|erro padrão residual =⟧", round(np.sqrt(fit3.scale), 4))

# 3. ⟦The smoking coefficient as predictors are added|O coeficiente do tabagismo à medida que os preditores entram⟧
steps = [("⟦crude|bruto⟧", [smoker]), ("+ ⟦age|idade⟧", [smoker, age]), ("+ ⟦age, BMI|idade, IMC⟧", [smoker, age, bmi]), ("+ ⟦activity|atividade⟧", [smoker, age, bmi, moderate, active])]
for label, cols in steps:
    f = sm.OLS(bmd, sm.add_constant(np.column_stack(cols))).fit()
    print(label, ":", round(f.params[1], 4), "( 95% CI", round(f.conf_int()[1, 0], 4), "⟦to|a⟧", round(f.conf_int()[1, 1], 4), ")")

# 4. ⟦What "held fixed" means: BMI coefficient as a slope between residuals|O que é "mantido fixo": o coeficiente do IMC como inclinação entre resíduos⟧
others = sm.add_constant(np.column_stack([age, smoker, moderate, active]))
res_bmd = sm.OLS(bmd, others).fit().resid
res_bmi = sm.OLS(bmi, others).fit().resid
slope_rr = (res_bmi * res_bmd).sum() / (res_bmi ** 2).sum()
full = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))).fit()
print("⟦Residual-on-residual slope:|Inclinação resíduo sobre resíduo:⟧", round(slope_rr, 5), "; ⟦coefficient in the full model:|coeficiente no modelo completo:⟧", round(full.params[2], 5))
print("⟦Correlation of the residuals:|Correlação dos resíduos:⟧", round(np.corrcoef(res_bmi, res_bmd)[0, 1], 3), "; ⟦partial R2 =|R2 parcial =⟧", round(np.corrcoef(res_bmi, res_bmd)[0, 1] ** 2, 3))
''')

C["s9"] = R('''
# 1. ⟦The full model of the chapter: age, BMI, smoking and two activity indicators|O modelo completo do capítulo: idade, IMC, tabagismo e duas indicadoras de atividade⟧
Xf = sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))
full = sm.OLS(bmd, Xf).fit()
for name, b, lo, hi, p in zip(["intercept", "age", "bmi", "smoker", "moderate", "active"], full.params, full.conf_int()[:, 0], full.conf_int()[:, 1], full.pvalues):
    print(name, ":", round(b, 5), "( 95% CI", round(lo, 5), "⟦to|a⟧", round(hi, 5), "); p =", float("%.2g" % p))
print("R2 =", round(full.rsquared, 4), "; ⟦adjusted R2 =|R2 ajustado =⟧", round(full.rsquared_adj, 4), "; ⟦residual standard error =|erro padrão residual =⟧", round(np.sqrt(full.scale), 4), "; ⟦degrees of freedom =|graus de liberdade =⟧", int(full.df_resid))

# 2. ⟦Crude comparisons are special cases: t test of smoking and one-way ANOVA of activity|Comparações brutas são casos particulares: teste t do tabagismo e ANOVA de um fator da atividade⟧
tt = stats.ttest_ind(bmd[smoker == 1], bmd[smoker == 0], equal_var=True)
print("t ⟦test of smoking: t =|do tabagismo: t =⟧", round(tt.statistic, 3), "; p =", float("%.2g" % tt.pvalue))
sed = df["activity"] == "sedentary"
an = stats.f_oneway(bmd[sed], bmd[moderate == 1], bmd[active == 1])
print("ANOVA ⟦of activity: F =|da atividade: F =⟧", round(an.statistic, 3), "; p =", round(an.pvalue, 4))

# 3. ⟦Per decade and per five units of BMI, and per standard deviation|Por década, por cinco unidades de IMC e por desvio padrão⟧
print("⟦Per decade of age:|Por década de idade:⟧", round(10 * full.params[1], 3), "(", round(10 * full.conf_int()[1, 0], 3), "⟦to|a⟧", round(10 * full.conf_int()[1, 1], 3), "); ⟦per 5 units of BMI:|por 5 unidades de IMC:⟧", round(5 * full.params[2], 3), "(", round(5 * full.conf_int()[2, 0], 3), "⟦to|a⟧", round(5 * full.conf_int()[2, 1], 3), ")")
print("⟦Per standard deviation: age|Por desvio padrão: idade⟧", round(full.params[1] * age.std(ddof=1), 3), "; BMI", round(full.params[2] * bmi.std(ddof=1), 3))

# 4. ⟦One woman: sedentary smoker, age 70, BMI 24|Uma mulher: sedentária fumante, 70 anos, IMC 24⟧
new = np.array([[1, 70, 24, 1, 0, 0]])
pred = full.get_prediction(new).summary_frame(alpha=0.05)
print("⟦Fitted:|Ajustado:⟧", round(pred["mean"][0], 4), "; ⟦mean interval:|intervalo da média:⟧", round(pred["mean_ci_lower"][0], 4), "⟦to|a⟧", round(pred["mean_ci_upper"][0], 4), "; ⟦prediction interval:|intervalo de predição:⟧", round(pred["obs_ci_lower"][0], 4), "⟦to|a⟧", round(pred["obs_ci_upper"][0], 4))
print("⟦Non-smoker, same age, BMI and activity:|Não fumante, mesma idade, IMC e atividade:⟧", round(full.predict(np.array([[1, 70, 24, 0, 0, 0]]))[0], 4), "; ⟦moderately active non-smoker:|não fumante moderadamente ativa:⟧", round(full.predict(np.array([[1, 70, 24, 0, 1, 0]]))[0], 4))
''')

C["s10"] = R('''
# 1. ⟦Models fitted in sequence and the F test of each step|Modelos ajustados em sequência e o teste F de cada etapa⟧
sequence = [("age", [age]), ("+ BMI", [age, bmi]), ("+ smoking", [age, bmi, smoker]), ("+ activity (2)", [age, bmi, smoker, moderate, active]), ("+ ⟦years since menopause|anos desde a menopausa⟧", [age, ysm, bmi, smoker, moderate, active])]
previous = None
for label, cols in sequence:
    f = sm.OLS(bmd, sm.add_constant(np.column_stack(cols))).fit()
    line = label + ": R2 " + str(round(f.rsquared, 4)) + " ; ⟦adjusted|ajustado⟧ " + str(round(f.rsquared_adj, 4)) + " ; ⟦residual SE|EP residual⟧ " + str(round(np.sqrt(f.scale), 3))
    if previous is not None:
        q_df = int(previous.df_resid - f.df_resid)
        F_step = ((previous.ssr - f.ssr) / q_df) / (f.ssr / f.df_resid)
        line = line + " ; F " + str(round(F_step, 2)) + " (" + str(q_df) + ", " + str(int(f.df_resid)) + ") ; p = " + str(float("%.2g" % stats.f.sf(F_step, q_df, f.df_resid)))
    print(line)
    previous = f
    if label == "age":
        first = f
    if label == "+ activity (2)":
        big = f

# 2. ⟦The three variables added to age, as a set|As três variáveis acrescentadas à idade, como conjunto⟧
F_set = ((first.ssr - big.ssr) / 4) / (big.ssr / big.df_resid)
print("F =", round(F_set, 2), "⟦on 4 and|com 4 e⟧", int(big.df_resid), "⟦degrees of freedom; p =|graus de liberdade; p =⟧", float("%.2g" % stats.f.sf(F_set, 4, big.df_resid)))
''')

C["s11"] = R('''
# 1. ⟦Age and years since menopause: correlation and each one alone|Idade e anos desde a menopausa: correlação e cada uma sozinha⟧
print("⟦Correlation of age and years since menopause:|Correlação de idade e anos desde a menopausa:⟧", round(np.corrcoef(age, ysm)[0, 1], 3))
alone = sm.OLS(bmd, sm.add_constant(ysm)).fit()
print("⟦Years since menopause alone: slope|Anos desde a menopausa sozinha: inclinação⟧", round(alone.params[1], 5), "; R2 =", round(alone.rsquared, 4), "; ⟦age alone: slope|idade sozinha: inclinação⟧", round(b1, 5), "; R2 =", round(R2, 4))

# 2. ⟦Variance inflation factor: 1 / (1 - R2) of each predictor on the others|Fator de inflação da variância: 1 / (1 - R2) de cada preditor sobre os demais⟧
names = ["age", "ysm", "bmi", "smoker", "moderate", "active"]
cols = [age, ysm, bmi, smoker, moderate, active]
for j in range(6):
    rest = [c for k, c in enumerate(cols) if k != j]
    r2_j = sm.OLS(cols[j], sm.add_constant(np.column_stack(rest))).fit().rsquared
    print("VIF", names[j], ":", round(1 / (1 - r2_j), 2))

# 3. ⟦The age coefficient without and with years since menopause|O coeficiente da idade sem e com anos desde a menopausa⟧
without = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))).fit()
with_ysm = sm.OLS(bmd, sm.add_constant(np.column_stack([age, ysm, bmi, smoker, moderate, active]))).fit()
print("⟦Without: age|Sem: idade⟧", round(without.params[1], 5), "( SE", round(without.bse[1], 5), ")")
print("⟦With: age|Com: idade⟧", round(with_ysm.params[1], 5), "( SE", round(with_ysm.bse[1], 5), "; 95% CI", with_ysm.conf_int()[1].round(5), ") ; ⟦years since menopause|anos desde a menopausa⟧", round(with_ysm.params[2], 5), "( 95% CI", with_ysm.conf_int()[2].round(5), ")")
print("⟦Sum of the two coefficients:|Soma dos dois coeficientes:⟧", round(with_ysm.params[1] + with_ysm.params[2], 5), "; p ⟦of age with and without:|da idade com e sem:⟧", float("%.2g" % with_ysm.pvalues[1]), float("%.2g" % (stats.t.sf(abs(without.tvalues[1]), without.df_resid) * 2)))

# 4. ⟦Resampling check of the standard errors and of the correlation between the two coefficients|Verificação por reamostragem dos erros padrão e da correlação entre os dois coeficientes⟧
rng = np.random.default_rng(31)
pairs = []
for k in range(2000):
    i = rng.integers(0, n, n)
    Xi = sm.add_constant(np.column_stack([c[i] for c in cols]))
    bi = np.linalg.lstsq(Xi, bmd[i], rcond=None)[0]
    pairs.append([bi[1], bi[2]])
pairs = np.array(pairs)
print("⟦Bootstrap standard deviation: age|Desvio padrão bootstrap: idade⟧", round(pairs[:, 0].std(), 5), "; ⟦years since menopause|anos desde a menopausa⟧", round(pairs[:, 1].std(), 5), "; ⟦correlation:|correlação:⟧", round(np.corrcoef(pairs.T)[0, 1], 3))
''')

C["s12"] = R('''
# 1. ⟦What the report states: the model, the coefficients with intervals and units, crude and adjusted|O que o relatório declara: o modelo, os coeficientes com intervalos e unidades, bruto e ajustado⟧
print("⟦Model: bmd (g/cm2) on age (years), bmi (kg/m2), smoker (1 = current), moderate and active (reference: sedentary)|Modelo: bmd (g/cm2) sobre age (anos), bmi (kg/m2), smoker (1 = atual), moderate e active (referência: sedentary)⟧")
print("n =", n, "; R2 =", round(full.rsquared, 3), "; ⟦residual standard error =|erro padrão residual =⟧", round(np.sqrt(full.scale), 3), "; ⟦crude and adjusted smoking difference:|diferença bruta e ajustada do tabagismo:⟧", round(bmd[smoker == 1].mean() - bmd[smoker == 0].mean(), 3), round(full.params[3], 3))
''')

SECTIONS = [
    ("3.1", "Introduction", "Introdução", "The clinic asks nine questions; the data are read below.", "O ambulatório faz nove perguntas; os dados são lidos abaixo.", "load"),
    ("3.3", "The line and least squares", "A reta e os mínimos quadrados", "How much lower is the BMD for each additional year of age?", "Quanto a DMO é menor para cada ano a mais de idade?", "s3"),
    ("3.4", "Reading the slope and the intercept", "Lendo a inclinação e o intercepto", "What do the two numbers of the line mean, in units the clinic can use?", "O que significam os dois números da reta, em unidades que o ambulatório possa usar?", "s4"),
    ("3.5", "Residual standard error and R²", "Erro padrão residual e R²", "How far from the line does a woman's BMD fall, and how much of the variation does age account for?", "A que distância da reta cai a DMO de uma mulher, e quanto da variação a idade explica?", "s5"),
    ("3.6", "Inference on the coefficients", "Inferência sobre os coeficientes", "How sure is the clinic of the slope, and of the value of the line at a given age?", "Quão segura é a inclinação, e quão seguro é o valor da reta em uma dada idade?", "s6"),
    ("3.7", "The F test of the regression", "O teste F da regressão", "Is there any linear relationship between age and BMD at all?", "Existe alguma relação linear entre idade e DMO?", "s7"),
    ("3.8", "Multiple regression and adjustment", "Regressão múltipla e ajuste", "Do the differences by body mass index and by smoking remain after the women are compared at the same age?", "As diferenças por índice de massa corporal e por tabagismo permanecem quando as mulheres são comparadas na mesma idade?", "s8"),
    ("3.9", "Categorical predictors", "Preditores categóricos", "How do the three levels of physical activity compare?", "Como se comparam os três níveis de atividade física?", "s9"),
    ("3.10", "Comparing nested models", "Comparando modelos aninhados", "Do body mass index, smoking, and activity, taken together, improve on age alone, and does a further variable improve the model?", "IMC, tabagismo e atividade, em conjunto, melhoram o modelo só com a idade, e uma variável a mais melhora o modelo?", "s10"),
    ("3.11", "Collinearity and the variance inflation factor", "Colinearidade e o fator de inflação da variância", "Can age and years since menopause enter the same model?", "Idade e anos desde a menopausa podem entrar no mesmo modelo?", "s11"),
    ("3.12", "Reporting a regression", "Relatando uma regressão", "What must the report of a regression state?", "O que o relato de uma regressão deve informar?", "s12"),
]

EX = {}
EX[1] = ("Least squares by hand", "Mínimos quadrados à mão", R('''
# 1. ⟦Means and sums of squares and products|Médias e somas de quadrados e produtos⟧
xbar = age.mean()
ybar = bmd.mean()
Sxx = ((age - xbar) ** 2).sum()
Sxy = ((age - xbar) * (bmd - ybar)).sum()
b1 = Sxy / Sxx
b0 = ybar - b1 * xbar
print("xbar =", round(xbar, 4), "; ybar =", round(ybar, 4), "; Sxx =", round(Sxx, 2), "; Sxy =", round(Sxy, 3))
print("b1 =", round(b1, 6), "; b0 =", round(b0, 4), "; ⟦line at xbar:|reta em xbar:⟧", round(b0 + b1 * xbar, 4))
'''))
EX[2] = ("Centering age", "Centrando a idade", R('''
# 1. ⟦Refit with age measured from 64|Reajuste com a idade medida a partir dos 64⟧
fit_u = sm.OLS(bmd, sm.add_constant(age)).fit()
fit_c = sm.OLS(bmd, sm.add_constant(age - 64)).fit()
print("⟦Intercept, standard error:|Intercepto, erro padrão:⟧", round(fit_c.params[0], 5), round(fit_c.bse[0], 5), "⟦; uncentered:|; sem centrar:⟧", round(fit_u.params[0], 4), round(fit_u.bse[0], 5))
print("⟦Slope:|Inclinação:⟧", round(fit_c.params[1], 6), "; ⟦residual standard error:|erro padrão residual:⟧", round(np.sqrt(fit_c.scale), 4), "; R2:", round(fit_c.rsquared, 4))
'''))
EX[3] = ("Fitted values and a difference", "Valores ajustados e uma diferença", R('''
# 1. ⟦Fitted BMD at 50, 64 and 80, and the difference between ages 55 and 75|DMO ajustada aos 50, 64 e 80, e a diferença entre as idades 55 e 75⟧
fit_u = sm.OLS(bmd, sm.add_constant(age)).fit()
print([round(float(fit_u.params[0] + fit_u.params[1] * a), 4) for a in [50, 64, 80]])
print("⟦Difference between 55 and 75:|Diferença entre 55 e 75:⟧", round(20 * -fit_u.params[1], 4))
'''))
EX[4] = ("Residual standard error and R²", "Erro padrão residual e R²", R('''
# 1. ⟦Sums of squares, residual standard error and R-squared|Somas de quadrados, erro padrão residual e R-quadrado⟧
fit_u = sm.OLS(bmd, sm.add_constant(age)).fit()
TSS = ((bmd - bmd.mean()) ** 2).sum()
RSS = (fit_u.resid ** 2).sum()
ESS = TSS - RSS
r = np.corrcoef(age, bmd)[0, 1]
print("s =", round(np.sqrt(fit_u.scale), 4), "; R2 =", round(fit_u.rsquared, 4), "; ⟦adjusted:|ajustado:⟧", round(fit_u.rsquared_adj, 4))
print("TSS =", round(TSS, 4), "; ESS =", round(ESS, 4), "; RSS =", round(RSS, 4), "; r =", round(r, 4), "; r2 =", round(r ** 2, 4))
'''))
EX[5] = ("Standard error, t and F", "Erro padrão, t e F", R('''
# 1. ⟦Standard error, t, interval and F of the slope of age|Erro padrão, t, intervalo e F da inclinação da idade⟧
fit_u = sm.OLS(bmd, sm.add_constant(age)).fit()
print("se =", round(fit_u.bse[1], 6), "; t =", round(fit_u.tvalues[1], 3), "; ⟦interval:|intervalo:⟧", fit_u.conf_int()[1].round(5), "; F =", round(fit_u.fvalue, 3), "; t^2 =", round(fit_u.tvalues[1] ** 2, 3))
'''))
EX[6] = ("Interval for the mean and prediction interval", "Intervalo da média e intervalo de predição", R('''
# 1. ⟦Interval of the mean and prediction interval at age 64|Intervalo da média e intervalo de predição aos 64 anos⟧
fit_u = sm.OLS(bmd, sm.add_constant(age)).fit()
pred = fit_u.get_prediction(np.array([[1, 64]])).summary_frame(alpha=0.05)
print("⟦Fitted:|Ajustado:⟧", round(pred["mean"][0], 4), "; ⟦mean:|média:⟧", round(pred["mean_ci_lower"][0], 4), round(pred["mean_ci_upper"][0], 4), "; ⟦one woman:|uma mulher:⟧", round(pred["obs_ci_lower"][0], 4), round(pred["obs_ci_upper"][0], 4))
'''))
EX[7] = ("Bootstrap of the slope", "Bootstrap da inclinação", R('''
# 1. ⟦1,000 resamples of the 360 women, refit the line each time|1.000 reamostras das 360 mulheres, reajustando a reta a cada vez⟧
rng = np.random.default_rng(7)
slopes = []
for k in range(1000):
    i = rng.integers(0, n, n)
    xi = age[i]
    yi = bmd[i]
    slopes.append(((xi - xi.mean()) * (yi - yi.mean())).sum() / ((xi - xi.mean()) ** 2).sum())
print("⟦Standard deviation:|Desvio padrão:⟧", round(np.std(slopes), 5), "; ⟦percentile interval:|intervalo percentílico:⟧", np.percentile(slopes, [2.5, 97.5]).round(5))
'''))
EX[8] = ("BMI alone", "IMC sozinho", R('''
# 1. ⟦Simple regression of BMD on body mass index|Regressão simples da DMO sobre o índice de massa corporal⟧
fit_b = sm.OLS(bmd, sm.add_constant(bmi)).fit()
print("⟦Slope:|Inclinação:⟧", round(fit_b.params[1], 5), "; ⟦intercept:|intercepto:⟧", round(fit_b.params[0], 4), "; t =", round(fit_b.tvalues[1], 2), "; r =", round(np.corrcoef(bmi, bmd)[0, 1], 4), "; R2 =", round(fit_b.rsquared, 4))
'''))
EX[9] = ("The smoking difference as predictors are added", "A diferença do tabagismo à medida que os preditores entram", R('''
# 1. ⟦Crude and adjusted difference between smokers and non-smokers|Diferença bruta e ajustada entre fumantes e não fumantes⟧
for label, cols in [("⟦crude|bruta⟧", [smoker]), ("⟦age|idade⟧", [smoker, age]), ("⟦age, BMI|idade, IMC⟧", [smoker, age, bmi]), ("⟦age, BMI, activity|idade, IMC, atividade⟧", [smoker, age, bmi, moderate, active])]:
    f = sm.OLS(bmd, sm.add_constant(np.column_stack(cols))).fit()
    print(label, ":", round(f.params[1], 4), f.conf_int()[1].round(4))
print("⟦Share sedentary among smokers and non-smokers:|Parcela sedentária entre fumantes e não fumantes:⟧", round((df[df["smoker"] == 1]["activity"] == "sedentary").mean(), 3), round((df[df["smoker"] == 0]["activity"] == "sedentary").mean(), 3))
'''))
EX[10] = ("Another reference category", "Outra categoria de referência", R('''
# 1. ⟦Moderate activity as the reference: indicators for sedentary and active|Atividade moderada como referência: indicadoras de sedentária e ativa⟧
sedentary = (df["activity"] == "sedentary").to_numpy(dtype=float)
fit_r = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, sedentary, active]))).fit()
print("⟦Intercept:|Intercepto:⟧", round(fit_r.params[0], 4), "; ⟦sedentary:|sedentária:⟧", round(fit_r.params[4], 4), fit_r.conf_int()[4].round(4), "; ⟦active:|ativa:⟧", round(fit_r.params[5], 4), fit_r.conf_int()[5].round(4))
print("⟦Residual standard error:|Erro padrão residual:⟧", round(np.sqrt(fit_r.scale), 4), "; R2 =", round(fit_r.rsquared, 4), "; ⟦age coefficient:|coeficiente da idade:⟧", round(fit_r.params[1], 5))
'''))
EX[11] = ("Partial F for activity", "F parcial da atividade", R('''
# 1. ⟦Partial F test of the two indicators and the difference active - moderate|Teste F parcial das duas indicadoras e a diferença ativa - moderada⟧
small = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker]))).fit()
large = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))).fit()
F_p = ((small.ssr - large.ssr) / 2) / (large.ssr / large.df_resid)
print("F =", round(F_p, 2), "; p =", round(stats.f.sf(F_p, 2, large.df_resid), 4))
contrast = large.t_test(np.array([[0, 0, 0, 0, -1, 1]]))
print("⟦Active - moderate:|Ativa - moderada:⟧", round(float(contrast.effect[0]), 4), contrast.conf_int()[0].round(4))
'''))
EX[12] = ("Residual on residual", "Resíduo sobre resíduo", R('''
# 1. ⟦Residuals of BMD and of BMI after age, smoking and activity|Resíduos da DMO e do IMC após idade, tabagismo e atividade⟧
others = sm.add_constant(np.column_stack([age, smoker, moderate, active]))
res_bmd = sm.OLS(bmd, others).fit().resid
res_bmi = sm.OLS(bmi, others).fit().resid
full = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))).fit()
rr = np.corrcoef(res_bmi, res_bmd)[0, 1]
print("⟦Slope between residuals:|Inclinação entre resíduos:⟧", round((res_bmi * res_bmd).sum() / (res_bmi ** 2).sum(), 5), "; ⟦coefficient:|coeficiente:⟧", round(full.params[2], 5), "; ⟦partial R2:|R2 parcial:⟧", round(rr ** 2, 4), "; t^2/(t^2+df) =", round(full.tvalues[2] ** 2 / (full.tvalues[2] ** 2 + full.df_resid), 4))
'''))
EX[13] = ("One woman", "Uma mulher", R('''
# 1. ⟦Fitted value, interval of the mean and prediction interval for a sedentary smoker aged 70 with BMI 24|Valor ajustado, intervalo da média e de predição para uma sedentária fumante de 70 anos com IMC 24⟧
full = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))).fit()
pred = full.get_prediction(np.array([[1, 70, 24, 1, 0, 0]])).summary_frame(alpha=0.05)
print("⟦Fitted:|Ajustado:⟧", round(pred["mean"][0], 4), "; ⟦mean:|média:⟧", round(pred["mean_ci_lower"][0], 4), round(pred["mean_ci_upper"][0], 4), "; ⟦one woman:|uma mulher:⟧", round(pred["obs_ci_lower"][0], 4), round(pred["obs_ci_upper"][0], 4))
print("⟦Non-smoker, same age, BMI and activity:|Não fumante, mesma idade, IMC e atividade:⟧", round(full.predict(np.array([[1, 70, 24, 0, 0, 0]]))[0], 4))
'''))
EX[14] = ("VIF and standard errors", "VIF e erros padrão", R('''
# 1. ⟦VIF of the six predictors, and the standard error of age with and without years since menopause|VIF dos seis preditores e erro padrão da idade com e sem anos desde a menopausa⟧
names = ["age", "ysm", "bmi", "smoker", "moderate", "active"]
cols = [age, ysm, bmi, smoker, moderate, active]
for j in range(6):
    rest = [c for k, c in enumerate(cols) if k != j]
    print("VIF", names[j], ":", round(1 / (1 - sm.OLS(cols[j], sm.add_constant(np.column_stack(rest))).fit().rsquared), 2))
without = sm.OLS(bmd, sm.add_constant(np.column_stack([age, bmi, smoker, moderate, active]))).fit()
with_ysm = sm.OLS(bmd, sm.add_constant(np.column_stack([age, ysm, bmi, smoker, moderate, active]))).fit()
print("⟦Standard error of age: without|Erro padrão da idade: sem⟧", round(without.bse[1], 5), "; ⟦with|com⟧", round(with_ysm.bse[1], 5), "; ⟦ratio|razão⟧", round(with_ysm.bse[1] / without.bse[1], 2))
'''))


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch03" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 15):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
