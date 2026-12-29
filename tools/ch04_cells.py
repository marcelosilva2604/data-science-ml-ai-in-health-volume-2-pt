"""All code cells of the Chapter 4 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments,
output as plain sentences. Beginner-friendly Python: print with commas, round(), no f-strings, no helper functions (the backward elimination is written out in a loop).
The case: serum triglycerides (tg, mg/dL) of 421 adults of a lipid clinic; models with statsmodels formulas."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 4 · Regression Diagnostics, Interaction, and Variable Selection: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the lipid clinic and the serum triglycerides of 421 adults, through the clinic's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/lipids.csv`: 421 rows, one per patient, and eleven columns: `patient_id`, `sex`, `age`, `bmi`, `alcohol` (drinks per week), `diabetes`, `sleep_hours`, `coffee_cups`, `education_years`, `sbp` and `tg` (triglycerides, mg/dL).

**Models.** First `tg` on age, sex, BMI, alcohol and diabetes; then the log of `tg`, a squared term of BMI, the product of sex and alcohol, robust standard errors, and variable selection. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 4 · Diagnóstico de Regressão, Interação e Seleção de Variáveis: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, o ambulatório de lípides e os triglicerídeos séricos de 421 adultos, pelas perguntas do ambulatório. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/lipids.csv`: 421 linhas, uma por paciente, e onze colunas: `patient_id`, `sex`, `age`, `bmi`, `alcohol` (doses por semana), `diabetes`, `sleep_hours`, `coffee_cups`, `education_years`, `sbp` e `tg` (triglicerídeos, mg/dL).

**Modelos.** Primeiro `tg` sobre idade, sexo, IMC, álcool e diabetes; depois o log de `tg`, um termo quadrático do IMC, o produto de sexo e álcool, erros padrão robustos e seleção de variáveis. Execute as células em ordem.
""")

FOOT = R("---\n*⟦Synthetic data (seed 6, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any lipid program.|Dados sintéticos (semente 6, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de qualquer programa de lípides.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the lipid clinic file: one row is one patient|Leia o arquivo do ambulatório de lípides: uma linha é um paciente⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

df = pd.read_csv("data/lipids.csv")
df["male"] = (df["sex"] == "M").astype(int)
df["ltg"] = np.log(df["tg"])
df["bmic"] = df["bmi"] - 28
n = len(df)

# 2. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Patients:|Pacientes:⟧", n, "; ⟦men:|homens:⟧", int(df["male"].sum()), "; ⟦diabetes:|diabetes:⟧", int(df["diabetes"].sum()), "; ⟦no alcohol:|sem álcool:⟧", int((df["alcohol"] == 0).sum()))
print("TG: ⟦mean|média⟧", round(df["tg"].mean(), 1), ", ⟦standard deviation|desvio padrão⟧", round(df["tg"].std(), 1), ", ⟦median|mediana⟧", df["tg"].median(), ", ⟦range|faixa⟧", df["tg"].min(), "-", df["tg"].max())
print("TG >= 200:", int((df["tg"] >= 200).sum()), "; >= 500:", int((df["tg"] >= 500).sum()), "; ⟦skewness of TG and of log TG:|assimetria de TG e do log de TG:⟧", round(stats.skew(df["tg"]), 2), round(stats.skew(df["ltg"]), 2))
df["bmi_band"] = np.where(df["bmi"] < 25, "<25", np.where(df["bmi"] < 30, "25 to <30", ">=30"))
''')
C["s3"] = R('''
# 1. ⟦First model: TG in mg/dL on age, sex, BMI, alcohol and diabetes|Primeiro modelo: TG em mg/dL sobre idade, sexo, IMC, álcool e diabetes⟧
M0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit()
print("R2 =", round(M0.rsquared, 3), "; ⟦residual standard error =|erro padrão residual =⟧", round(np.sqrt(M0.scale), 1))
print(M0.params.round(2).to_dict())

# 2. ⟦Residuals: skewness, kurtosis, large standardized residuals, spread by BMI band|Resíduos: assimetria, curtose, resíduos padronizados grandes, dispersão por faixa de IMC⟧
infl = M0.get_influence()
standardized = infl.resid_studentized_internal
print("⟦Skewness:|Assimetria:⟧", round(stats.skew(M0.resid), 2), "; ⟦excess kurtosis:|curtose em excesso:⟧", round(stats.kurtosis(M0.resid), 1), "; |std. resid| > 3:", int((abs(standardized) > 3).sum()), "(⟦expected|esperado⟧", round(2 * stats.norm.sf(3) * n, 1), ")")
print("⟦Residual standard deviation by BMI band:|Desvio padrão dos resíduos por faixa de IMC:⟧", pd.Series(M0.resid).groupby(df["bmi_band"]).std().round(1).to_dict())

# 3. ⟦Leverage: the mean is p / n|Alavancagem: a média é p / n⟧
leverage = infl.hat_matrix_diag
print("⟦Mean leverage =|Alavancagem média =⟧", round(leverage.mean(), 5), "; p / n =", round(6 / n, 5), "; ⟦leverage > 2p/n:|alavancagem > 2p/n:⟧", int((leverage > 12 / n).sum()))
''')
C["s3b"] = R('''
# 1. ⟦The diagnostic plots of the first model: residuals against fitted values and the normal quantile plot|Os gráficos de diagnóstico do primeiro modelo: resíduos contra valores ajustados e gráfico de quantis normais⟧
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
axes[0].scatter(M0.fittedvalues, standardized, s=6, color="gray")
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_xlabel("⟦fitted value|valor ajustado⟧")
axes[0].set_ylabel("⟦standardized residual|resíduo padronizado⟧")
q = stats.probplot(standardized, dist="norm")
axes[1].scatter(q[0][0], q[0][1], s=6, color="gray")
axes[1].plot([-3, 3], [-3, 3], color="black", lw=0.8)
axes[1].set_xlabel("⟦normal quantile|quantil normal⟧")
axes[2].scatter(leverage, standardized, s=4 + 600 * infl.cooks_distance[0], color="lightgray", edgecolor="black", lw=0.3)
axes[2].set_xlabel("⟦leverage|alavancagem⟧")
plt.tight_layout()
plt.show()
''')
C["s4"] = R('''
# 1. ⟦Cook's distance: the five largest|Distância de Cook: as cinco maiores⟧
cook = infl.cooks_distance[0]
top = np.argsort(-cook)[:5]
for i in top:
    print("⟦patient|paciente⟧", df["patient_id"][i], ": TG", df["tg"][i], ", BMI", df["bmi"][i], ", ⟦standardized residual|resíduo padronizado⟧", round(standardized[i], 2), ", ⟦leverage|alavancagem⟧", round(leverage[i], 3), ", D =", round(cook[i], 3))
print("D > 4/n:", int((cook > 4 / n).sum()))

# 2. ⟦Refit without the five most influential patients|Reajuste sem os cinco pacientes mais influentes⟧
without = df.drop(index=top)
M0d = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", without).fit()
for name in ["age", "male", "bmi", "alcohol", "diabetes"]:
    print(name, ":", round(M0.params[name], 3), "→", round(M0d.params[name], 3))
''')
C["s5"] = R('''
# 1. ⟦Model for the log of triglycerides|Modelo para o log dos triglicerídeos⟧
M1 = smf.ols("ltg ~ age + male + bmi + alcohol + diabetes", df).fit()
infl1 = M1.get_influence()
print("R2 =", round(M1.rsquared, 3), "; ⟦residual standard error =|erro padrão residual =⟧", round(np.sqrt(M1.scale), 3))
print("⟦Skewness of the residuals:|Assimetria dos resíduos:⟧", round(stats.skew(M1.resid), 2), "; ⟦excess kurtosis:|curtose em excesso:⟧", round(stats.kurtosis(M1.resid), 2), "; |std. resid| > 3:", int((abs(infl1.resid_studentized_internal) > 3).sum()), "; ⟦largest Cook:|maior Cook:⟧", round(infl1.cooks_distance[0].max(), 3))
print("⟦Residual standard deviation by band:|Desvio padrão dos resíduos por faixa:⟧", pd.Series(M1.resid).groupby(df["bmi_band"]).std().round(3).to_dict())

# 2. ⟦Coefficients as ratios of geometric means, with 95% intervals|Coeficientes como razões de médias geométricas, com intervalos de 95%⟧
ci = M1.conf_int()
for name in ["age", "male", "bmi", "alcohol", "diabetes"]:
    print(name, ": ⟦coefficient|coeficiente⟧", round(M1.params[name], 4), "; ⟦ratio|razão⟧", round(np.exp(M1.params[name]), 3), "(", round(np.exp(ci.loc[name, 0]), 3), "⟦to|a⟧", round(np.exp(ci.loc[name, 1]), 3), ")")
print("⟦Ten years of age:|Dez anos de idade:⟧", round(np.exp(10 * M1.params["age"]), 3), "(", round(np.exp(10 * ci.loc["age", 0]), 3), "⟦to|a⟧", round(np.exp(10 * ci.loc["age", 1]), 3), ")")

# 3. ⟦Back-transformation: geometric mean and the smearing factor|Retransformação: média geométrica e o fator de smearing⟧
woman = pd.DataFrame({"age": [52], "male": [0], "bmi": [28.0], "alcohol": [3], "diabetes": [0]})
geometric = float(np.exp(M1.predict(woman))[0])
smearing = float(np.mean(np.exp(M1.resid)))
print("⟦Geometric mean:|Média geométrica:⟧", round(geometric, 1), "; ⟦smearing factor:|fator de smearing:⟧", round(smearing, 4), "; ⟦arithmetic mean:|média aritmética:⟧", round(geometric * smearing, 1), "; exp(s2/2) =", round(np.exp(M1.scale / 2), 4))
''')
C["s6"] = R('''
# 1. ⟦Mean residual of the straight-line model by BMI band|Resíduo médio do modelo de reta por faixa de IMC⟧
print(pd.Series(M1.resid).groupby(df["bmi_band"]).mean().round(3).to_dict())

# 2. ⟦Squared term of the centered BMI and its partial F test|Termo quadrático do IMC centrado e seu teste F parcial⟧
M2 = smf.ols("ltg ~ age + male + bmic + I(bmic**2) + alcohol + diabetes", df).fit()
F_sq = (M1.ssr - M2.ssr) / (M2.ssr / M2.df_resid)
print("R2:", round(M1.rsquared, 3), "→", round(M2.rsquared, 3), "; ⟦adjusted:|ajustado:⟧", round(M1.rsquared_adj, 3), "→", round(M2.rsquared_adj, 3), "; F =", round(F_sq, 1), "⟦on 1 and|com 1 e⟧", int(M2.df_resid), "; ⟦square coefficient:|coeficiente do quadrado:⟧", round(M2.params["I(bmic ** 2)"], 5), M2.conf_int().loc["I(bmic ** 2)"].round(5).to_list())

# 3. ⟦Ratio of triglycerides relative to BMI 28: square against straight line|Razão de triglicerídeos em relação ao IMC 28: quadrado contra reta⟧
for b in [22, 26, 32, 36, 40]:
    d = b - 28
    print("BMI", b, ":", round(np.exp(M2.params["bmic"] * d + M2.params["I(bmic ** 2)"] * d ** 2), 3), "⟦(straight line:|(reta:⟧", round(np.exp(M1.params["bmi"] * d), 3), ")")

# 4. ⟦Linear spline with knots at 25, 30 and 35|Spline linear com nós em 25, 30 e 35⟧
for k in [25, 30, 35]:
    df["h" + str(k)] = np.maximum(df["bmi"] - k, 0)
M2s = smf.ols("ltg ~ age + male + bmi + h25 + h30 + h35 + alcohol + diabetes", df).fit()
F_sp = ((M1.ssr - M2s.ssr) / 3) / (M2s.ssr / M2s.df_resid)
slopes = [M2s.params["bmi"], M2s.params["bmi"] + M2s.params["h25"], M2s.params["bmi"] + M2s.params["h25"] + M2s.params["h30"], M2s.params["bmi"] + M2s.params["h25"] + M2s.params["h30"] + M2s.params["h35"]]
print("⟦Slopes by segment:|Inclinações por segmento:⟧", [round(float(s), 3) for s in slopes], "; F =", round(F_sp, 1), "⟦on 3 and|com 3 e⟧", int(M2s.df_resid), "; ⟦adjusted R2:|R2 ajustado:⟧", round(M2s.rsquared_adj, 3))

# 5. ⟦Influence in the final model: the largest Cook's distance|Influência no modelo final: a maior distância de Cook⟧
formula = "ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes"
Mf = smf.ols(formula, df).fit()
inf_f = Mf.get_influence()
cook_f = inf_f.cooks_distance[0]
k = int(np.argmax(cook_f))
print("⟦Largest Cook's distance:|Maior distância de Cook:⟧", round(cook_f[k], 3), "; ⟦patient|paciente⟧", df["patient_id"][k], ": BMI", df["bmi"][k], ", TG", df["tg"][k], ", ⟦leverage|alavancagem⟧", round(inf_f.hat_matrix_diag[k], 3), ", ⟦standardized residual|resíduo padronizado⟧", round(inf_f.resid_studentized_internal[k], 2), "; ⟦next:|seguinte:⟧", round(np.sort(cook_f)[-2], 3))
print("⟦Fitted TG for this patient:|TG ajustado para este paciente:⟧", round(float(np.exp(Mf.fittedvalues[k]))))
Mw = smf.ols(formula, df[df["patient_id"] != 421]).fit()
for name in ["I(bmic ** 2)", "diabetes", "male:alcohol"]:
    print(name, ":", round(Mf.params[name], 5), "→ ⟦without patient 421:|sem o paciente 421:⟧", round(Mw.params[name], 5))
d40 = 12
print("⟦Ratio at BMI 40 against 28: with and without|Razão no IMC 40 contra 28: com e sem⟧", round(float(np.exp(Mf.params["bmic"] * d40 + Mf.params["I(bmic ** 2)"] * d40 ** 2)), 2), round(float(np.exp(Mw.params["bmic"] * d40 + Mw.params["I(bmic ** 2)"] * d40 ** 2)), 2))
''')
C["s7"] = R('''
# 1. ⟦Alcohol by sex|Álcool por sexo⟧
print("⟦Mean drinks, women and men:|Doses médias, mulheres e homens:⟧", round(df[df["male"] == 0]["alcohol"].mean(), 2), round(df[df["male"] == 1]["alcohol"].mean(), 2), "; ⟦share with none:|parcela sem nenhuma:⟧", round((df[df["male"] == 0]["alcohol"] == 0).mean(), 3), round((df[df["male"] == 1]["alcohol"] == 0).mean(), 3))

# 2. ⟦Model with the product of sex and alcohol|Modelo com o produto de sexo e álcool⟧
M3 = smf.ols("ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes", df).fit()
print("R2 =", round(M3.rsquared, 4), "; ⟦adjusted =|ajustado =⟧", round(M3.rsquared_adj, 4))
cov = M3.cov_params()
slope_w = M3.params["alcohol"]
slope_m = slope_w + M3.params["male:alcohol"]
se_m = np.sqrt(cov.loc["alcohol", "alcohol"] + cov.loc["male:alcohol", "male:alcohol"] + 2 * cov.loc["alcohol", "male:alcohol"])
q = stats.t.ppf(0.975, M3.df_resid)
print("⟦Slope of alcohol, women:|Inclinação do álcool, mulheres:⟧", round(slope_w, 5), "( 95% CI", round(slope_w - q * M3.bse["alcohol"], 4), "⟦to|a⟧", round(slope_w + q * M3.bse["alcohol"], 4), ") ; ⟦per ten drinks:|por dez doses:⟧", round(np.exp(10 * slope_w), 3))
print("⟦Slope of alcohol, men:|Inclinação do álcool, homens:⟧", round(slope_m, 5), "( 95% CI", round(slope_m - q * se_m, 4), "⟦to|a⟧", round(slope_m + q * se_m, 4), ") ; ⟦per ten drinks:|por dez doses:⟧", round(np.exp(10 * slope_m), 3))
print("⟦Interaction:|Interação:⟧", round(M3.params["male:alcohol"], 5), M3.conf_int().loc["male:alcohol"].round(4).to_list(), "; F =", round(M3.tvalues["male:alcohol"] ** 2, 2), "; p =", round(M3.pvalues["male:alcohol"], 3))
print("⟦Ratio men/women at no alcohol and at ten drinks:|Razão homens/mulheres sem álcool e com dez doses:⟧", round(np.exp(M3.params["male"]), 3), round(np.exp(M3.params["male"] + 10 * M3.params["male:alcohol"]), 3))
''')
C["s8"] = R('''
# 1. ⟦Spread of the residuals of the final model by BMI band|Dispersão dos resíduos do modelo final por faixa de IMC⟧
print(pd.Series(M3.resid).groupby(df["bmi_band"]).std().round(3).to_dict())

# 2. ⟦Standard errors: usual, HC0 and HC3|Erros padrão: usual, HC0 e HC3⟧
formula = "ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes"
for kind in ["nonrobust", "HC0", "HC3"]:
    m = smf.ols(formula, df).fit(cov_type=kind)
    print(kind, ":", {k: round(float(m.bse[k]), 5) for k in ["bmic", "I(bmic ** 2)", "alcohol", "male:alcohol", "male"]})
m3 = smf.ols(formula, df).fit(cov_type="HC3")
print("HC3 ⟦interval of the square:|intervalo do quadrado:⟧", m3.conf_int().loc["I(bmic ** 2)"].round(5).to_list(), "; ⟦interaction:|interação:⟧", m3.conf_int().loc["male:alcohol"].round(5).to_list())
m0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit(cov_type="HC3")
print("⟦First model, SE of BMI: usual|Primeiro modelo, EP do IMC: usual⟧", round(M0.bse["bmi"], 3), "; HC3", round(m0.bse["bmi"], 3))

# 3. ⟦Resampling check: 1,000 samples of the 421 patients|Verificação por reamostragem: 1.000 amostras dos 421 pacientes⟧
rng = np.random.default_rng(41)
boot = []
for k in range(1000):
    i = rng.integers(0, n, n)
    b = smf.ols(formula, df.iloc[i]).fit().params
    boot.append([b["I(bmic ** 2)"], b["male:alcohol"]])
boot = np.array(boot)
print("⟦Bootstrap standard deviation: square|Desvio padrão bootstrap: quadrado⟧", round(boot[:, 0].std(), 5), "; ⟦interaction|interação⟧", round(boot[:, 1].std(), 5), "; ⟦percentile interval of the interaction:|intervalo percentílico da interação:⟧", np.percentile(boot[:, 1], [2.5, 97.5]).round(4))

# 4. ⟦The same standard errors without patient 421, and the bootstrap by whether the resample contains him|Os mesmos erros padrão sem o paciente 421, e o bootstrap conforme a reamostra o contenha⟧
without = df[df["patient_id"] != 421]
for kind in ["nonrobust", "HC0", "HC3"]:
    m = smf.ols(formula, without).fit(cov_type=kind)
    print(kind, "⟦without 421:|sem o 421:⟧", round(float(m.bse["I(bmic ** 2)"]), 5))
m3w = smf.ols(formula, without).fit(cov_type="HC3")
print("HC3 ⟦interval of the square without 421:|intervalo do quadrado sem o 421:⟧", m3w.conf_int().loc["I(bmic ** 2)"].round(4).to_list())
rng = np.random.default_rng(41)
with_421 = []
without_421 = []
for k in range(1000):
    i = rng.integers(0, n, n)
    b = smf.ols(formula, df.iloc[i]).fit().params["I(bmic ** 2)"]
    if (df["patient_id"].to_numpy()[i] == 421).any():
        with_421.append(b)
    else:
        without_421.append(b)
print("⟦resamples with 421:|reamostras com o 421:⟧", len(with_421), "⟦mean|média⟧", round(np.mean(with_421), 5), "; ⟦without:|sem:⟧", len(without_421), "⟦mean|média⟧", round(np.mean(without_421), 5))
''')
C["s9"] = R('''
# 1. ⟦The eleven candidates in one model|As onze candidatas em um só modelo⟧
cand = ["age", "male", "bmic", "I(bmic**2)", "alcohol", "male:alcohol", "diabetes", "sleep_hours", "coffee_cups", "education_years", "sbp"]
full = smf.ols("ltg ~ " + " + ".join(cand), df).fit()
print("⟦Coefficients:|Coeficientes:⟧", len(full.params), "; ⟦patients per coefficient:|pacientes por coeficiente:⟧", round(n / len(full.params), 1))
print("⟦Sleep: coefficient|Sono: coeficiente⟧", round(full.params["sleep_hours"], 4), full.conf_int().loc["sleep_hours"].round(4).to_list(), "; p =", round(full.pvalues["sleep_hours"], 3))
print("⟦p < 0.05:|p < 0,05:⟧", [k for k in full.params.index if k != "Intercept" and full.pvalues[k] < 0.05])

# 2. ⟦Backward elimination at 0.05: remove the largest p until all are below 0.05|Eliminação retroativa a 0,05: remove o maior p até que todos fiquem abaixo de 0,05⟧
current = list(cand)
while True:
    m = smf.ols("ltg ~ " + " + ".join(current), df).fit()
    pv = m.pvalues.drop("Intercept")
    worst = pv.idxmax()
    if pv[worst] <= 0.05:
        break
    for c in current:
        if c.replace(" ", "") == worst.replace(" ", "") or (c == "I(bmic**2)" and worst == "I(bmic ** 2)"):
            current.remove(c)
            break
print("⟦Variables kept:|Variáveis mantidas:⟧", current)

# 3. ⟦How stable is the selection? 500 resamples|Quão estável é a seleção? 500 reamostras⟧
rng = np.random.default_rng(43)
counts = {c: 0 for c in cand}
for b in range(500):
    d = df.iloc[rng.integers(0, n, n)].reset_index(drop=True)
    cur = list(cand)
    while True:
        m = smf.ols("ltg ~ " + " + ".join(cur), d).fit()
        pv = m.pvalues.drop("Intercept")
        worst = pv.idxmax()
        if pv[worst] <= 0.05:
            break
        for c in cur:
            if c.replace(" ", "") == worst.replace(" ", "") or (c == "I(bmic**2)" and worst == "I(bmic ** 2)"):
                cur.remove(c)
                break
    for c in cur:
        counts[c] = counts[c] + 1
print({c: round(v / 500, 3) for c, v in counts.items()})

# 4. ⟦A pure-noise outcome: how often does at least one of the 11 predictors have p < 0.05?|Um desfecho de puro ruído: com que frequência pelo menos um dos 11 preditores tem p < 0,05?⟧
rng = np.random.default_rng(47)
X = df[["age", "male", "bmic", "alcohol", "diabetes", "sleep_hours", "coffee_cups", "education_years", "sbp"]].copy()
X["bmic2"] = X["bmic"] ** 2
X["ma"] = X["male"] * X["alcohol"]
Xc = sm.add_constant(X.to_numpy(dtype=float))
hit = 0
total = 0
for k in range(1000):
    noise = rng.normal(0, 1, n)
    p = sm.OLS(noise, Xc).fit().pvalues[1:]
    hit = hit + (p < 0.05).any()
    total = total + (p < 0.05).sum()
print("P(⟦at least one p < 0.05|pelo menos um p < 0,05⟧) =", hit / 1000, "; ⟦theory:|teoria:⟧", round(1 - 0.95 ** 11, 3), "; ⟦mean number below 0.05:|número médio abaixo de 0,05:⟧", total / 1000)
''')
C["s10"] = R('''
# 1. ⟦The final model with HC3 standard errors: ratios and intervals (normal distribution)|O modelo final com erros padrão HC3: razões e intervalos (distribuição normal)⟧
mh = smf.ols(formula, df).fit(cov_type="HC3")
names = list(mh.params.index)
V = mh.cov_params().to_numpy()
rows = [("age, 10 years", {"age": 10}), ("male, no alcohol", {"male": 1}), ("BMI, 28 to 29", {"bmic": 1, "I(bmic ** 2)": 1}), ("BMI squared", {"I(bmic ** 2)": 1}), ("alcohol, women", {"alcohol": 1}), ("alcohol, men", {"alcohol": 1, "male:alcohol": 1}), ("interaction", {"male:alcohol": 1}), ("diabetes", {"diabetes": 1})]
for label, weights in rows:
    c = np.array([weights.get(k, 0) for k in names], dtype=float)
    est = c @ mh.params.to_numpy()
    se = np.sqrt(c @ V @ c)
    print(label, ": ⟦coefficient|coeficiente⟧", round(est, 4), "; ⟦ratio|razão⟧", round(np.exp(est), 3), "(", round(np.exp(est - 1.96 * se), 3), "⟦to|a⟧", round(np.exp(est + 1.96 * se), 3), ") ; ⟦coefficient interval|intervalo do coeficiente⟧", round(est - 1.96 * se, 4), round(est + 1.96 * se, 4))
print("R2 =", round(mh.rsquared, 3), "; n =", n, "; ⟦coefficients:|coeficientes:⟧", len(names))
''')

SECTIONS = [
    ("4.1", "Introduction", "Introdução", "The clinic asks the following questions; the data are read below.", "O ambulatório faz as seguintes perguntas; os dados são lidos abaixo.", "load"),
    ("4.3", "Residuals, leverage, and Cook's distance", "Resíduos, alavancagem e distância de Cook", "Does a first model for triglycerides meet the assumptions?", "Um primeiro modelo para triglicerídeos cumpre os pressupostos?", ["s3", "s3b"]),
    ("4.4", "Influence", "Influência", "Do a few patients determine the result?", "Poucos pacientes determinam o resultado?", "s4"),
    ("4.5", "Transforming the outcome: the log of triglycerides", "Transformando o desfecho: o log dos triglicerídeos", "Does the log scale repair the model, and how are its coefficients read?", "A escala log repara o modelo, e como se leem seus coeficientes?", "s5"),
    ("4.6", "Nonlinear terms: squares and splines", "Termos não lineares: quadrados e splines", "Is the association with body mass index a straight line?", "A associação com o índice de massa corporal é uma reta?", "s6"),
    ("4.7", "Interaction", "Interação", "Is the association with alcohol the same in women and in men?", "A associação com o álcool é a mesma em mulheres e em homens?", "s7"),
    ("4.8", "Non-constant variance and robust standard errors", "Variância não constante e erros padrão robustos", "Can the standard errors be trusted when the spread of the errors is not constant?", "Os erros padrão merecem confiança quando a dispersão dos erros não é constante?", "s8"),
    ("4.9", "Model building: prespecification and the honest count of parameters", "Construção do modelo: pré-especificação e a contagem honesta de parâmetros", "How many variables should the model carry, and how should they be chosen?", "Quantas variáveis o modelo deve carregar, e como escolhê-las?", "s9"),
    ("4.10", "Reporting the final model", "Relatando o modelo final", "What must the report of the final model state?", "O que o relato do modelo final deve informar?", "s10"),
]

EX = {}
EX[1] = ("First model and residuals", "Primeiro modelo e resíduos", R('''
# 1. ⟦First model, residual summaries and spread by BMI band|Primeiro modelo, resumos dos resíduos e dispersão por faixa de IMC⟧
M0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit()
st = M0.get_influence().resid_studentized_internal
print("R2 =", round(M0.rsquared, 3), "; s =", round(np.sqrt(M0.scale), 1), "; ⟦skewness|assimetria⟧", round(stats.skew(M0.resid), 2), "; ⟦excess kurtosis|curtose em excesso⟧", round(stats.kurtosis(M0.resid), 1), "; |std| > 3:", int((abs(st) > 3).sum()))
print(pd.Series(M0.resid).groupby(df["bmi_band"]).std().round(1).to_dict(), df["bmi_band"].value_counts().sort_index().to_dict())
'''))
EX[2] = ("Leverage", "Alavancagem", R('''
# 1. ⟦Mean leverage and the patients above 2p/n|Alavancagem média e os pacientes acima de 2p/n⟧
M0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit()
lev = M0.get_influence().hat_matrix_diag
print("⟦mean|média⟧", round(lev.mean(), 5), "; p/n =", round(6 / n, 5), "; ⟦above 2p/n:|acima de 2p/n:⟧", int((lev > 12 / n).sum()))
print([(int(df["patient_id"][i]), round(float(lev[i]), 3)) for i in np.argsort(-lev) if lev[i] > 12 / n])
'''))
EX[3] = ("Cook's distance and the deletion formula", "Distância de Cook e a fórmula de exclusão", R('''
# 1. ⟦Cook's distance and the formula b - b(i) = (X'X)^-1 x_i e_i / (1 - h_i) for patient 106|Distância de Cook e a fórmula b - b(i) = (X'X)^-1 x_i e_i / (1 - h_i) para o paciente 106⟧
M0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit()
infl = M0.get_influence()
lev = infl.hat_matrix_diag
cook = infl.cooks_distance[0]
print([(int(df["patient_id"][i]), round(float(cook[i]), 3)) for i in np.argsort(-cook)[:5]])
i = int(np.where(df["patient_id"] == 106)[0][0])
X = sm.add_constant(df[["age", "male", "bmi", "alcohol", "diabetes"]].to_numpy(dtype=float))
change = np.linalg.inv(X.T @ X) @ X[i] * M0.resid.to_numpy()[i] / (1 - lev[i])
refit = M0.params.to_numpy() - smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df.drop(index=i)).fit().params.to_numpy()
print("⟦formula:|fórmula:⟧", change.round(4), "; ⟦refit:|reajuste:⟧", refit.round(4), "; ⟦largest difference:|maior diferença:⟧", np.abs(change - refit).max())
print("D =", round(M0.resid.to_numpy()[i] ** 2 / (6 * M0.scale) * lev[i] / (1 - lev[i]) ** 2, 4), "⟦against|contra⟧", round(float(cook[i]), 4))
'''))
EX[4] = ("Without the five most influential patients", "Sem os cinco pacientes mais influentes", R('''
# 1. ⟦Coefficients with and without patients 106, 351, 43, 413, 206|Coeficientes com e sem os pacientes 106, 351, 43, 413, 206⟧
M0 = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df).fit()
M0d = smf.ols("tg ~ age + male + bmi + alcohol + diabetes", df[~df["patient_id"].isin([106, 351, 43, 413, 206])]).fit()
for name in ["age", "male", "bmi", "alcohol", "diabetes"]:
    print(name, ":", round(M0.params[name], 2), "→", round(M0d.params[name], 2))
'''))
EX[5] = ("Ratios of the log model", "Razões do modelo log", R('''
# 1. ⟦Ratios with 95% intervals and skewness of the residuals|Razões com intervalos de 95% e assimetria dos resíduos⟧
M1 = smf.ols("ltg ~ age + male + bmi + alcohol + diabetes", df).fit()
ci = np.exp(M1.conf_int())
print({k: (round(float(np.exp(M1.params[k])), 3), round(float(ci.loc[k, 0]), 3), round(float(ci.loc[k, 1]), 3)) for k in ["age", "male", "bmi", "alcohol", "diabetes"]})
print("⟦skewness of the residuals:|assimetria dos resíduos:⟧", round(stats.skew(M1.resid), 2))
'''))
EX[6] = ("Smearing", "Smearing", R('''
# 1. ⟦Geometric mean, smearing factor and arithmetic mean|Média geométrica, fator de smearing e média aritmética⟧
M1 = smf.ols("ltg ~ age + male + bmi + alcohol + diabetes", df).fit()
woman = pd.DataFrame({"age": [52], "male": [0], "bmi": [28.0], "alcohol": [3], "diabetes": [0]})
gm = float(np.exp(M1.predict(woman))[0])
smear = float(np.mean(np.exp(M1.resid)))
print(round(gm, 1), round(smear, 4), round(gm * smear, 1), round(np.exp(M1.scale / 2), 4))
'''))
EX[7] = ("The squared term", "O termo quadrático", R('''
# 1. ⟦Test of the square and the ratios relative to BMI 28|Teste do quadrado e as razões em relação ao IMC 28⟧
M1 = smf.ols("ltg ~ age + male + bmi + alcohol + diabetes", df).fit()
M2 = smf.ols("ltg ~ age + male + bmic + I(bmic**2) + alcohol + diabetes", df).fit()
print("F =", round((M1.ssr - M2.ssr) / (M2.ssr / M2.df_resid), 1), "; ⟦coefficient|coeficiente⟧", round(M2.params["I(bmic ** 2)"], 5))
for b in [22, 32, 36, 40]:
    d = b - 28
    print(b, round(np.exp(M2.params["bmic"] * d + M2.params["I(bmic ** 2)"] * d ** 2), 2), round(np.exp(M1.params["bmi"] * d), 2))
'''))
EX[8] = ("The linear spline", "O spline linear", R('''
# 1. ⟦Slopes in the four segments|Inclinações nos quatro segmentos⟧
for k in [25, 30, 35]:
    df["h" + str(k)] = np.maximum(df["bmi"] - k, 0)
M1 = smf.ols("ltg ~ age + male + bmi + alcohol + diabetes", df).fit()
Ms = smf.ols("ltg ~ age + male + bmi + h25 + h30 + h35 + alcohol + diabetes", df).fit()
p = Ms.params
print([round(float(s), 3) for s in [p["bmi"], p["bmi"] + p["h25"], p["bmi"] + p["h25"] + p["h30"], p["bmi"] + p["h25"] + p["h30"] + p["h35"]]], "; F =", round(((M1.ssr - Ms.ssr) / 3) / (Ms.ssr / Ms.df_resid), 1), int(Ms.df_resid))
'''))
EX[9] = ("The interaction by sex", "A interação por sexo", R('''
# 1. ⟦Interaction model and separate models|Modelo com interação e modelos separados⟧
M3 = smf.ols("ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes", df).fit()
cov = M3.cov_params()
sw, sm_ = M3.params["alcohol"], M3.params["alcohol"] + M3.params["male:alcohol"]
se_m = np.sqrt(cov.loc["alcohol", "alcohol"] + cov.loc["male:alcohol", "male:alcohol"] + 2 * cov.loc["alcohol", "male:alcohol"])
q = stats.t.ppf(0.975, M3.df_resid)
print("⟦women:|mulheres:⟧", round(sw, 4), round(sw - q * M3.bse["alcohol"], 4), round(sw + q * M3.bse["alcohol"], 4), "; ⟦men:|homens:⟧", round(sm_, 4), round(sm_ - q * se_m, 4), round(sm_ + q * se_m, 4), "; ⟦interaction:|interação:⟧", round(M3.params["male:alcohol"], 4), M3.conf_int().loc["male:alcohol"].round(4).to_list())
for sex in [0, 1]:
    s = smf.ols("ltg ~ age + bmic + I(bmic**2) + alcohol + diabetes", df[df["male"] == sex]).fit()
    print("⟦separate model, male =|modelo separado, male =⟧", sex, ":", round(s.params["alcohol"], 4))
'''))
EX[10] = ("Usual, HC0 and HC3 standard errors", "Erros padrão usual, HC0 e HC3", R('''
# 1. ⟦Standard errors of four coefficients under three estimators|Erros padrão de quatro coeficientes sob três estimadores⟧
formula = "ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes"
for kind in ["nonrobust", "HC0", "HC3"]:
    m = smf.ols(formula, df).fit(cov_type=kind)
    print(kind, {k: round(float(m.bse[k]), 5) for k in ["I(bmic ** 2)", "male:alcohol", "alcohol", "bmic"]})
'''))
EX[11] = ("Bootstrap of the square and the interaction", "Bootstrap do quadrado e da interação", R('''
# 1. ⟦1,000 resamples of the 421 patients|1.000 reamostras dos 421 pacientes⟧
formula = "ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes"
rng = np.random.default_rng(41)
boot = []
for k in range(1000):
    b = smf.ols(formula, df.iloc[rng.integers(0, n, n)]).fit().params
    boot.append([b["I(bmic ** 2)"], b["male:alcohol"]])
boot = np.array(boot)
print(round(boot[:, 0].std(), 5), round(boot[:, 1].std(), 5))
'''))
EX[12] = ("All candidates and backward elimination", "Todas as candidatas e eliminação retroativa", R('''
# 1. ⟦Full model and backward elimination|Modelo completo e eliminação retroativa⟧
cand = ["age", "male", "bmic", "I(bmic**2)", "alcohol", "male:alcohol", "diabetes", "sleep_hours", "coffee_cups", "education_years", "sbp"]
full = smf.ols("ltg ~ " + " + ".join(cand), df).fit()
print([k for k in full.params.index if k != "Intercept" and full.pvalues[k] < 0.05], round(full.pvalues["male:alcohol"], 3), round(full.pvalues["alcohol"], 3))
current = list(cand)
while True:
    m = smf.ols("ltg ~ " + " + ".join(current), df).fit()
    pv = m.pvalues.drop("Intercept")
    worst = pv.idxmax()
    if pv[worst] <= 0.05:
        break
    for c in current:
        if c.replace(" ", "") == worst.replace(" ", "") or (c == "I(bmic**2)" and worst == "I(bmic ** 2)"):
            current.remove(c)
            break
print(current)
'''))
EX[13] = ("Stability of the selection", "Estabilidade da seleção", R('''
# 1. ⟦200 resamples, backward elimination in each|200 reamostras, eliminação retroativa em cada uma⟧
cand = ["age", "male", "bmic", "I(bmic**2)", "alcohol", "male:alcohol", "diabetes", "sleep_hours", "coffee_cups", "education_years", "sbp"]
rng = np.random.default_rng(44)
counts = {c: 0 for c in cand}
for b in range(200):
    d = df.iloc[rng.integers(0, n, n)].reset_index(drop=True)
    cur = list(cand)
    while True:
        m = smf.ols("ltg ~ " + " + ".join(cur), d).fit()
        pv = m.pvalues.drop("Intercept")
        worst = pv.idxmax()
        if pv[worst] <= 0.05:
            break
        for c in cur:
            if c.replace(" ", "") == worst.replace(" ", "") or (c == "I(bmic**2)" and worst == "I(bmic ** 2)"):
                cur.remove(c)
                break
    for c in cur:
        counts[c] = counts[c] + 1
print({c: round(v / 200 + 1e-9, 2) for c, v in counts.items()})
'''))
EX[14] = ("A pure-noise outcome", "Um desfecho de puro ruído", R('''
# 1. ⟦Pure noise regressed on the eleven candidates, 1,000 times|Puro ruído regredido sobre as onze candidatas, 1.000 vezes⟧
rng = np.random.default_rng(47)
X = df[["age", "male", "bmic", "alcohol", "diabetes", "sleep_hours", "coffee_cups", "education_years", "sbp"]].copy()
X["bmic2"] = X["bmic"] ** 2
X["ma"] = X["male"] * X["alcohol"]
Xc = sm.add_constant(X.to_numpy(dtype=float))
hit = 0
total = 0
for k in range(1000):
    p = sm.OLS(rng.normal(0, 1, n), Xc).fit().pvalues[1:]
    hit = hit + (p < 0.05).any()
    total = total + (p < 0.05).sum()
print(hit / 1000, total / 1000)
'''))
EX[15] = ("Influence in the final model", "Influência no modelo final", R('''
# 1. ⟦Cook's distance of the final model and the model without the most influential patient|Distância de Cook do modelo final e o modelo sem o paciente mais influente⟧
formula = "ltg ~ age + male + bmic + I(bmic**2) + alcohol + male:alcohol + diabetes"
Mf = smf.ols(formula, df).fit()
cook_f = Mf.get_influence().cooks_distance[0]
k = int(np.argmax(cook_f))
print(int(df["patient_id"][k]), round(float(cook_f[k]), 3))
Mw = smf.ols(formula, df.drop(index=k)).fit()
print(round(Mf.params["I(bmic ** 2)"], 5), round(Mw.params["I(bmic ** 2)"], 5), round(float(np.exp(Mf.params["bmic"] * 12 + Mf.params["I(bmic ** 2)"] * 144)), 2), round(float(np.exp(Mw.params["bmic"] * 12 + Mw.params["I(bmic ** 2)"] * 144)), 2))
for kind in ["nonrobust", "HC0", "HC3"]:
    print(kind, round(float(smf.ols(formula, df).fit(cov_type=kind).bse["I(bmic ** 2)"]), 5), round(float(smf.ols(formula, df.drop(index=k)).fit(cov_type=kind).bse["I(bmic ** 2)"]), 5))
'''))


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch04" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 16):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
