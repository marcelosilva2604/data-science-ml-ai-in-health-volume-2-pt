"""All code cells of the Chapter 10 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; the ANOVA estimator of the intraclass correlation, the shrinkage, the randomization test and the sample size are written out in loops.
The case: change in HbA1c at 6 months in 1,445 adults with type 2 diabetes in 30 primary care clinics, 15 of which started a nurse-led program."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 10 · Multilevel and Clustered Data: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the change in HbA1c in 1,445 adults in 30 clinics, through the committee's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/diabetes_clinics.csv`: 1,445 rows, one per patient, and seven columns: `patient_id`, `clinic` (1 to 30), `program` (1 if the clinic started the program), `age`, `hba1c_base`, `change` (HbA1c at 6 months minus baseline, in percentage points) and `controlled` (1 if HbA1c below 7.5% at 6 months). `data/truth.csv` holds the values used to build the file (used only where the chapter compares an estimate with its construction).

**Methods.** The intraclass correlation, the design effect, the cluster-level analysis, the cluster-robust standard errors, the random-intercept and random-slope models, the shrinkage, the generalized estimating equations, a random-intercept logistic model by Gauss-Hermite quadrature, a randomization test and the sample size are computed with `statsmodels`, `scipy` and loops. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 10 · Dados Multinível e Agrupados: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, a mudança da HbA1c em 1.445 adultos em 30 clínicas, pelas perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/diabetes_clinics.csv`: 1.445 linhas, uma por paciente, e sete colunas: `patient_id`, `clinic` (1 a 30), `program` (1 se a clínica iniciou o programa), `age`, `hba1c_base`, `change` (HbA1c aos 6 meses menos a basal, em pontos percentuais) e `controlled` (1 se HbA1c abaixo de 7,5% aos 6 meses). `data/truth.csv` guarda os valores usados para construir o arquivo (usado só onde o capítulo compara uma estimativa com sua construção).

**Métodos.** A correlação intraclasse, o efeito do delineamento, a análise no nível da clínica, os erros padrão robustos por conglomerado, os modelos de intercepto e de inclinação aleatórios, o encolhimento, as equações de estimação generalizadas, um modelo logístico de intercepto aleatório por quadratura de Gauss-Hermite, um teste de aleatorização e o tamanho da amostra são calculados com `statsmodels`, `scipy` e laços. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 11, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any diabetes program.|Dados sintéticos (semente 11, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de programa algum de diabetes.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the file: one row is one patient|Leia o arquivo: uma linha é um paciente⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats, optimize

d = pd.read_csv("data/diabetes_clinics.csv")
d["base_c"] = d["hba1c_base"] - 8.5
d["age10"] = (d["age"] - 58) / 10
truth = pd.read_csv("data/truth.csv")
n = len(d)
J = d["clinic"].nunique()
by_clinic = d.groupby("clinic")

# 2. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Patients:|Pacientes:⟧", n, "; ⟦clinics:|clínicas:⟧", J, "; ⟦patients per clinic: min, median, mean, max:|pacientes por clínica: mín, mediana, média, máx:⟧", by_clinic.size().min(), by_clinic.size().median(), round(by_clinic.size().mean(), 2), by_clinic.size().max())
print("⟦clinics with the program:|clínicas com o programa:⟧", int(by_clinic["program"].first().sum()), "; ⟦patients by program:|pacientes por programa:⟧", d.groupby("program").size().to_dict())
print("⟦age mean, sd:|idade média, dp:⟧", round(d["age"].mean(), 1), round(d["age"].std(), 1), "; ⟦baseline HbA1c mean, sd:|HbA1c basal média, dp:⟧", round(d["hba1c_base"].mean(), 2), round(d["hba1c_base"].std(), 2))
print("⟦change: mean, sd:|mudança: média, dp:⟧", round(d["change"].mean(), 3), round(d["change"].std(), 3), "; ⟦controlled:|controlados:⟧", int(d["controlled"].sum()), round(100 * d["controlled"].mean(), 1), "%")
print("⟦mean change by program:|mudança média por programa:⟧", d.groupby("program")["change"].mean().round(3).to_dict())
''')
C["s2"] = R('''
# 1. ⟦The ANOVA estimator of the intraclass correlation, unbalanced clusters|O estimador de ANOVA da correlação intraclasse, conglomerados desbalanceados⟧
clinic_mean = by_clinic["change"].mean()
nj = by_clinic.size()
grand = d["change"].mean()
ssb = (nj * (clinic_mean - grand) ** 2).sum()
ssw = ((d["change"] - by_clinic["change"].transform("mean")) ** 2).sum()
msb = ssb / (J - 1)
msw = ssw / (n - J)
n0 = (n - (nj ** 2).sum() / n) / (J - 1)
icc = (msb - msw) / (msb + (n0 - 1) * msw)
print("SSB", round(ssb, 2), ", SSW", round(ssw, 2), ", MSB", round(msb, 3), ", MSW", round(msw, 3), ", n0", round(n0, 2), ", ICC", round(icc, 4))
F = msb / msw
lower = (F / stats.f.ppf(0.975, J - 1, n - J) - 1) / (F / stats.f.ppf(0.975, J - 1, n - J) + n0 - 1)
upper = (F / stats.f.ppf(0.025, J - 1, n - J) - 1) / (F / stats.f.ppf(0.025, J - 1, n - J) + n0 - 1)
print("F =", round(F, 3), ", ⟦ICC 95% interval:|intervalo de 95% da ICC:⟧", round(lower, 3), "to", round(upper, 3))

# 2. ⟦The same quantity from the null random-intercept model (REML)|A mesma quantidade pelo modelo nulo de intercepto aleatório (REML)⟧
null_model = smf.mixedlm("change ~ 1", d, groups=d["clinic"]).fit(reml=True, method="powell")
tau2_null = float(null_model.cov_re.iloc[0, 0])
sigma2_null = float(null_model.scale)
print("tau2 =", round(tau2_null, 4), ", sigma2 =", round(sigma2_null, 4), ", ICC =", round(tau2_null / (tau2_null + sigma2_null), 4))

# 3. ⟦Design effect and effective sample size|Efeito do delineamento e tamanho efetivo da amostra⟧
m_bar = nj.mean()
deff = 1 + (m_bar - 1) * icc
print("⟦mean cluster size|tamanho médio do conglomerado⟧", round(m_bar, 2), ", DEFF =", round(deff, 3), ", ⟦effective n =|n efetivo =⟧", round(n / deff), "⟦of|de⟧", n, ", sqrt(DEFF) =", round(np.sqrt(deff), 3))

# 4. ⟦The intraclass correlation of the binary outcome on the linear scale|A correlação intraclasse do desfecho binário na escala linear⟧
p_clinic = by_clinic["controlled"].mean()
ssb_b = (nj * (p_clinic - d["controlled"].mean()) ** 2).sum()
ssw_b = ((d["controlled"] - by_clinic["controlled"].transform("mean")) ** 2).sum()
print("ICC ⟦controlled|controlado⟧ =", round(((ssb_b / (J - 1)) - (ssw_b / (n - J))) / ((ssb_b / (J - 1)) + (n0 - 1) * (ssw_b / (n - J))), 4))
''')
C["s3"] = R('''
# 1. ⟦The program effect when the clinics are ignored|O efeito do programa quando as clínicas são ignoradas⟧
ols = smf.ols("change ~ program", d).fit()
print("OLS: b =", round(ols.params["program"], 3), ", se =", round(ols.bse["program"], 4), ", CI", np.round(ols.conf_int().loc["program"].values, 3), ", p =", ols.pvalues["program"])

# 2. ⟦The same coefficient with cluster-robust standard errors|O mesmo coeficiente com erros padrão robustos por conglomerado⟧
ols_cl = smf.ols("change ~ program", d).fit(cov_type="cluster", cov_kwds={"groups": d["clinic"]})
print("⟦cluster-robust se =|erro padrão robusto =⟧", round(ols_cl.bse["program"], 4), ", CI", np.round(ols_cl.conf_int().loc["program"].values, 3), ", p =", round(ols_cl.pvalues["program"], 4), ", ⟦ratio to naive =|razão ao ingênuo =⟧", round(ols_cl.bse["program"] / ols.bse["program"], 3))
half29 = stats.t.ppf(0.975, J - 1) * ols_cl.bse["program"]
print("⟦cluster-robust, t reference with J - 1 = 29 df: 95% CI|robusto por conglomerado, referência t com J - 1 = 29 gl: IC de 95%⟧", round(ols_cl.params["program"] - half29, 3), "to", round(ols_cl.params["program"] + half29, 3), ", p =", round(2 * stats.t.sf(abs(ols_cl.params["program"] / ols_cl.bse["program"]), J - 1), 3))
''')
C["s4"] = R('''
# 1. ⟦Analysis of the 30 clinic means: a t-test between 15 and 15 clinics|Análise das 30 médias das clínicas: um teste t entre 15 e 15 clínicas⟧
clinic_table = by_clinic.agg(change=("change", "mean"), program=("program", "first"), size=("change", "size"), age=("age", "mean"))
a = clinic_table[clinic_table["program"] == 1]["change"]
b = clinic_table[clinic_table["program"] == 0]["change"]
se_diff = np.sqrt(a.var() / len(a) + b.var() / len(b))
df_welch = (a.var() / len(a) + b.var() / len(b)) ** 2 / ((a.var() / len(a)) ** 2 / (len(a) - 1) + (b.var() / len(b)) ** 2 / (len(b) - 1))
print("⟦clinic means: program, control:|médias das clínicas: programa, controle:⟧", round(a.mean(), 3), round(b.mean(), 3), ", ⟦difference|diferença⟧", round(a.mean() - b.mean(), 3), ", se =", round(se_diff, 4), ", df =", round(df_welch, 1), ", p =", round(stats.ttest_ind(a, b, equal_var=False).pvalue, 4))
print("⟦95% CI:|IC de 95%:⟧", round(a.mean() - b.mean() - stats.t.ppf(0.975, df_welch) * se_diff, 3), "to", round(a.mean() - b.mean() + stats.t.ppf(0.975, df_welch) * se_diff, 3))
print("⟦sd of clinic means, program and control:|dp das médias das clínicas, programa e controle:⟧", round(a.std(), 3), round(b.std(), 3))

# 2. ⟦Adjusted models: OLS, cluster-robust and random intercept|Modelos ajustados: MQO, robusto por conglomerado e intercepto aleatório⟧
ols_adj = smf.ols("change ~ program + base_c + age10", d).fit()
ols_adj_cl = smf.ols("change ~ program + base_c + age10", d).fit(cov_type="cluster", cov_kwds={"groups": d["clinic"]})
for name in ["program", "base_c", "age10"]:
    print(name, ": b =", round(ols_adj.params[name], 3), ", se =", round(ols_adj.bse[name], 4), ", ⟦cluster-robust se =|erro padrão robusto =⟧", round(ols_adj_cl.bse[name], 4), ", ⟦ratio =|razão =⟧", round(ols_adj_cl.bse[name] / ols_adj.bse[name], 2))
''')
C["s5"] = R('''
# 1. ⟦The random-intercept model, REML and ML|O modelo de intercepto aleatório, REML e ML⟧
ri = smf.mixedlm("change ~ program + base_c + age10", d, groups=d["clinic"]).fit(reml=True, method="powell")
ri_ml = smf.mixedlm("change ~ program + base_c + age10", d, groups=d["clinic"]).fit(reml=False, method="powell")
for name in ["Intercept", "program", "base_c", "age10"]:
    print(name, ": b =", round(ri.params[name], 3), ", se =", round(ri.bse[name], 4), ", CI", np.round(ri.conf_int().loc[name].values, 3), ", p =", round(ri.pvalues[name], 4))
tau2 = float(ri.cov_re.iloc[0, 0])
sigma2 = float(ri.scale)
print("REML: tau2 =", round(tau2, 4), ", sigma2 =", round(sigma2, 4), ", ⟦conditional ICC =|ICC condicional =⟧", round(tau2 / (tau2 + sigma2), 4), "; ML: tau2 =", round(float(ri_ml.cov_re.iloc[0, 0]), 4), ", sigma2 =", round(ri_ml.scale, 4))

# 2. ⟦Likelihood-ratio test of tau2 = 0, with the 50:50 mixture reference|Teste da razão de verossimilhanças de tau2 = 0, com a referência de mistura 50:50⟧
no_re = sm.OLS.from_formula("change ~ program + base_c + age10", d).fit()
lr = 2 * (ri_ml.llf - no_re.llf)
print("LR =", round(lr, 2), ", p (0.5 chi2 with 1 df) =", 0.5 * stats.chi2.sf(lr, 1))

# 3. ⟦A t reference with J - 2 = 28 degrees of freedom for the program coefficient|Uma referência t com J - 2 = 28 graus de liberdade para o coeficiente do programa⟧
half = stats.t.ppf(0.975, 28) * ri.bse["program"]
print("⟦program, 95% CI with t(28):|programa, IC de 95% com t(28):⟧", round(ri.params["program"] - half, 3), "to", round(ri.params["program"] + half, 3))
''')
C["s6"] = R('''
# 1. ⟦Empirical Bayes (shrunken) predictions of the clinic means, null model|Predições de Bayes empírico (encolhidas) das médias das clínicas, modelo nulo⟧
mu = float(null_model.fe_params.iloc[0])
size = clinic_table["size"].to_numpy()
raw = clinic_table["change"].to_numpy()
lam = tau2_null / (tau2_null + sigma2_null / size)
shrunk = mu + lam * (raw - mu)
print("lambda: ⟦min, max, mean:|mín, máx, média:⟧", round(lam.min(), 3), round(lam.max(), 3), round(lam.mean(), 3), "; ⟦sd of raw and shrunken means:|dp das médias brutas e encolhidas:⟧", round(raw.std(ddof=1), 3), round(shrunk.std(ddof=1), 3))
blup = np.array([null_model.random_effects[k].iloc[0] for k in sorted(null_model.random_effects)])
print("⟦largest difference from the software's random effects:|maior diferença dos efeitos aleatórios do programa:⟧", np.abs(blup - (shrunk - mu)).max())
order = np.argsort(size)
print("⟦5 smallest clinics: sizes, lambda:|5 menores clínicas: tamanhos, lambda:⟧", size[order[:5]], np.round(lam[order[:5]], 2), "; ⟦5 largest:|5 maiores:⟧", size[order[-5:]], np.round(lam[order[-5:]], 2))

# 2. ⟦Compare with the values used to build the file (known by construction)|Compare com os valores usados para construir o arquivo (conhecidos por construção)⟧
residual = d["change"] - ols_adj.params["base_c"] * d["base_c"] - ols_adj.params["age10"] * d["age10"]
adj_raw = residual.groupby(d["clinic"]).mean().to_numpy()
true_effect = -0.20 - 0.30 * truth["program"].to_numpy() + truth["u_true"].to_numpy()
adj_shrunk = adj_raw.mean() + lam * (adj_raw - adj_raw.mean())
print("RMSE ⟦raw:|bruta:⟧", round(np.sqrt(np.mean((adj_raw - adj_raw.mean() - (true_effect - true_effect.mean())) ** 2)), 3), ", ⟦shrunken:|encolhida:⟧", round(np.sqrt(np.mean((adj_shrunk - adj_shrunk.mean() - (true_effect - true_effect.mean())) ** 2)), 3))

# 3. ⟦Funnel limits for a clinic mean, without and with the variance between clinics|Limites do funil para a média de uma clínica, sem e com a variância entre clínicas⟧
out_without = (np.abs(raw - mu) > 1.96 * np.sqrt(sigma2_null / size)).sum()
out_with = (np.abs(raw - mu) > 1.96 * np.sqrt(sigma2_null / size + tau2_null)).sum()
print("⟦clinics outside the 95% limits without tau2:|clínicas fora dos limites de 95% sem tau2:⟧", out_without, "⟦of|de⟧", J, "; ⟦with tau2:|com tau2:⟧", out_with)
print("⟦outside the 99.8% limits (z = 3.09) without tau2:|fora dos limites de 99,8% (z = 3,09) sem tau2:⟧", (np.abs(raw - mu) > 3.09 * np.sqrt(sigma2_null / size)).sum())
for k in [13, 22, 28, 1, 27]:
    print("⟦clinic|clínica⟧", k + 1, ", n =", size[k], ", ⟦raw|bruta⟧", round(raw[k], 3), ", ⟦shrunken|encolhida⟧", round(shrunk[k], 3), ", lambda =", round(lam[k], 3))
''')
C["s7"] = R('''
# 1. ⟦Fixed effects for the clinics (only the within-clinic information)|Efeitos fixos para as clínicas (só a informação dentro da clínica)⟧
fixed = smf.ols("change ~ base_c + age10 + C(clinic)", d).fit()
print("⟦fixed-effects: age10, base_c:|efeitos fixos: age10, base_c:⟧", round(fixed.params["age10"], 3), round(fixed.bse["age10"], 3), round(fixed.params["base_c"], 3), round(fixed.bse["base_c"], 3), ", ⟦parameters:|parâmetros:⟧", len(fixed.params))

# 2. ⟦Within-between model: split each covariate into its clinic mean and the deviation from it|Modelo dentro-entre: separe cada covariável na média da clínica e no desvio dela⟧
d["age_bar"] = by_clinic["age10"].transform("mean")
d["age_w"] = d["age10"] - d["age_bar"]
d["base_bar"] = by_clinic["base_c"].transform("mean")
d["base_w"] = d["base_c"] - d["base_bar"]
wb = smf.mixedlm("change ~ program + base_w + base_bar + age_w + age_bar", d, groups=d["clinic"]).fit(reml=True, method="powell")
for name in ["program", "base_w", "base_bar", "age_w", "age_bar"]:
    print(name, ": b =", round(wb.params[name], 3), ", se =", round(wb.bse[name], 4), ", p =", round(wb.pvalues[name], 4))
diff_wb = wb.params["age_bar"] - wb.params["age_w"]
z_wb = diff_wb / np.sqrt(wb.bse["age_bar"] ** 2 + wb.bse["age_w"] ** 2)
print("⟦between minus within for age:|entre menos dentro para a idade:⟧", round(diff_wb, 3), ", z =", round(z_wb, 2), ", p =", round(2 * stats.norm.sf(abs(z_wb)), 4))
''')
C["s8"] = R('''
# 1. ⟦Random slope for baseline HbA1c, ML, and the likelihood-ratio test|Inclinação aleatória da HbA1c basal, ML, e o teste da razão de verossimilhanças⟧
slope = smf.mixedlm("change ~ program + base_c + age10", d, groups=d["clinic"], re_formula="~base_c").fit(reml=False, method="powell")
inter = smf.mixedlm("change ~ program + base_c + age10", d, groups=d["clinic"]).fit(reml=False, method="powell")
lr_slope = 2 * (slope.llf - inter.llf)
print("⟦log-likelihood slope model, intercept model:|log-verossimilhança do modelo de inclinação, do de intercepto:⟧", round(slope.llf, 2), round(inter.llf, 2), ", LR =", round(lr_slope, 2))
print("p (chi2, 2 df) =", round(stats.chi2.sf(lr_slope, 2), 4), ", p (0.5 chi2_1 + 0.5 chi2_2) =", round(0.5 * stats.chi2.sf(lr_slope, 1) + 0.5 * stats.chi2.sf(lr_slope, 2), 4))
cov_re = np.asarray(slope.cov_re)
print("⟦covariance of the random effects:|covariância dos efeitos aleatórios:⟧", np.round(cov_re, 4).tolist(), ", sigma2 =", round(slope.scale, 4))
print("⟦sd of the slope:|dp da inclinação:⟧", round(np.sqrt(cov_re[1, 1]), 3), ", ⟦correlation intercept-slope:|correlação intercepto-inclinação:⟧", round(cov_re[0, 1] / np.sqrt(cov_re[0, 0] * cov_re[1, 1]), 3))
print("⟦fixed slope of baseline, program:|inclinação fixa da basal, programa:⟧", round(slope.params["base_c"], 3), round(slope.bse["base_c"], 4), round(slope.params["program"], 3), round(slope.bse["program"], 4))
slopes = [slope.params["base_c"] + r.iloc[1] for r in slope.random_effects.values()]
print("⟦clinic-specific slopes, range:|inclinações específicas das clínicas, faixa:⟧", round(min(slopes), 3), "to", round(max(slopes), 3))
''')
C["s9"] = R('''
# 1. ⟦Logistic regression for controlled, ignoring clinics and with cluster-robust errors|Regressão logística para controlado, ignorando as clínicas e com erros robustos por conglomerado⟧
logit = smf.logit("controlled ~ program + base_c + age10", d).fit(disp=0)
logit_cl = smf.logit("controlled ~ program + base_c + age10", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["clinic"]})
for name in ["program", "base_c", "age10"]:
    print(name, ": OR =", round(np.exp(logit.params[name]), 3), ", se(log) =", round(logit.bse[name], 4), ", ⟦cluster-robust se =|erro padrão robusto =⟧", round(logit_cl.bse[name], 4))

# 2. ⟦GEE with an exchangeable working correlation (marginal model)|GEE com correlação de trabalho permutável (modelo marginal)⟧
gee = smf.gee("controlled ~ program + base_c + age10", "clinic", d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
for name in ["program", "base_c", "age10"]:
    print("GEE", name, ": OR =", round(np.exp(gee.params[name]), 3), ", se(log) =", round(gee.bse[name], 4), ", CI", np.round(np.exp(gee.conf_int().loc[name].values), 3), ", p =", round(gee.pvalues[name], 4))
print("⟦working correlation:|correlação de trabalho:⟧", round(float(gee.cov_struct.dep_params), 4))

# 3. ⟦Random-intercept logistic model by maximum likelihood, 80-point Gauss-Hermite quadrature|Modelo logístico de intercepto aleatório por máxima verossimilhança, quadratura de Gauss-Hermite de 80 pontos⟧
X_mat = np.column_stack([np.ones(n), d["program"], d["base_c"], d["age10"]])
y_bin = d["controlled"].to_numpy()
clinic_idx = d["clinic"].to_numpy() - 1
nodes, weights = np.polynomial.hermite.hermgauss(80)

def neg_loglik(par):
    beta = par[:4]
    sd_u = np.exp(par[4])
    eta = X_mat @ beta
    total = 0.0
    for j in range(J):
        rows = clinic_idx == j
        e = eta[rows][:, None] + np.sqrt(2) * sd_u * nodes[None, :]
        yy = y_bin[rows][:, None]
        log_p = (yy * (-np.logaddexp(0, -e)) + (1 - yy) * (-np.logaddexp(0, e))).sum(axis=0)
        total = total + np.log((weights / np.sqrt(np.pi) * np.exp(log_p)).sum())
    return -total

fit_glmm = optimize.minimize(neg_loglik, np.r_[logit.params.values, np.log(0.5)], method="BFGS")
sd_u = np.exp(fit_glmm.x[4])
print("GLMM: ⟦log-likelihood =|log-verossimilhança =⟧", round(-fit_glmm.fun, 3), ", ⟦sd of the random intercept =|dp do intercepto aleatório =⟧", round(sd_u, 3))
for i, name in enumerate(["Intercept", "program", "base_c", "age10"]):
    print("GLMM", name, ": b =", round(fit_glmm.x[i], 3), ", OR =", round(np.exp(fit_glmm.x[i]), 3))

# 4. ⟦Standard errors from a numerical Hessian, and the test of no random effect|Erros padrão por Hessiana numérica, e o teste de ausência de efeito aleatório⟧
h = 1e-4
hess = np.zeros((5, 5))
for i in range(5):
    for k in range(5):
        ei = np.zeros(5)
        ek = np.zeros(5)
        ei[i] = h
        ek[k] = h
        hess[i, k] = (neg_loglik(fit_glmm.x + ei + ek) - neg_loglik(fit_glmm.x + ei - ek) - neg_loglik(fit_glmm.x - ei + ek) + neg_loglik(fit_glmm.x - ei - ek)) / (4 * h * h)
print("⟦standard errors (intercept, program, base_c, age10, log sd):|erros padrão (intercepto, programa, base_c, age10, log dp):⟧", np.round(np.sqrt(np.diag(np.linalg.inv(hess))), 4))
no_re_fit = optimize.minimize(lambda p: neg_loglik(np.r_[p, np.log(1e-3)]), logit.params.values, method="BFGS")
lr_glmm = 2 * (no_re_fit.fun - fit_glmm.fun)
print("LR ⟦for no random effect =|para ausência de efeito aleatório =⟧", round(lr_glmm, 2), ", p =", 0.5 * stats.chi2.sf(lr_glmm, 1))

# 5. ⟦Attenuation of the marginal coefficient: 1 / sqrt(1 + 0.346 sd^2), for baseline HbA1c|Atenuação do coeficiente marginal: 1 / raiz(1 + 0,346 dp^2), para a HbA1c basal⟧
c2 = (16 * np.sqrt(3) / (15 * np.pi)) ** 2
print("⟦predicted ratio:|razão prevista:⟧", round(1 / np.sqrt(1 + c2 * sd_u ** 2), 3), ", ⟦ratio of the ordinary logistic to the conditional coefficient, base_c, age10, program:|razão da logística comum ao coeficiente condicional, base_c, age10, programa:⟧", round(logit.params["base_c"] / fit_glmm.x[2], 3), round(logit.params["age10"] / fit_glmm.x[3], 3), round(logit.params["program"] / fit_glmm.x[1], 3), ", GEE ⟦exchangeable|permutável⟧:", round(gee.params["base_c"] / fit_glmm.x[2], 3), round(gee.params["program"] / fit_glmm.x[1], 3))
print("⟦latent-scale ICC:|ICC na escala latente:⟧", round(sd_u ** 2 / (sd_u ** 2 + np.pi ** 2 / 3), 4))
''')
C["s10"] = R('''
# 1. ⟦Randomization test on the clinic means: permute which 15 clinics got the program|Teste de aleatorização nas médias das clínicas: permute quais 15 clínicas receberam o programa⟧
observed = clinic_table[clinic_table["program"] == 1]["change"].mean() - clinic_table[clinic_table["program"] == 0]["change"].mean()
rng = np.random.default_rng(2024)
labels = clinic_table["program"].to_numpy()
means = clinic_table["change"].to_numpy()
perm = np.empty(20000)
for i in range(20000):
    shuffled = rng.permutation(labels)
    perm[i] = means[shuffled == 1].mean() - means[shuffled == 0].mean()
X_adj = np.column_stack([np.ones(n), d["program"], d["base_c"], d["age10"]])
y_adj = d["change"].to_numpy()
adj_obs = np.linalg.lstsq(X_adj, y_adj, rcond=None)[0][1]
clinic_of = d["clinic"].to_numpy() - 1
rng_adj = np.random.default_rng(2026)
perm_adj = np.empty(20000)
for i in range(20000):
    shuffled = rng_adj.permutation(labels)
    X_perm = X_adj.copy()
    X_perm[:, 1] = shuffled[clinic_of]
    perm_adj[i] = np.linalg.lstsq(X_perm, y_adj, rcond=None)[0][1]
print("⟦adjusted program coefficient, refitted in each permutation: coefficient, p, sd:|coeficiente ajustado do programa, reajustado em cada permutação: coeficiente, p, dp:⟧", round(adj_obs, 4), round(np.mean(np.abs(perm_adj) >= abs(adj_obs) - 1e-12), 4), round(perm_adj.std(), 3))
print("⟦observed difference:|diferença observada:⟧", round(observed, 4), ", ⟦randomization p (two-sided) =|p de aleatorização (bilateral) =⟧", round(np.mean(np.abs(perm) >= abs(observed) - 1e-12), 4), ", ⟦sd of the permutation distribution:|dp da distribuição de permutação:⟧", round(perm.std(), 4))

# 2. ⟦Sample size: clinics per arm to detect 0.30 points, variance components of the random-intercept model|Tamanho da amostra: clínicas por braço para detectar 0,30 ponto, componentes de variância do modelo de intercepto aleatório⟧
z = 1.959964 + 0.841621
total_var = tau2 + sigma2
icc_model = tau2 / total_var
n_individual = 2 * z ** 2 * total_var / 0.30 ** 2
print("tau2 =", round(tau2, 4), ", sigma2 =", round(sigma2, 4), ", ICC =", round(icc_model, 4), ", ⟦patients per arm if individually randomized:|pacientes por braço se aleatorizados individualmente:⟧", round(n_individual, 1))
for m in [20, 48, 100, 1000]:
    deff_m = 1 + (m - 1) * icc_model
    k_arm = 2 * z ** 2 * (tau2 + sigma2 / m) / 0.30 ** 2
    print("m =", m, ", DEFF =", round(deff_m, 2), ", ⟦patients per arm =|pacientes por braço =⟧", round(n_individual * deff_m), ", ⟦clinics per arm =|clínicas por braço =⟧", round(k_arm, 1), "->", int(np.ceil(k_arm)))
print("⟦floor of clinics per arm when the clinic size grows:|piso de clínicas por braço quando o tamanho da clínica cresce:⟧", round(2 * z ** 2 * tau2 / 0.30 ** 2, 2))
se_arm = np.sqrt(2 * (tau2 + sigma2 / 48) / 15)
print("⟦15 clinics per arm of 48 patients: se of the difference|15 clínicas por braço de 48 pacientes: erro padrão da diferença⟧", round(se_arm, 4), ", ⟦power for 0.30 =|poder para 0,30 =⟧", round(stats.norm.cdf(0.30 / se_arm - 1.959964), 3), ", ⟦minimal detectable difference at 80% =|menor diferença detectável com 80% =⟧", round(z * se_arm, 3))
''')
C["s11"] = R('''
# 1. ⟦The age-change association at three levels|A associação idade-mudança em três níveis⟧
total = smf.ols("change ~ age10", d).fit()
within = smf.ols("change ~ age10 + C(clinic)", d).fit()
between = smf.ols("change ~ I((age - 58) / 10)", clinic_table).fit()
print("⟦patients, ignoring the clinic: slope per 10 years|pacientes, ignorando a clínica: inclinação por 10 anos⟧", round(total.params["age10"], 3), round(total.bse["age10"], 4))
print("⟦within clinics (clinic fixed effects):|dentro das clínicas (efeitos fixos de clínica):⟧", round(within.params["age10"], 3), round(within.bse["age10"], 4))
print("⟦between the 30 clinic means:|entre as 30 médias das clínicas:⟧", round(between.params.iloc[1], 3), round(between.bse.iloc[1], 4), ", p =", round(between.pvalues.iloc[1], 4), ", r =", round(np.corrcoef(clinic_table["age"], clinic_table["change"])[0, 1], 3))
between_adj = smf.ols("change ~ I((age - 58) / 10) + program", clinic_table).fit()
print("⟦between the clinic means, adjusted for the program:|entre as médias das clínicas, ajustada pelo programa:⟧", round(between_adj.params.iloc[1], 3), round(between_adj.bse.iloc[1], 3), ", p =", round(between_adj.pvalues.iloc[1], 3))
print("⟦mixed model: within and between coefficients of age:|modelo misto: coeficientes dentro e entre da idade:⟧", round(wb.params["age_w"], 3), round(wb.params["age_bar"], 3))
''')
C["s12"] = R('''
# 1. ⟦The table of the report: the program effect by method, with its 95% interval|A tabela do relatório: o efeito do programa por método, com o intervalo de 95%⟧
ci_ols = ols.conf_int().loc["program"].values
ci_cl = ols_cl.conf_int().loc["program"].values
half_t = stats.t.ppf(0.975, df_welch) * se_diff
ci_ri = ri.conf_int().loc["program"].values
ci_t28 = np.array([ri.params["program"] - stats.t.ppf(0.975, 28) * ri.bse["program"], ri.params["program"] + stats.t.ppf(0.975, 28) * ri.bse["program"]])
rows = [("OLS ⟦ignoring clinics|ignorando clínicas⟧", ols.params["program"], ci_ols), ("OLS ⟦cluster-robust|robusto por conglomerado⟧", ols_cl.params["program"], ci_cl),
        ("⟦clinic means (Welch)|médias das clínicas (Welch)⟧", a.mean() - b.mean(), np.array([a.mean() - b.mean() - half_t, a.mean() - b.mean() + half_t])), ("⟦random intercept (adjusted)|intercepto aleatório (ajustado)⟧", ri.params["program"], ci_ri), ("⟦random intercept, t on 28 df|intercepto aleatório, t com 28 gl⟧", ri.params["program"], ci_t28)]
for label, est, ci in rows:
    print(label, ": ", round(est, 3), "(", round(ci[0], 3), "to", round(ci[1], 3), ")")
''')

EX = {}
def ex(k, en, pt, code): EX[k] = (en, pt, R(code))
ex(1, "Clinic sizes and raw summaries", "Tamanhos das clínicas e resumos brutos", '''
# 1. ⟦Clinic sizes, patients by program, mean change by program|Tamanhos das clínicas, pacientes por programa, mudança média por programa⟧
print(by_clinic.size().describe().round(1).to_dict(), d.groupby("program").size().to_dict(), d.groupby("program")["change"].mean().round(3).to_dict())
''')
ex(2, "ANOVA estimator of the intraclass correlation", "Estimador de ANOVA da correlação intraclasse", '''
# 1. ⟦SSB, SSW, mean squares, n0, ICC and F (cell of Section 10.2)|SSB, SSW, quadrados médios, n0, ICC e F (célula da Seção 10.2)⟧
print(round(ssb, 2), round(ssw, 2), round(msb, 3), round(msw, 3), round(n0, 2), round(icc, 4), round(F, 3))
''')
ex(3, "Design effect and effective sample size", "Efeito do delineamento e tamanho efetivo", '''
# 1. ⟦DEFF with the mean size and with n0|DEFF com o tamanho médio e com n0⟧
print(round(1 + (m_bar - 1) * icc, 3), round(1 + (n0 - 1) * icc, 3), round(n / (1 + (m_bar - 1) * icc)))
''')
ex(4, "Naive and cluster-robust standard errors", "Erros padrão ingênuo e robusto", '''
# 1. ⟦Program effect, naive and cluster-robust (cell of Section 10.3)|Efeito do programa, ingênuo e robusto (célula da Seção 10.3)⟧
print(round(ols.params["program"], 3), round(ols.bse["program"], 4), round(ols_cl.bse["program"], 4))
''')
ex(5, "Analysis of the clinic means", "Análise das médias das clínicas", '''
# 1. ⟦Difference, standard error, Welch df and p (cell of Section 10.4)|Diferença, erro padrão, gl de Welch e p (célula da Seção 10.4)⟧
print(round(a.mean() - b.mean(), 3), round(se_diff, 4), round(df_welch, 1), round(stats.ttest_ind(a, b, equal_var=False).pvalue, 4), round(np.average(a, weights=clinic_table[clinic_table["program"] == 1]["size"]) - np.average(b, weights=clinic_table[clinic_table["program"] == 0]["size"]), 3))
''')
ex(6, "Random-intercept model and the test of tau2", "Modelo de intercepto aleatório e o teste de tau2", '''
# 1. ⟦Estimates, variance components and LR test (cell of Section 10.5)|Estimativas, componentes de variância e teste RV (célula da Seção 10.5)⟧
print(np.round(ri.params.values, 3), round(tau2, 4), round(sigma2, 4), round(lr, 2))
''')
ex(7, "Shrinkage factors", "Fatores de encolhimento", '''
# 1. ⟦Shrinkage factors and the table of five clinics (cell of Section 10.6)|Fatores de encolhimento e a tabela de cinco clínicas (célula da Seção 10.6)⟧
print(np.round(lam[order[:5]], 2), np.round(lam[order[-5:]], 2), round(lam.mean(), 3))
''')
ex(8, "Funnel limits", "Limites do funil", '''
# 1. ⟦Clinics outside the funnel limits (cell of Section 10.6)|Clínicas fora dos limites do funil (célula da Seção 10.6)⟧
print(out_without, out_with)
''')
ex(9, "Within and between effects", "Efeitos dentro e entre", '''
# 1. ⟦Fixed-effects and within-between estimates (cell of Section 10.7)|Estimativas de efeitos fixos e dentro-entre (célula da Seção 10.7)⟧
print(round(fixed.params["age10"], 3), round(wb.params["age_w"], 3), round(wb.params["age_bar"], 3), round(diff_wb, 3))
''')
ex(10, "Random slope", "Inclinação aleatória", '''
# 1. ⟦LR test and variance components of the slope model (cell of Section 10.8)|Teste RV e componentes de variância do modelo de inclinação (célula da Seção 10.8)⟧
print(round(lr_slope, 2), np.round(cov_re, 4).tolist(), round(slope.scale, 4))
''')
ex(11, "GEE and logistic regression", "GEE e regressão logística", '''
# 1. ⟦Odds ratios of the logistic model, cluster-robust errors and GEE (cell of Section 10.9)|Razões de chances do modelo logístico, erros robustos e GEE (célula da Seção 10.9)⟧
print(np.round(np.exp(logit.params.values), 3), np.round(np.exp(gee.params.values), 3), round(float(gee.cov_struct.dep_params), 4))
''')
ex(12, "Random-intercept logistic model", "Modelo logístico de intercepto aleatório", '''
# 1. ⟦Estimates and standard deviation of the random intercept (cell of Section 10.9)|Estimativas e desvio padrão do intercepto aleatório (célula da Seção 10.9)⟧
print(np.round(fit_glmm.x[:4], 3), round(sd_u, 3), round(-fit_glmm.fun, 3))
''')
ex(13, "Randomization test", "Teste de aleatorização", '''
# 1. ⟦Randomization p of the difference of clinic means (cell of Section 10.10)|p de aleatorização da diferença das médias das clínicas (célula da Seção 10.10)⟧
print(round(observed, 4), round(np.mean(np.abs(perm) >= abs(observed) - 1e-12), 4))
''')
ex(14, "Sample size", "Tamanho da amostra", '''
# 1. ⟦Clinics per arm for clinic sizes 20, 48, 100, 1000 and the floor (cell of Section 10.10)|Clínicas por braço para tamanhos 20, 48, 100, 1000 e o piso (célula da Seção 10.10)⟧
for m in [20, 48, 100, 1000]:
    print(m, int(np.ceil(2 * z ** 2 * (tau2 + sigma2 / m) / 0.30 ** 2)))
print(round(2 * z ** 2 * tau2 / 0.30 ** 2, 2), round(z * se_arm, 3))
''')
ex(15, "The ecological fallacy", "A falácia ecológica", '''
# 1. ⟦The age slope at three levels (cell of Section 10.11)|A inclinação da idade em três níveis (célula da Seção 10.11)⟧
print(round(total.params["age10"], 3), round(within.params["age10"], 3), round(between.params.iloc[1], 3))
''')
ex(16, "Attenuation of the marginal coefficient", "Atenuação do coeficiente marginal", '''
# 1. ⟦Predicted and observed attenuation for baseline HbA1c (cell of Section 10.9)|Atenuação prevista e observada para a HbA1c basal (célula da Seção 10.9)⟧
print(round(1 / np.sqrt(1 + c2 * sd_u ** 2), 3), round(logit.params["base_c"] / fit_glmm.x[2], 3))
''')

SECTIONS = [
    ("10.1", "Introduction", "Introdução", "The committee asks eight questions; the data are read below.", "O comitê faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("10.2", "Clustered data and the intraclass correlation", "Dados agrupados e a correlação intraclasse", "How much of the variation lies between clinics?", "Quanto da variação está entre as clínicas?", "s2"),
    ("10.3", "What ignoring the clustering does", "O que ignorar o agrupamento faz", "What happens to the program effect and its standard error if the clinics are ignored?", "O que acontece com o efeito do programa e seu erro padrão se as clínicas forem ignoradas?", "s3"),
    ("10.4", "Honoring the clustering: clinic means and cluster-robust errors", "Respeitar o agrupamento: médias das clínicas e erros robustos", "How can the clustering be honored without a new model?", "Como respeitar o agrupamento sem um modelo novo?", "s4"),
    ("10.5", "The random-intercept model", "O modelo de intercepto aleatório", "What does a model with a random clinic effect give?", "O que dá um modelo com efeito aleatório de clínica?", "s5"),
    ("10.6", "Shrinkage and the profiling of clinics", "Encolhimento e a classificação de clínicas", "How should the clinics be compared with each other?", "Como comparar as clínicas entre si?", "s6"),
    ("10.7", "Fixed or random effects: within and between", "Efeitos fixos ou aleatórios: dentro e entre", "Should the clinic effects be fixed or random?", "Os efeitos de clínica devem ser fixos ou aleatórios?", "s7"),
    ("10.8", "Random slopes and tests of variance components", "Inclinações aleatórias e testes de componentes de variância", "Does the effect of baseline HbA1c differ between clinics?", "O efeito da HbA1c basal difere entre as clínicas?", "s8"),
    ("10.9", "Binary outcomes: marginal and conditional coefficients", "Desfechos binários: coeficientes marginais e condicionais", "What changes for the proportion with controlled HbA1c?", "O que muda para a proporção com HbA1c controlada?", "s9"),
    ("10.10", "Cluster-randomized trials and sample size", "Ensaios aleatorizados por conglomerados e tamanho da amostra", "How is a trial that randomizes clinics analyzed and planned?", "Como se analisa e se planeja um ensaio que aleatoriza clínicas?", "s10"),
    ("10.11", "The ecological fallacy", "A falácia ecológica", "Does what holds between clinics hold within them?", "O que vale entre as clínicas vale dentro delas?", "s11"),
    ("10.12", "Reporting a multilevel analysis", "Relatar uma análise multinível", "What must the report state?", "O que o relatório deve informar?", "s12"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch10" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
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
