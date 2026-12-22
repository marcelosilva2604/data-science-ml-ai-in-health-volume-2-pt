"""All code cells of the Chapter 13 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; the imputation, Rubin's rules, predictive mean matching, the simulation and the delta adjustment are written out in loops
(one small function only, the regression fit that every cell reuses, because the imputation needs it many times).
The case: annual change in eGFR against log urinary ACR in 1,500 adults with chronic kidney disease, ACR missing in 35%."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 13 · Missing Data Done Right: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the annual change in eGFR against the log urinary albumin-to-creatinine ratio (ACR), missing in 35% of 1,500 patients, through the committee's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/ckd_mar.csv` is the registry (the ACR missing in 525 patients). `data/ckd_complete.csv` is the complete file from which every incomplete copy was made (the **truth known by construction**; a real analyst never has it). The other copies: `ckd_mcar.csv` and `ckd_mnar.csv` (ACR missing by two other mechanisms), `ckd_mnaro.csv` (the annual change missing) and `ckd_mar3.csv` (three incomplete variables). Columns: `patient_id`, `age`, `male`, `diabetes`, `sbp`, `egfr0`, `log_acr`, `slope`.

**Methods.** The complete-case analysis, mean, regression and stochastic imputation, the missing-indicator method, multiple imputation with proper draws and Rubin's rules, predictive mean matching, the simulation of bias and coverage, chained equations (statsmodels `MICE`), and the delta adjustment are computed with loops and `statsmodels`. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 13 · Dados Ausentes do Jeito Certo: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, a mudança anual da eGFR contra o log da razão albumina/creatinina urinária (ACR), ausente em 35% de 1.500 pacientes, pelas perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/ckd_mar.csv` é o registro (a ACR ausente em 525 pacientes). `data/ckd_complete.csv` é o arquivo completo de que toda cópia incompleta foi feita (a **verdade conhecida por construção**; um analista real nunca a tem). As outras cópias: `ckd_mcar.csv` e `ckd_mnar.csv` (ACR ausente por outros dois mecanismos), `ckd_mnaro.csv` (a mudança anual ausente) e `ckd_mar3.csv` (três variáveis incompletas). Colunas: `patient_id`, `age`, `male`, `diabetes`, `sbp`, `egfr0`, `log_acr`, `slope`.

**Métodos.** A análise de casos completos, a imputação pela média, por regressão e estocástica, o método do indicador de ausência, a imputação múltipla com sorteios próprios e as regras de Rubin, o pareamento pela média preditiva, a simulação de viés e cobertura, as equações encadeadas (`MICE` do statsmodels) e o ajuste delta são calculados com laços e `statsmodels`. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 13, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of kidney disease.|Dados sintéticos (semente 13, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de doença renal.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the registry and the complete file|Leia o registro e o arquivo completo⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.imputation import mice

mar = pd.read_csv("data/ckd_mar.csv")
comp = pd.read_csv("data/ckd_complete.csv")
mcar = pd.read_csv("data/ckd_mcar.csv")
mnar = pd.read_csv("data/ckd_mnar.csv")
mnaro = pd.read_csv("data/ckd_mnaro.csv")
mar3 = pd.read_csv("data/ckd_mar3.csv")
n = len(comp)
ana = ["log_acr", "age", "diabetes", "sbp", "egfr0"]
imp_vars = ["age", "male", "diabetes", "sbp", "egfr0", "slope"]

def fit_ols(data, cols):
    # least squares: coefficients, their covariance matrix and the residual variance
    X = np.column_stack([np.ones(len(data))] + [data[c].to_numpy().astype(float) for c in cols])
    y = data["slope"].to_numpy()
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    resid = y - X @ b
    s2 = (resid @ resid) / (len(y) - X.shape[1])
    return b, s2 * XtXi

# 2. ⟦Describe the registry|Descreva o registro⟧
print("⟦Patients:|Pacientes:⟧", n, "; ⟦age mean, sd:|idade média, dp:⟧", round(comp["age"].mean(), 1), round(comp["age"].std(), 1), "; ⟦men:|homens:⟧", round(100 * comp["male"].mean(), 1), "% ; ⟦diabetes:|diabetes:⟧", round(100 * comp["diabetes"].mean(), 1), "%")
print("⟦log ACR mean, sd:|log ACR média, dp:⟧", round(comp["log_acr"].mean(), 2), round(comp["log_acr"].std(), 2), ", ⟦median ACR:|ACR mediana:⟧", round(np.exp(comp["log_acr"].median())), "mg/g ; ⟦annual change mean, sd:|mudança anual média, dp:⟧", round(comp["slope"].mean(), 2), round(comp["slope"].std(), 2))
print("⟦ACR missing in the registry:|ACR ausente no registro:⟧", int(mar["log_acr"].isna().sum()), "(", round(100 * mar["log_acr"].isna().mean(), 1), "%)")
b_truth, V_truth = fit_ols(comp, ana)
print("⟦complete data (truth by construction): log ACR coefficient, se, interval:|dados completos (verdade por construção): coeficiente do log ACR, erro padrão, intervalo:⟧", round(b_truth[1], 3), round(np.sqrt(V_truth[1, 1]), 3), round(b_truth[1] - 1.96 * np.sqrt(V_truth[1, 1]), 3), round(b_truth[1] + 1.96 * np.sqrt(V_truth[1, 1]), 3))
''')
C["s3"] = R('''
# 1. ⟦Patients with and without a missing ACR: means of the always-recorded variables|Pacientes com e sem ACR ausente: médias das variáveis sempre registradas⟧
mar["miss"] = mar["log_acr"].isna().astype(int)
for col in ["age", "male", "diabetes", "sbp", "egfr0", "slope"]:
    a = mar[mar["miss"] == 0][col]
    b = mar[mar["miss"] == 1][col]
    print(col, ": ⟦observed|observada⟧", round(a.mean(), 2), ", ⟦missing|ausente⟧", round(b.mean(), 2), ", ⟦difference|diferença⟧", round(b.mean() - a.mean(), 2), ", p =", "%.2g" % stats.ttest_ind(b, a, equal_var=False).pvalue)

# 2. ⟦Logistic model of the missingness and its C statistic|Modelo logístico da ausência e sua estatística C⟧
miss_model = smf.logit("miss ~ age + diabetes + egfr0 + slope + sbp + male", mar).fit(disp=0)
print("⟦odds ratios:|razões de chances:⟧", np.round(np.exp(miss_model.params.drop("Intercept")), 2).to_dict())
print("⟦p values:|valores p:⟧", {k_: float("%.2g" % v_) for k_, v_ in miss_model.pvalues.drop("Intercept").items()})
pred = miss_model.predict(mar).to_numpy()
miss_vals = mar["miss"].to_numpy()
pos = pred[miss_vals == 1]
neg = pred[miss_vals == 0]
c_stat = (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))
print("C =", round(c_stat, 3))
print("⟦share missing by tertile of the annual change:|proporção ausente por tercil da mudança anual:⟧", np.round(mar.groupby(pd.qcut(mar["slope"], 3))["miss"].mean().to_numpy(), 3))

# 3. ⟦Patterns of missingness in the file with three incomplete variables|Padrões de ausência no arquivo com três variáveis incompletas⟧
three = mar3[["log_acr", "sbp", "egfr0"]]
print("⟦percent missing:|porcentagem ausente:⟧", np.round(100 * three.isna().mean().to_numpy(), 1), ", ⟦complete cases:|casos completos:⟧", int(three.notna().all(axis=1).sum()), "(", round(100 * three.notna().all(axis=1).mean(), 1), "%)")
print(three.isna().value_counts().to_dict())
''')
C["s4"] = R('''
# 1. ⟦Complete-case analysis in the three files with the ACR missing|Análise de casos completos nos três arquivos com a ACR ausente⟧
for name, data in [("mcar", mcar), ("mar", mar), ("mnar", mnar)]:
    cc = data.dropna(subset=["log_acr"])
    b_cc, V_cc = fit_ols(cc, ana)
    print(name, ": n =", len(cc), ", ⟦log ACR coefficient, se, interval:|coeficiente do log ACR, erro padrão, intervalo:⟧", round(b_cc[1], 3), round(np.sqrt(V_cc[1, 1]), 3), round(b_cc[1] - 1.96 * np.sqrt(V_cc[1, 1]), 3), round(b_cc[1] + 1.96 * np.sqrt(V_cc[1, 1]), 3))
cc_mar = mar.dropna(subset=["log_acr"])
print("⟦complete cases of the registry: mean annual change, mean log ACR, diabetes (all patients):|casos completos do registro: mudança anual média, log ACR médio, diabetes (todos os pacientes):⟧", round(cc_mar["slope"].mean(), 3), round(cc_mar["log_acr"].mean(), 3), round(cc_mar["diabetes"].mean(), 3), "(", round(comp["slope"].mean(), 3), round(comp["log_acr"].mean(), 3), round(comp["diabetes"].mean(), 3), ")")
''')
C["s5"] = R('''
# 1. ⟦Mean imputation|Imputação pela média⟧
observed = mar["log_acr"].notna().to_numpy()
mean_imp = mar.copy()
mean_imp.loc[~observed, "log_acr"] = mar["log_acr"].mean()
b_m, V_m = fit_ols(mean_imp, ana)
print("⟦mean imputation: coefficient, se:|imputação pela média: coeficiente, erro padrão:⟧", round(b_m[1], 3), round(np.sqrt(V_m[1, 1]), 3), ", ⟦variance of log ACR: imputed, observed, complete:|variância do log ACR: imputada, observada, completa:⟧", round(mean_imp["log_acr"].var(), 3), round(mar["log_acr"].var(), 3), round(comp["log_acr"].var(), 3))

# 2. ⟦Regression imputation (with the outcome in the imputation model) and stochastic regression imputation|Imputação por regressão (com o desfecho no modelo de imputação) e imputação estocástica por regressão⟧
Xi = np.column_stack([np.ones(n)] + [mar[c].to_numpy().astype(float) for c in imp_vars])
yi = mar["log_acr"].to_numpy()
XtXi = np.linalg.inv(Xi[observed].T @ Xi[observed])
b_imp = XtXi @ Xi[observed].T @ yi[observed]
res_imp = yi[observed] - Xi[observed] @ b_imp
s2_imp = (res_imp @ res_imp) / (observed.sum() - Xi.shape[1])
reg_imp = mar.copy()
reg_imp.loc[~observed, "log_acr"] = Xi[~observed] @ b_imp
b_r, V_r = fit_ols(reg_imp, ana)
print("⟦regression imputation: coefficient, se, variance, adjusted R2 of the imputation model:|imputação por regressão: coeficiente, erro padrão, variância, R2 ajustado do modelo de imputação:⟧", round(b_r[1], 3), round(np.sqrt(V_r[1, 1]), 3), round(reg_imp["log_acr"].var(), 3), round(1 - s2_imp / mar["log_acr"][observed].var(), 3))
rng = np.random.default_rng(5)
sto_imp = mar.copy()
sto_imp.loc[~observed, "log_acr"] = Xi[~observed] @ b_imp + rng.normal(0, np.sqrt(s2_imp), (~observed).sum())
b_s, V_s = fit_ols(sto_imp, ana)
print("⟦stochastic imputation, one set: coefficient, se, variance:|imputação estocástica, um conjunto: coeficiente, erro padrão, variância:⟧", round(b_s[1], 3), round(np.sqrt(V_s[1, 1]), 3), round(sto_imp["log_acr"].var(), 3))

# 3. ⟦Missing-indicator method; and regression imputation without the outcome|Método do indicador de ausência; e imputação por regressão sem o desfecho⟧
ind = mean_imp.copy()
ind["miss"] = (~observed).astype(int)
b_i, V_i = fit_ols(ind, ana + ["miss"])
print("⟦indicator method: log ACR coefficient, se, indicator:|método do indicador: coeficiente do log ACR, erro padrão, indicador:⟧", round(b_i[1], 3), round(np.sqrt(V_i[1, 1]), 3), round(b_i[-1], 3))
Xn = Xi[:, :-1]
b_n = np.linalg.inv(Xn[observed].T @ Xn[observed]) @ Xn[observed].T @ yi[observed]
no_out = mar.copy()
no_out.loc[~observed, "log_acr"] = Xn[~observed] @ b_n
b_no, V_no = fit_ols(no_out, ana)
print("⟦regression imputation without the outcome:|imputação por regressão sem o desfecho:⟧", round(b_no[1], 3), round(np.sqrt(V_no[1, 1]), 3))
''')
C["s6"] = R('''
# 1. ⟦One proper imputation, repeated m = 20 times: draw sigma2 and beta from their posterior, then impute|Uma imputação própria, repetida m = 20 vezes: sorteie sigma2 e beta de sua posterior e depois impute⟧
rng = np.random.default_rng(6)
n1 = observed.sum()
p_imp = Xi.shape[1]
estimates = []
variances = []
imputed_means = []
for j in range(20):
    s2_draw = s2_imp * (n1 - p_imp) / rng.chisquare(n1 - p_imp)
    b_draw = rng.multivariate_normal(b_imp, XtXi * s2_draw)
    completed = mar.copy()
    completed.loc[~observed, "log_acr"] = Xi[~observed] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~observed).sum())
    imputed_means.append(completed["log_acr"][~observed].mean())
    b_j, V_j = fit_ols(completed, ana)
    estimates.append(b_j[1])
    variances.append(V_j[1, 1])

# 2. ⟦Rubin's rules|Regras de Rubin⟧
estimates = np.array(estimates)
variances = np.array(variances)
m = len(estimates)
q_bar = estimates.mean()
u_bar = variances.mean()
b_between = estimates.var(ddof=1)
t_total = u_bar + (1 + 1 / m) * b_between
r_rel = (1 + 1 / m) * b_between / u_bar
df_rubin = (m - 1) * (1 + 1 / r_rel) ** 2
fmi = (r_rel + 2 / (df_rubin + 3)) / (r_rel + 1)
half = stats.t.ppf(0.975, df_rubin) * np.sqrt(t_total)
print("m =", m, ": Qbar =", round(q_bar, 3), ", Ubar =", round(u_bar, 5), ", B =", round(b_between, 5), ", T =", round(t_total, 5), ", se =", round(np.sqrt(t_total), 3), ", df =", round(df_rubin, 1), ", FMI =", round(fmi, 3), ", ⟦interval:|intervalo:⟧", round(q_bar - half, 3), round(q_bar + half, 3))
print("⟦relative increase in variance:|aumento relativo da variância:⟧", round(r_rel, 3), ", ⟦mean of imputed values:|média dos valores imputados:⟧", round(np.mean(imputed_means), 2), ", ⟦hidden true mean (known by construction):|média verdadeira oculta (conhecida por construção):⟧", round(comp["log_acr"][~observed].mean(), 2), ", ⟦observed mean:|média observada:⟧", round(mar["log_acr"].mean(), 2))

# 3. ⟦Pitfall: leave the outcome out of the imputation model, and impute without drawing the parameters|Armadilha: deixar o desfecho fora do modelo de imputação, e imputar sem sortear os parâmetros⟧
rng = np.random.default_rng(6)
est_no = []
var_no = []
s2n = np.sum((yi[observed] - Xn[observed] @ b_n) ** 2) / (n1 - Xn.shape[1])
XtXi_n = np.linalg.inv(Xn[observed].T @ Xn[observed])
for j in range(20):
    s2n_draw = s2n * (n1 - Xn.shape[1]) / rng.chisquare(n1 - Xn.shape[1])
    bn_draw = rng.multivariate_normal(b_n, XtXi_n * s2n_draw)
    comp_b = mar.copy()
    comp_b.loc[~observed, "log_acr"] = Xn[~observed] @ bn_draw + rng.normal(0, np.sqrt(s2n_draw), (~observed).sum())
    b_b, V_b = fit_ols(comp_b, ana)
    est_no.append(b_b[1])
    var_no.append(V_b[1, 1])
print("⟦without the outcome in the imputation model: Qbar, se:|sem o desfecho no modelo de imputação: Qbar, erro padrão:⟧", round(np.mean(est_no), 3), round(np.sqrt(np.mean(var_no) + 1.05 * np.var(est_no, ddof=1)), 3))
rng = np.random.default_rng(6)
est_imp2 = []
var_imp2 = []
for j in range(20):
    completed = mar.copy()
    completed.loc[~observed, "log_acr"] = Xi[~observed] @ b_imp + rng.normal(0, np.sqrt(s2_imp), (~observed).sum())
    b_a, V_a = fit_ols(completed, ana)
    est_imp2.append(b_a[1])
    var_imp2.append(V_a[1, 1])
print("⟦improper (no parameter draws): Qbar, se, B:|imprópria (sem sorteio de parâmetros): Qbar, erro padrão, B:⟧", round(np.mean(est_imp2), 3), round(np.sqrt(np.mean(var_imp2) + 1.05 * np.var(est_imp2, ddof=1)), 3), round(np.var(est_imp2, ddof=1), 5))
''')
C["s7"] = R('''
# 1. ⟦Pooling with 3, 5 and 100 imputations, and the relative efficiency|Combinação com 3, 5 e 100 imputações, e a eficiência relativa⟧
for m_new in [3, 5, 100]:
    rng = np.random.default_rng(6)
    est_m = []
    var_m = []
    for j in range(m_new):
        s2_draw = s2_imp * (n1 - p_imp) / rng.chisquare(n1 - p_imp)
        b_draw = rng.multivariate_normal(b_imp, XtXi * s2_draw)
        completed = mar.copy()
        completed.loc[~observed, "log_acr"] = Xi[~observed] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~observed).sum())
        b_j, V_j = fit_ols(completed, ana)
        est_m.append(b_j[1])
        var_m.append(V_j[1, 1])
    u_m = np.mean(var_m)
    b_m_between = np.var(est_m, ddof=1)
    t_m = u_m + (1 + 1 / m_new) * b_m_between
    r_m = (1 + 1 / m_new) * b_m_between / u_m
    df_m = (m_new - 1) * (1 + 1 / r_m) ** 2
    fmi_m = (r_m + 2 / (df_m + 3)) / (r_m + 1)
    print("m =", m_new, ": Qbar =", round(np.mean(est_m), 3), ", se =", round(np.sqrt(t_m), 3), ", df =", round(df_m, 1), ", FMI =", round(fmi_m, 3))
for m_new in [5, 20, 100]:
    print("m =", m_new, ": ⟦efficiency (1 + FMI/m)^-1 with FMI 0.456:|eficiência (1 + FMI/m)^-1 com FMI 0,456:⟧", round(1 / (1 + 0.456 / m_new), 4))
''')
C["s8"] = R('''
# 1. ⟦Simulation: 200 registries (the chapter used 1,000) under the four mechanisms; complete cases, mean imputation, multiple imputation (m = 10)|Simulação: 200 registros (o capítulo usou 1.000) sob os quatro mecanismos; casos completos, imputação pela média, imputação múltipla (m = 10)⟧
import generate_data as gen
rng = np.random.default_rng(7)
results = {}
for mech in ["mcar", "mar", "mnar", "mnaro"]:
    results[mech] = {"cc": [], "mean": [], "mi": []}
for rep in range(200):
    complete_data = gen.complete(rng)
    for mech in ["mcar", "mar", "mnar", "mnaro"]:
        if mech == "mnaro":
            data = gen.impose_outcome(complete_data, rng)
            target = "slope"
            preds = ["age", "male", "diabetes", "sbp", "egfr0", "log_acr"]
        else:
            data = gen.impose(complete_data, mech, rng)
            target = "log_acr"
            preds = imp_vars
        obs = data[target].notna().to_numpy()
        # complete cases
        cc = data[obs]
        b_cc, V_cc = fit_ols(cc, ana)
        results[mech]["cc"].append((b_cc[1], np.sqrt(V_cc[1, 1])))
        # mean imputation
        filled = data.copy()
        filled.loc[~obs, target] = data[target].mean()
        b_mm, V_mm = fit_ols(filled, ana)
        results[mech]["mean"].append((b_mm[1], np.sqrt(V_mm[1, 1])))
        # multiple imputation with proper draws, m = 10
        Xd = np.column_stack([np.ones(len(data))] + [data[c].to_numpy().astype(float) for c in preds])
        yd = data[target].to_numpy()
        XtXi_d = np.linalg.inv(Xd[obs].T @ Xd[obs])
        b_d = XtXi_d @ Xd[obs].T @ yd[obs]
        s2_d = np.sum((yd[obs] - Xd[obs] @ b_d) ** 2) / (obs.sum() - Xd.shape[1])
        est_d = []
        var_d = []
        for j in range(10):
            s2_draw = s2_d * (obs.sum() - Xd.shape[1]) / rng.chisquare(obs.sum() - Xd.shape[1])
            b_draw = rng.multivariate_normal(b_d, XtXi_d * s2_draw)
            completed = data.copy()
            completed.loc[~obs, target] = Xd[~obs] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~obs).sum())
            b_j, V_j = fit_ols(completed, ana)
            est_d.append(b_j[1])
            var_d.append(V_j[1, 1])
        t_d = np.mean(var_d) + 1.1 * np.var(est_d, ddof=1)
        r_d = 1.1 * np.var(est_d, ddof=1) / np.mean(var_d)
        df_d = 9 * (1 + 1 / r_d) ** 2
        results[mech]["mi"].append((np.mean(est_d), np.sqrt(t_d), df_d))
for mech in ["mcar", "mar", "mnar", "mnaro"]:
    for method in ["cc", "mean", "mi"]:
        arr = np.array(results[mech][method])
        crit = stats.t.ppf(0.975, arr[:, 2]) if method == "mi" else 1.96  # t interval for multiple imputation, as in the book's table
        coverage = np.mean(np.abs(arr[:, 0] + 0.60) <= crit * arr[:, 1])
        print(mech, method, ": ⟦mean estimate:|estimativa média:⟧", round(arr[:, 0].mean(), 3), ", ⟦bias:|viés:⟧", round(arr[:, 0].mean() + 0.60, 3), ", ⟦coverage:|cobertura:⟧", round(coverage, 3))
''')
C["s9"] = R('''
# 1. ⟦Chained equations with three incomplete variables (statsmodels MICE), 20 imputations, 10 burn-in cycles and one data set every four cycles|Equações encadeadas com três variáveis incompletas (MICE do statsmodels), 20 imputações, 10 ciclos de aquecimento e um conjunto a cada quatro ciclos⟧
np.random.seed(11)
data3 = mar3.drop(columns=["patient_id"])
imp3 = mice.MICEData(data3, perturbation_method="gaussian", rng=11)
imp3.set_imputer("log_acr", "age + male + diabetes + sbp + egfr0 + slope")
imp3.set_imputer("sbp", "age + male + diabetes + log_acr + egfr0 + slope")
imp3.set_imputer("egfr0", "age + male + diabetes + sbp + log_acr + slope")
mi3 = mice.MICE("slope ~ log_acr + age + diabetes + sbp + egfr0", sm.OLS, imp3)
res3 = mi3.fit(10, 20)
print(res3.summary())
cc3 = data3.dropna()
b_cc3, V_cc3 = fit_ols(cc3, ana)
print("⟦complete cases of the three-variable file: n, log ACR coefficient, se:|casos completos do arquivo de três variáveis: n, coeficiente do log ACR, erro padrão:⟧", len(cc3), round(b_cc3[1], 3), round(np.sqrt(V_cc3[1, 1]), 3), ", ⟦truth:|verdade:⟧", round(b_truth[1], 3))

# 2. ⟦Predictive mean matching for the ACR: borrow the observed value of one of the five closest donors|Pareamento pela média preditiva para a ACR: tome emprestado o valor observado de um dos cinco doadores mais próximos⟧
rng = np.random.default_rng(13)
est_pmm = []
var_pmm = []
pmm_min, pmm_max = np.inf, -np.inf
for j in range(20):
    s2_draw = s2_imp * (n1 - p_imp) / rng.chisquare(n1 - p_imp)
    b_draw = rng.multivariate_normal(b_imp, XtXi * s2_draw)
    pred_obs = Xi[observed] @ b_imp
    pred_mis = Xi[~observed] @ b_draw
    donors = yi[observed]
    values = []
    for pm in pred_mis:
        closest = np.argsort(np.abs(pred_obs - pm))[:5]
        values.append(donors[rng.choice(closest)])
    pmm_min, pmm_max = min(pmm_min, min(values)), max(pmm_max, max(values))
    completed = mar.copy()
    completed.loc[~observed, "log_acr"] = values
    b_j, V_j = fit_ols(completed, ana)
    est_pmm.append(b_j[1])
    var_pmm.append(V_j[1, 1])
t_pmm = np.mean(var_pmm) + 1.05 * np.var(est_pmm, ddof=1)
print("PMM: Qbar =", round(np.mean(est_pmm), 3), ", se =", round(np.sqrt(t_pmm), 3), ", ⟦imputed range:|faixa imputada:⟧", round(pmm_min, 2), round(pmm_max, 2), "(⟦all 20 imputations|todas as 20 imputações⟧)")

# 3. ⟦The imputation model and the other coefficients: truth, complete cases, multiple imputation|O modelo de imputação e os outros coeficientes: verdade, casos completos, imputação múltipla⟧
print("⟦imputation model coefficients (intercept, age, male, diabetes, sbp, egfr0, slope):|coeficientes do modelo de imputação (intercepto, idade, sexo, diabetes, pressão, eGFR basal, mudança):⟧", np.round(b_imp, 4), ", ⟦residual sd:|dp residual:⟧", round(np.sqrt(s2_imp), 3))
b_cc_all, V_cc_all = fit_ols(cc_mar, ana)
rng = np.random.default_rng(6)
est_all = []
var_all = []
for j in range(20):
    s2_draw = s2_imp * (n1 - p_imp) / rng.chisquare(n1 - p_imp)
    b_draw = rng.multivariate_normal(b_imp, XtXi * s2_draw)
    completed = mar.copy()
    completed.loc[~observed, "log_acr"] = Xi[~observed] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~observed).sum())
    b_j, V_j = fit_ols(completed, ana)
    est_all.append(b_j)
    var_all.append(np.diag(V_j))
est_all = np.array(est_all)
var_all = np.array(var_all)
for i, name in enumerate(["intercept"] + ana):
    print(name, ": ⟦truth|verdade⟧", round(b_truth[i], 4), ", ⟦complete cases|casos completos⟧", round(b_cc_all[i], 4), ", MI", round(est_all[:, i].mean(), 4), "(se", round(np.sqrt(var_all[:, i].mean() + 1.05 * est_all[:, i].var(ddof=1)), 4), ")")
''')
C["s10"] = R('''
# 1. ⟦Missing outcome (MNAR on the outcome): complete cases and multiple imputation under MAR|Desfecho ausente (MNAR no desfecho): casos completos e imputação múltipla sob MAR⟧
obs_o = mnaro["slope"].notna().to_numpy()
print("⟦missing annual change:|mudança anual ausente:⟧", round(100 * (~obs_o).mean(), 1), "% ; ⟦observed mean, all, lost (known by construction):|média observada, todos, perdidos (conhecida por construção):⟧", round(mnaro["slope"].mean(), 3), round(comp["slope"].mean(), 3), round(comp["slope"][~obs_o].mean(), 3))
cc_o = mnaro[obs_o]
b_o, V_o = fit_ols(cc_o, ana)
print("⟦complete cases: n, coefficient, se, interval:|casos completos: n, coeficiente, erro padrão, intervalo:⟧", len(cc_o), round(b_o[1], 3), round(np.sqrt(V_o[1, 1]), 3), round(b_o[1] - 1.96 * np.sqrt(V_o[1, 1]), 3), round(b_o[1] + 1.96 * np.sqrt(V_o[1, 1]), 3))

# 2. ⟦Delta adjustment: shift the imputed outcomes of the lost patients by delta|Ajuste delta: desloque os desfechos imputados dos pacientes perdidos por delta⟧
preds_o = ["age", "male", "diabetes", "sbp", "egfr0", "log_acr"]
Xo = np.column_stack([np.ones(n)] + [mnaro[c].to_numpy().astype(float) for c in preds_o])
yo = mnaro["slope"].to_numpy()
XtXi_o = np.linalg.inv(Xo[obs_o].T @ Xo[obs_o])
b_oimp = XtXi_o @ Xo[obs_o].T @ yo[obs_o]
s2_o = np.sum((yo[obs_o] - Xo[obs_o] @ b_oimp) ** 2) / (obs_o.sum() - Xo.shape[1])
for delta in [0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0]:
    rng = np.random.default_rng(11)
    est_delta = []
    var_delta = []
    for j in range(20):
        s2_draw = s2_o * (obs_o.sum() - Xo.shape[1]) / rng.chisquare(obs_o.sum() - Xo.shape[1])
        b_draw = rng.multivariate_normal(b_oimp, XtXi_o * s2_draw)
        completed = mnaro.copy()
        completed.loc[~obs_o, "slope"] = Xo[~obs_o] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~obs_o).sum()) + delta
        b_j, V_j = fit_ols(completed, ana)
        est_delta.append(b_j[1])
        var_delta.append(V_j[1, 1])
    t_delta = np.mean(var_delta) + 1.05 * np.var(est_delta, ddof=1)
    print("delta =", delta, ": ⟦coefficient, se, interval:|coeficiente, erro padrão, intervalo:⟧", round(np.mean(est_delta), 3), round(np.sqrt(t_delta), 3), round(np.mean(est_delta) - 1.96 * np.sqrt(t_delta), 3), round(np.mean(est_delta) + 1.96 * np.sqrt(t_delta), 3))
''')
C["s11"] = R('''
# 1. ⟦The table of the report: coefficient by method|A tabela do relatório: coeficiente por método⟧
rows = [("⟦complete data (truth)|dados completos (verdade)⟧", b_truth[1], np.sqrt(V_truth[1, 1])), ("⟦complete cases|casos completos⟧", fit_ols(cc_mar, ana)[0][1], np.sqrt(fit_ols(cc_mar, ana)[1][1, 1])),
        ("⟦mean imputation|imputação pela média⟧", b_m[1], np.sqrt(V_m[1, 1])), ("⟦regression imputation|imputação por regressão⟧", b_r[1], np.sqrt(V_r[1, 1])), ("⟦multiple imputation, m = 20|imputação múltipla, m = 20⟧", q_bar, np.sqrt(t_total))]
for label, est, se in rows:
    crit = stats.t.ppf(0.975, df_rubin) if label.startswith(("multiple", "imputação múltipla")) else 1.96
    print(label, ":", round(est, 3), "(", round(est - crit * se, 3), "to", round(est + crit * se, 3), ")")
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Missing rates and patterns", "Taxas e padrões de ausência", '''
# 1. ⟦Proportion of missing values in each file and the patterns of the three-variable file|Proporção de valores ausentes em cada arquivo e os padrões do arquivo de três variáveis⟧
print([round(100 * d_["log_acr"].isna().mean(), 1) for d_ in [mcar, mar, mnar]], round(100 * mnaro["slope"].isna().mean(), 1), np.round(100 * three.isna().mean().to_numpy(), 1))
print(three.isna().value_counts().to_dict())
''')
ex(2, "Comparison and model of the missingness", "Comparação e modelo da ausência", '''
# 1. ⟦Odds ratios, C statistic and missingness by tertile (cell of Section 13.3)|Razões de chances, estatística C e ausência por tercil (célula da Seção 13.3)⟧
print(np.round(np.exp(miss_model.params.drop("Intercept")), 2).to_dict(), round(c_stat, 3))
''')
ex(3, "Complete data and complete cases", "Dados completos e casos completos", '''
# 1. ⟦Truth and complete-case coefficients (cells of Sections 13.1 and 13.4)|Coeficientes da verdade e de casos completos (células das Seções 13.1 e 13.4)⟧
print(np.round(b_truth, 4), round(np.sqrt(V_truth[1, 1]), 3))
for name, data in [("mcar", mcar), ("mar", mar), ("mnar", mnar)]:
    b_x, V_x = fit_ols(data.dropna(subset=["log_acr"]), ana)
    print(name, round(b_x[1], 3), round(np.sqrt(V_x[1, 1]), 3))
''')
ex(4, "Single imputation methods", "Métodos de imputação simples", '''
# 1. ⟦Coefficients and standard errors of the four methods (cell of Section 13.5)|Coeficientes e erros padrão dos quatro métodos (célula da Seção 13.5)⟧
print(round(b_m[1], 3), round(b_r[1], 3), round(b_s[1], 3), round(b_i[1], 3), round(b_no[1], 3))
''')
ex(5, "One proper imputation", "Uma imputação própria", '''
# 1. ⟦Imputation model: residual sd and R2 (cell of Section 13.6)|Modelo de imputação: dp residual e R2 (célula da Seção 13.6)⟧
print(round(np.sqrt(s2_imp), 3), round(1 - s2_imp / mar["log_acr"][observed].var(), 3), len(estimates))
''')
ex(6, "Rubin's rules", "Regras de Rubin", '''
# 1. ⟦Pooled estimate with its components (cell of Section 13.6)|Estimativa combinada com seus componentes (célula da Seção 13.6)⟧
print(round(q_bar, 3), round(u_bar, 5), round(b_between, 5), round(t_total, 5), round(df_rubin, 1), round(fmi, 3))
''')
ex(7, "Number of imputations", "Número de imputações", '''
# 1. ⟦Efficiency for FMI 0.456 (cell of Section 13.7)|Eficiência para FIA 0,456 (célula da Seção 13.7)⟧
print([round(1 / (1 + 0.456 / m_), 4) for m_ in [5, 20, 100]])
''')
ex(8, "Pitfalls of imputation", "Armadilhas da imputação", '''
# 1. ⟦Without the outcome and improper imputation (cell of Section 13.6)|Sem o desfecho e imputação imprópria (célula da Seção 13.6)⟧
print(round(np.mean(est_no), 3), round(np.mean(est_imp2), 3), round(np.var(est_imp2, ddof=1), 5), round(b_between, 5))
''')
ex(9, "Multiple imputation under MCAR and MNAR", "Imputação múltipla sob MCAR e MNAR", '''
# 1. ⟦Multiple imputation (m = 20) on the MCAR and the MNAR files|Imputação múltipla (m = 20) nos arquivos MCAR e MNAR⟧
for name, data in [("mcar", mcar), ("mnar", mnar)]:
    obs = data["log_acr"].notna().to_numpy()
    Xd = np.column_stack([np.ones(n)] + [data[c].to_numpy().astype(float) for c in imp_vars])
    yd = data["log_acr"].to_numpy()
    XtXi_d = np.linalg.inv(Xd[obs].T @ Xd[obs])
    b_d = XtXi_d @ Xd[obs].T @ yd[obs]
    s2_d = np.sum((yd[obs] - Xd[obs] @ b_d) ** 2) / (obs.sum() - Xd.shape[1])
    rng = np.random.default_rng(6)
    est_d = []
    var_d = []
    for j in range(20):
        s2_draw = s2_d * (obs.sum() - Xd.shape[1]) / rng.chisquare(obs.sum() - Xd.shape[1])
        b_draw = rng.multivariate_normal(b_d, XtXi_d * s2_draw)
        completed = data.copy()
        completed.loc[~obs, "log_acr"] = Xd[~obs] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~obs).sum())
        b_j, V_j = fit_ols(completed, ana)
        est_d.append(b_j[1])
        var_d.append(V_j[1, 1])
    print(name, round(np.mean(est_d), 3), round(np.sqrt(np.mean(var_d) + 1.05 * np.var(est_d, ddof=1)), 3))
''')
ex(10, "Simulation of bias and coverage", "Simulação de viés e cobertura", '''
# 1. ⟦MAR rows of the simulation (cell of Section 13.8)|Linhas MAR da simulação (célula da Seção 13.8)⟧
for method in ["cc", "mean", "mi"]:
    arr = np.array(results["mar"][method])
    crit = stats.t.ppf(0.975, arr[:, 2]) if method == "mi" else 1.96
    print(method, round(arr[:, 0].mean(), 3), round(np.mean(np.abs(arr[:, 0] + 0.60) <= crit * arr[:, 1]), 3))
''')
ex(11, "Chained equations", "Equações encadeadas", '''
# 1. ⟦Log ACR coefficient by chained equations and in the complete cases (cell of Section 13.9)|Coeficiente do log ACR por equações encadeadas e nos casos completos (célula da Seção 13.9)⟧
print(round(res3.params[1], 3), round(res3.bse[1], 3), len(cc3), round(b_cc3[1], 3))
''')
ex(12, "Missing outcome", "Desfecho ausente", '''
# 1. ⟦Complete cases when the outcome is missing (cell of Section 13.10)|Casos completos quando o desfecho está ausente (célula da Seção 13.10)⟧
print(len(cc_o), round(b_o[1], 3), round(np.sqrt(V_o[1, 1]), 3))

# 2. ⟦Multiple imputation under MAR for the missing outcome (m = 20, seed 10)|Imputação múltipla sob MAR para o desfecho ausente (m = 20, semente 10)⟧
rng = np.random.default_rng(10)
est_mar_o = []
var_mar_o = []
for j in range(20):
    s2_draw = s2_o * (obs_o.sum() - Xo.shape[1]) / rng.chisquare(obs_o.sum() - Xo.shape[1])
    b_draw = rng.multivariate_normal(b_oimp, XtXi_o * s2_draw)
    completed = mnaro.copy()
    completed.loc[~obs_o, "slope"] = Xo[~obs_o] @ b_draw + rng.normal(0, np.sqrt(s2_draw), (~obs_o).sum())
    b_j, V_j = fit_ols(completed, ana)
    est_mar_o.append(b_j[1])
    var_mar_o.append(V_j[1, 1])
B_o = np.var(est_mar_o, ddof=1)
r_o = 1.05 * B_o / np.mean(var_mar_o)
nu_o = 19 * (1 + 1 / r_o) ** 2
print(round(np.mean(est_mar_o), 3), round(np.sqrt(np.mean(var_mar_o) + 1.05 * B_o), 3), round((r_o + 2 / (nu_o + 3)) / (1 + r_o), 3))
''')
ex(13, "Delta adjustment", "Ajuste delta", '''
# 1. ⟦Last delta analysis (delta = -3) (cell of Section 13.10)|Última análise delta (delta = -3) (célula da Seção 13.10)⟧
print(round(np.mean(est_delta), 3), round(np.sqrt(t_delta), 3))
''')
ex(14, "Missing rates of the three variables", "Taxas de ausência das três variáveis", '''
# 1. ⟦Percent missing and complete cases (cell of Section 13.3)|Porcentagem ausente e casos completos (célula da Seção 13.3)⟧
print(np.round(100 * three.isna().mean().to_numpy(), 1), int(three.notna().all(axis=1).sum()))
''')
ex(15, "Observed and hidden values under MNAR", "Valores observados e ocultos sob MNAR", '''
# 1. ⟦Mean log ACR observed, hidden (by construction) and in all patients, MNAR file|Média do log ACR observada, oculta (por construção) e em todos os pacientes, arquivo MNAR⟧
hidden = mnar["log_acr"].isna().to_numpy()
print(round(mnar["log_acr"].mean(), 3), round(comp["log_acr"][hidden].mean(), 3), round(comp["log_acr"].mean(), 3))
''')

SECTIONS = [
    ("13.1", "Introduction", "Introdução", "The committee asks eight questions; the data are read below.", "O comitê faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("13.3", "Describing the missingness", "Descrever a ausência", "What can the data say about why the values are missing?", "O que os dados podem dizer sobre por que os valores faltam?", "s3"),
    ("13.4", "Complete-case analysis", "Análise de casos completos", "What does the analysis give if the incomplete patients are dropped?", "O que a análise dá se os pacientes incompletos forem descartados?", "s4"),
    ("13.5", "Single imputation: mean, regression, stochastic, and the missing indicator", "Imputação simples: média, regressão, estocástica e o indicador de ausência", "Is it enough to fill in each missing ACR with one value?", "Basta preencher cada ACR ausente com um valor?", "s5"),
    ("13.6", "Multiple imputation and Rubin's rules", "Imputação múltipla e as regras de Rubin", "How does multiple imputation work?", "Como funciona a imputação múltipla?", "s6"),
    ("13.7", "How many imputations", "Quantas imputações", "How many imputations are needed?", "Quantas imputações são necessárias?", "s7"),
    ("13.8", "Bias and coverage under the three mechanisms", "Viés e cobertura sob os três mecanismos", "How do the methods compare under each mechanism?", "Como os métodos se comparam sob cada mecanismo?", "s8"),
    ("13.9", "Chained equations and the imputation model", "Equações encadeadas e o modelo de imputação", "What if several variables are incomplete?", "E se várias variáveis estão incompletas?", "s9"),
    ("13.10", "Missing not at random and sensitivity analysis", "Ausência não ao acaso e análise de sensibilidade", "What if the values are missing for a reason related to the value itself?", "E se os valores faltam por uma razão relacionada ao próprio valor?", "s10"),
    ("13.11", "Reporting missing data", "Relatar dados ausentes", "What must the report state?", "O que o relatório deve informar?", "s11"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch13" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for key_ in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[key_]))
    exs = []
    for n_ in range(1, 16):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
