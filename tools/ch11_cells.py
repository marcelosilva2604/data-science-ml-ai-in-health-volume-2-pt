"""All code cells of the notebook of the longitudinal-data chapter (Volume 2, book chapter 11; folder ch11): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; helpers only for the MMRM (design rows, covariance matrix, likelihood, fit) because several sections reuse them.
The case: 420 children with asthma randomized to a school-based program or usual care, FEV1 at nine visits, dropout depending on the last observed FEV1; truth by construction is in generate_data.py."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 11 · Longitudinal Data: Repeated Measures, Mixed Models, and Dropout: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, FEV1 (% predicted) in 420 children with asthma randomized to a school-based self-management program or usual care, through the committee's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/patients.csv` has `patient_id`, `program`, `age`, `male`, and `atopy`; `data/visits.csv` has one row per attended visit (`patient_id`, `month`, `fev1`, `exacerbation`). `data/unpublished_by_construction.csv` holds the mean FEV1 by arm and visit generated with no missing visits (100,000 children): it exists **by construction**; a real analyst never has it, and it is used here only to compare. `data/sim_*.csv` are the results of 60 repetitions of the trial (`sim_ch11.py`).

**Methods.** Description of trajectories and missing visits, complete-case, change-score, analysis-of-covariance, and last-value-carried-forward comparisons, three covariance structures, the mixed model for repeated measures (MMRM) by restricted maximum likelihood, a growth-curve mixed model, GEE, a sensitivity analysis for dropout, and a time-varying covariate.
""") if LANG == "en" else R("""
# Capítulo 11 · Dados Longitudinais: Medidas Repetidas, Modelos Mistos e Perda de Seguimento: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, VEF1 (% do previsto) em 420 crianças com asma randomizadas para um programa escolar de autogerenciamento ou cuidado habitual, pelas perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/patients.csv` tem `patient_id`, `program`, `age`, `male` e `atopy`; `data/visits.csv` tem uma linha por visita comparecida (`patient_id`, `month`, `fev1`, `exacerbation`). `data/unpublished_by_construction.csv` traz o VEF1 médio por braço e visita gerado sem visitas perdidas (100.000 crianças): existe **por construção**; um analista real nunca o tem, e aqui serve só para comparar. `data/sim_*.csv` são os resultados de 60 repetições do ensaio (`sim_ch11.py`).

**Métodos.** Descrição de trajetórias e visitas perdidas, comparações de casos completos, de escores de mudança, de análise de covariância e do último valor levado adiante, três estruturas de covariância, o modelo misto para medidas repetidas (MMRM) por máxima verossimilhança restrita, um modelo misto de curva de crescimento, GEE, uma análise de sensibilidade para a perda de seguimento e uma covariável que varia no tempo.
""")
FOOT = R("---\n*⟦Synthetic data (seed 21, `generate_data.py`). Teaching values only; nothing here describes a real trial.|Dados sintéticos (semente 21, `generate_data.py`). Valores de ensino; nada aqui descreve um ensaio real.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the data and define the helpers of the mixed model for repeated measures (MMRM)|Leia os dados e defina os auxiliares do modelo misto para medidas repetidas (MMRM)⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats, optimize

p = pd.read_csv("data/patients.csv")
v = pd.read_csv("data/visits.csv").merge(p, on="patient_id")
truth = pd.read_csv("data/unpublished_by_construction.csv")
v["j"] = (v["month"] // 3).astype(int)
v["age9"] = v["age"] - 9
p["age9"] = p["age"] - 9
J = 9
n = len(p)
COVS = ["age9", "male", "atopy"]

def design_rows(g, tv=()):
    # one mean per visit (9), a program effect at each follow-up visit (8), the covariates, optional time-varying covariates
    X = np.zeros((len(g), J + (J - 1) + len(COVS) + len(tv)))
    for r, (jj, a) in enumerate(zip(g["j"].to_numpy(), g["program"].to_numpy())):
        X[r, jj] = 1
        if jj > 0:
            X[r, J + jj - 1] = a
    for k, c in enumerate(COVS + list(tv)):
        X[:, J + J - 1 + k] = g[c].to_numpy()
    return X

def sigma_matrix(theta, kind):
    # covariance of the nine visits: compound symmetry (cs), AR(1) (ar1), or unstructured (un, Cholesky factor)
    if kind == "cs":
        return np.exp(theta[1]) * np.ones((J, J)) + np.exp(theta[0]) * np.eye(J)
    if kind == "ar1":
        idx = np.arange(J)
        return np.exp(theta[0]) * np.tanh(theta[1]) ** np.abs(idx[:, None] - idx[None, :])
    L = np.zeros((J, J))
    L[np.tril_indices(J)] = theta
    L[np.diag_indices(J)] = np.exp(np.diag(L))
    return L @ L.T

def start_values(kind):
    if kind == "cs":
        return np.log([40.0, 60.0])
    if kind == "ar1":
        return np.array([np.log(100.0), np.arctanh(0.7)])
    L = np.zeros((J, J))
    L[np.diag_indices(J)] = np.log(10.0)
    return L[np.tril_indices(J)]

def gls(subjects, S):
    # generalized least squares for the means and the restricted log-likelihood, given the covariance S
    p_ = subjects[0][1].shape[1]
    A = np.zeros((p_, p_))
    b = np.zeros(p_)
    logdet = 0.0
    for j, X, y in subjects:
        Sj = S[np.ix_(j, j)]
        Si = np.linalg.inv(Sj)
        A = A + X.T @ Si @ X
        b = b + X.T @ Si @ y
        logdet = logdet + np.linalg.slogdet(Sj)[1]
    beta = np.linalg.solve(A, b)
    q = 0.0
    for j, X, y in subjects:
        r = y - X @ beta
        q = q + r @ np.linalg.solve(S[np.ix_(j, j)], r)
    return beta, A, -0.5 * (logdet + q + np.linalg.slogdet(A)[1])

def fit_mmrm(kind, tv=()):
    subjects = []
    for pid, g in v.sort_values(["patient_id", "j"]).groupby("patient_id"):
        subjects.append((g["j"].to_numpy(), design_rows(g, tv), g["fev1"].to_numpy()))
    f = lambda th: -gls(subjects, sigma_matrix(th, kind))[2]
    t0 = start_values(kind)
    if kind == "un":
        tl = np.tril_indices(J)
        bounds = [(0.0, 5.0) if i == j else (-40.0, 40.0) for i, j in zip(tl[0], tl[1])]
    else:
        bounds = [(-10.0, 10.0)] * len(t0)
    res = optimize.minimize(f, t0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    for it in range(4):
        # restart from the solution until the restricted log-likelihood stops changing (L-BFGS-B can stop early)
        res2 = optimize.minimize(f, res.x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-7})
        done = abs(res2.fun - res.fun) < 1e-3
        res = res2
        if done:
            break
    S = sigma_matrix(res.x, kind)
    beta, A, ll = gls(subjects, S)
    return beta, np.linalg.inv(A), S, ll

# 2. ⟦Describe the files|Descreva os arquivos⟧
print("⟦children, scheduled visits, attended visits:|crianças, visitas programadas, visitas comparecidas:⟧", n, n * J, len(v))
per = v.groupby("patient_id").size()
print("⟦children with all nine visits; observed at month 24:|crianças com as nove visitas; observadas no mês 24:⟧", int((per == J).sum()), int((v["month"] == 24).sum()))
print("⟦follow-up visits with an exacerbation:|visitas de seguimento com exacerbação:⟧", int(v["exacerbation"].sum()), "⟦of|de⟧", int((v["month"] > 0).sum()))
''')
C["s2"] = R('''
# 1. ⟦Children observed at each visit, and mean and standard deviation of FEV1, by arm|Crianças observadas em cada visita, e média e desvio padrão do VEF1, por braço⟧
print(v.groupby(["program", "month"])["fev1"].agg(["count", "mean", "std"]).round(2).to_string())
print("⟦truth by construction (mean FEV1 by arm and visit):|verdade por construção (VEF1 médio por braço e visita):⟧")
print(truth.pivot(index="month", columns="program", values="true_mean_fev1").round(2).T.to_string())

# 2. ⟦Who is observed at month 24: baseline FEV1 of the children observed and not observed|Quem é observado no mês 24: VEF1 basal das crianças observadas e não observadas⟧
w = v.pivot(index="patient_id", columns="month", values="fev1").join(p.set_index("patient_id")[["program", "age9", "male", "atopy"]])
w["obs24"] = w[24].notna()
print("⟦baseline FEV1 of the children observed and not observed at month 24:|VEF1 basal das crianças observadas e não observadas no mês 24:⟧", round(w[w["obs24"]][0].mean(), 1), round(w[~w["obs24"]][0].mean(), 1))
print("⟦by arm (observed, not observed):|por braço (observadas, não observadas):⟧", w.groupby(["program", "obs24"])[0].mean().round(1).to_dict())
print("⟦observed at month 24 by arm:|observadas no mês 24 por braço:⟧", w.groupby("program")["obs24"].sum().to_dict())

# 3. ⟦Logistic regression for dropping out after an attended visit|Regressão logística para a perda de seguimento depois de uma visita comparecida⟧
rows = []
for pid, g in v.sort_values("j").groupby("patient_id"):
    last = g["j"].max()
    for r_ in g.itertuples():
        if r_.j < 8:
            rows.append((r_.program, r_.fev1, int(r_.j == last)))
dm = pd.DataFrame(rows, columns=["program", "fev1", "drop"])
dm["lowfev"] = (84 - dm["fev1"]) / 5
lg = sm.Logit(dm["drop"], sm.add_constant(dm[["lowfev", "program"]])).fit(disp=0)
ci = np.exp(lg.conf_int())
print("⟦visits at risk, children dropping out; odds ratio per 5 points lower FEV1 and interval; odds ratio of the program and interval:|visitas em risco, crianças que saíram; razão de chances por 5 pontos a menos de VEF1 e intervalo; razão de chances do programa e intervalo:⟧", len(dm), int(dm["drop"].sum()), round(np.exp(lg.params["lowfev"]), 2), np.round(ci.loc["lowfev"].values, 2).tolist(), round(np.exp(lg.params["program"]), 2), np.round(ci.loc["program"].values, 2).tolist())
''')
C["s3"] = R('''
# 1. ⟦Complete-case comparison at month 24|Comparação de casos completos no mês 24⟧
c24 = w[w["obs24"]]
d = c24.groupby("program")[24].mean()
se = np.sqrt(c24[c24["program"] == 1][24].var() / (c24["program"] == 1).sum() + c24[c24["program"] == 0][24].var() / (c24["program"] == 0).sum())
print("⟦children observed by arm; means; difference; 95% interval:|crianças observadas por braço; médias; diferença; intervalo de 95%:⟧", c24.groupby("program").size().to_dict(), d.round(2).to_dict(), round(d[1] - d[0], 2), round(d[1] - d[0] - 1.96 * se, 2), round(d[1] - d[0] + 1.96 * se, 2))

# 2. ⟦Change from baseline and analysis of covariance, among the same children|Mudança desde o basal e análise de covariância, nas mesmas crianças⟧
chg = (c24[24] - c24[0]).groupby(c24["program"]).mean()
print("⟦change from baseline to month 24, difference between arms:|mudança do basal ao mês 24, diferença entre braços:⟧", round(chg[1] - chg[0], 2))
dd = c24.rename(columns={0: "base", 24: "y24"})
ancova = smf.ols("y24 ~ base + program + age9 + male + atopy", data=dd).fit()
print("⟦analysis of covariance: program effect, interval, children:|análise de covariância: efeito do programa, intervalo, crianças:⟧", round(ancova.params["program"], 2), np.round(ancova.conf_int().loc["program"].values, 2).tolist(), int(ancova.nobs))

# 3. ⟦Last observation carried forward, and the value by construction|Último valor observado levado adiante, e o valor por construção⟧
locf = w[list(range(0, 25, 3))].ffill(axis=1)[24].groupby(w["program"]).mean()
print("⟦last value carried forward: means and difference:|último valor levado adiante: médias e diferença:⟧", locf.round(2).to_dict(), round(locf[1] - locf[0], 2))
t = truth.pivot(index="month", columns="program", values="true_mean_fev1")
print("⟦difference by construction at month 24:|diferença por construção no mês 24:⟧", round(t[1].iloc[-1] - t[0].iloc[-1], 2))
''')
C["s4"] = R('''
# 1. ⟦MMRM with three covariance structures (the unstructured fit takes about a minute)|MMRM com três estruturas de covariância (o ajuste não estruturado leva cerca de um minuto)⟧
fits = {}
for kind, npar in [("cs", 2), ("ar1", 2), ("un", 45)]:
    beta, cov, S, ll = fit_mmrm(kind)
    fits[kind] = (beta, cov, S, ll)
    print("⟦structure, covariance parameters, REML log-likelihood, AIC, BIC, effect at month 24, standard error:|estrutura, parâmetros de covariância, log-verossimilhança REML, AIC, BIC, efeito no mês 24, erro padrão:⟧", kind, npar, round(ll, 1), round(-2 * ll + 2 * npar, 1), round(-2 * ll + np.log(n) * npar, 1), round(beta[J + 7], 2), round(np.sqrt(cov[J + 7, J + 7]), 2))

# 2. ⟦Correlations of the unstructured fit|Correlações do ajuste não estruturado⟧
S = fits["un"][2]
sd = np.sqrt(np.diag(S))
Rm = S / np.outer(sd, sd)
print("⟦standard deviations by visit:|desvios padrão por visita:⟧", np.round(sd, 1).tolist())
print("⟦correlations between consecutive visits; first to last; mean of all correlations:|correlações entre visitas consecutivas; primeira à última; média de todas as correlações:⟧", np.round([Rm[i, i + 1] for i in range(J - 1)], 2).tolist(), round(Rm[0, 8], 2), round(Rm[np.triu_indices(J, 1)].mean(), 3))
print("⟦AR(1) correlation and compound symmetry correlation:|correlação AR(1) e correlação de simetria composta:⟧", round(fits["ar1"][2][0, 1] / fits["ar1"][2][0, 0], 3), round(fits["cs"][2][0, 1] / fits["cs"][2][0, 0], 3))
''')
C["s5"] = R('''
# 1. ⟦Program effect at each follow-up visit, unstructured covariance|Efeito do programa em cada visita de seguimento, covariância não estruturada⟧
beta, cov = fits["un"][0], fits["un"][1]
se = np.sqrt(np.diag(cov))
print("⟦effects at months 3 to 24:|efeitos nos meses 3 a 24:⟧", np.round(beta[J:J + 8], 2).tolist())
print("⟦standard errors:|erros padrão:⟧", np.round(se[J:J + 8], 2).tolist())
print("⟦effect at month 24 and 95% interval:|efeito no mês 24 e intervalo de 95%:⟧", round(beta[J + 7], 2), round(beta[J + 7] - 1.96 * se[J + 7], 2), round(beta[J + 7] + 1.96 * se[J + 7], 2))
print("⟦covariates (age, male, atopy) and standard errors:|covariáveis (idade, sexo masculino, atopia) e erros padrão:⟧", np.round(beta[J + 8:], 3).tolist(), np.round(se[J + 8:], 3).tolist())
''')
C["s6"] = R('''
# 1. ⟦Growth-curve model with a random intercept and slope|Modelo de curva de crescimento com intercepto e inclinação aleatórios⟧
mm = smf.mixedlm("fev1 ~ month * program + age9 + male + atopy", v, groups=v["patient_id"], re_formula="~month").fit(reml=True, method="powell")
print("⟦fixed effects:|efeitos fixos:⟧", mm.fe_params.round(4).to_dict())
print("⟦standard errors of the slope difference and of the baseline difference:|erros padrão da diferença de inclinação e da diferença basal:⟧", round(mm.bse["month:program"], 4), round(mm.bse["program"], 3))
L = np.zeros(len(mm.fe_params))
idx = list(mm.fe_params.index)
L[idx.index("month:program")] = 24
L[idx.index("program")] = 1
est = L @ mm.fe_params.values
se_ = np.sqrt(L @ mm.cov_params().values[:len(L), :len(L)] @ L)
print("⟦effect at month 24, standard error, interval:|efeito no mês 24, erro padrão, intervalo:⟧", round(est, 2), round(se_, 2), round(est - 1.96 * se_, 2), round(est + 1.96 * se_, 2))
print("⟦random-effects covariance (intercept, slope), correlation, residual variance:|covariância dos efeitos aleatórios (intercepto, inclinação), correlação, variância residual:⟧", np.round(mm.cov_re.values, 3).tolist(), round(mm.cov_re.values[0, 1] / np.sqrt(mm.cov_re.values[0, 0] * mm.cov_re.values[1, 1]), 3), round(mm.scale, 2))

# 2. ⟦Random intercept only: standard error of the slope difference|Só intercepto aleatório: erro padrão da diferença de inclinação⟧
mi = smf.mixedlm("fev1 ~ month * program + age9 + male + atopy", v, groups=v["patient_id"]).fit(reml=True)
print("⟦slope difference times 24 and its standard error, random intercept only:|diferença de inclinação vezes 24 e seu erro padrão, só intercepto aleatório:⟧", round(24 * mi.params["month:program"], 2), round(mi.bse["month:program"], 4))

# 3. ⟦Child-by-child slopes against the predicted random slopes|Inclinações criança a criança contra as inclinações aleatórias previstas⟧
ols = []
for pid, g in v.groupby("patient_id"):
    if len(g) >= 4:
        ols.append((pid, np.polyfit(g["month"], g["fev1"], 1)[0]))
ols = pd.DataFrame(ols, columns=["id", "slope"])
blup = pd.Series({k: val.iloc[1] for k, val in mm.random_effects.items()})
ols["program"] = ols["id"].map(v.drop_duplicates("patient_id").set_index("patient_id")["program"])
around = ols["slope"] - ols.groupby("program")["slope"].transform("mean")
print("⟦children with 4 or more visits; sd of least-squares slopes; sd of the slopes around the mean of each arm; sd of predicted slopes; sd implied by the model:|crianças com 4 ou mais visitas; dp das inclinações de mínimos quadrados; dp das inclinações em torno da média de cada braço; dp das inclinações previstas; dp implícito no modelo:⟧", len(ols), round(ols["slope"].std(), 3), round(around.std(), 3), round(blup[ols["id"]].std(), 3), round(np.sqrt(mm.cov_re.values[1, 1]), 3))
''')
C["s7"] = R('''
# 1. ⟦GEE with independence and exchangeable working matrices: effect at month 24|GEE com matrizes de trabalho de independência e permutável: efeito no mês 24⟧
for name, cs in [("independence", sm.cov_struct.Independence()), ("exchangeable", sm.cov_struct.Exchangeable())]:
    g = smf.gee("fev1 ~ month * program + age9 + male + atopy", groups="patient_id", data=v, cov_struct=cs).fit()
    L = np.zeros(len(g.params))
    L[list(g.params.index).index("month:program")] = 24
    L[list(g.params.index).index("program")] = 1
    print("⟦working matrix, effect at month 24, robust standard error:|matriz de trabalho, efeito no mês 24, erro padrão robusto:⟧", name, round(L @ g.params.values, 2), round(np.sqrt(L @ g.cov_params().values @ L), 2))
print("⟦random-slope mixed model for comparison:|modelo misto de inclinação aleatória para comparação:⟧", round(est, 2), round(se_, 2))
''')
C["s8"] = R('''
# 1. ⟦Replace each missing month-24 value by the prediction of the unstructured model, then shift it|Substitua cada valor perdido do mês 24 pela previsão do modelo não estruturado e depois desloque-o⟧
beta, S = fits["un"][0], fits["un"][2]
def completed24(delta1=0.0, delta0=0.0):
    out = []
    for pid, g in v.groupby("patient_id"):
        g = g.sort_values("j")
        arm = g["program"].iloc[0]
        j = g["j"].to_numpy()
        yy = g["fev1"].to_numpy()
        if 8 in j:
            out.append((arm, float(yy[list(j).index(8)])))
        else:
            mu = design_rows(g) @ beta
            row = g.iloc[[0]].copy()
            row["j"] = 8
            xm = design_rows(row)[0] @ beta
            cond = xm + S[8, j] @ np.linalg.solve(S[np.ix_(j, j)], yy - mu)
            out.append((arm, float(cond + (delta1 if arm == 1 else delta0))))
    o = pd.DataFrame(out, columns=["arm", "y"])
    m_ = o.groupby("arm")["y"].mean()
    return float(m_[1] - m_[0])

print("⟦difference with the missing values replaced by the model prediction (shift 0):|diferença com os valores perdidos substituídos pela previsão do modelo (deslocamento 0):⟧", round(completed24(), 2))
print("⟦shift of the program dropouts (-2, -6, -12):|deslocamento dos que saíram do programa (-2, -6, -12):⟧", [round(completed24(d), 2) for d in [-2, -6, -12]])
print("⟦shift of the usual-care dropouts (+2, +4, +6):|deslocamento dos que saíram do cuidado habitual (+2, +4, +6):⟧", [round(completed24(0, d), 2) for d in [2, 4, 6]])
tip = optimize.brentq(lambda d: completed24(d), -150, 0)
print("⟦shift of the program dropouts at which the difference disappears; children not observed at month 24 (usual care, program):|deslocamento dos que saíram do programa em que a diferença desaparece; crianças não observadas no mês 24 (cuidado habitual, programa):⟧", round(tip, 1), int((~w["obs24"] & (w["program"] == 0)).sum()), int((~w["obs24"] & (w["program"] == 1)).sum()))

# 2. ⟦Results of the 60 repetitions of the trial (sim_ch11.py)|Resultados das 60 repetições do ensaio (sim_ch11.py)⟧
import glob
sim_all = pd.concat([pd.read_csv(f) for f in glob.glob("data/sim_*.csv")]).reset_index(drop=True)
sim = sim_all[(sim_all["mmrm_un"].abs() < 30) & (sim_all["mmrm_un_se"] < 5)]
print("⟦repetitions; kept after excluding implausible estimates (effect above 30 or standard error above 5); mean, sd of the estimated effect at month 24 by method; by construction 5.22:|repetições; mantidas depois de excluir estimativas implausíveis (efeito acima de 30 ou erro padrão acima de 5); média, dp do efeito estimado no mês 24 por método; por construção 5,22:⟧", len(sim_all), len(sim))
print(sim[["complete_case", "locf", "gee_independence", "mixed_slope", "mmrm_un"]].agg(["mean", "std"]).round(2).to_string())
cov = ((sim["mmrm_un"] - 1.96 * sim["mmrm_un_se"] <= 5.22) & (sim["mmrm_un"] + 1.96 * sim["mmrm_un_se"] >= 5.22)).mean()
print("⟦mean standard error of the MMRM; share of its 95% intervals containing 5.22:|erro padrão médio da MMRM; proporção de seus intervalos de 95% que contêm 5,22:⟧", round(sim["mmrm_un_se"].mean(), 2), round(cov, 3))
''')
C["s9"] = R('''
# 1. ⟦MMRM with the exacerbation of the previous three months as a covariate that varies over time|MMRM com a exacerbação dos três meses anteriores como covariável que varia no tempo⟧
bt, ct, St, llt = fit_mmrm("un", tv=("exacerbation",))
st = np.sqrt(np.diag(ct))
print("⟦program effect at month 24 and standard error; exacerbation coefficient and standard error:|efeito do programa no mês 24 e erro padrão; coeficiente da exacerbação e erro padrão:⟧", round(bt[J + 7], 2), round(st[J + 7], 2), round(bt[-1], 2), round(st[-1], 2))
ex = v[v["month"] > 0].groupby("program")["exacerbation"].agg(["sum", "count", "mean"])
print("⟦follow-up visits with an exacerbation by arm (events, visits, proportion):|visitas de seguimento com exacerbação por braço (eventos, visitas, proporção):⟧", ex.round(3).to_dict())
''')
C["s10"] = R('''
# 1. ⟦Quantities the report should state: children observed at each visit by arm|Quantidades que o relato deve informar: crianças observadas em cada visita por braço⟧
print(v.groupby(["month", "program"]).size().unstack().T.to_string())
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Counts and means by visit", "Contagens e médias por visita", '''
# 1. ⟦Counts, means and standard deviations (cell of Section 11.2)|Contagens, médias e desvios padrão (célula da Seção 11.2)⟧
print(n, n * J, len(v), int((per == J).sum()))
print(v.groupby(["program", "month"])["fev1"].agg(["count", "mean", "std"]).round(1).T.to_string())
''')
ex(2, "Dropout model", "Modelo de perda de seguimento", '''
# 1. ⟦Odds ratios (cell of Section 11.2)|Razões de chances (célula da Seção 11.2)⟧
print(round(np.exp(lg.params["lowfev"]), 2), round(np.exp(lg.params["program"]), 2))
''')
ex(3, "Observed and not observed", "Observadas e não observadas", '''
# 1. ⟦Baseline FEV1 (cell of Section 11.2)|VEF1 basal (célula da Seção 11.2)⟧
print(w.groupby(["program", "obs24"])[0].mean().round(1).to_dict())
''')
ex(4, "Complete cases, change, analysis of covariance", "Casos completos, mudança, análise de covariância", '''
# 1. ⟦Estimates (cell of Section 11.3)|Estimativas (célula da Seção 11.3)⟧
print(round(d[1] - d[0], 2), round(chg[1] - chg[0], 2), round(ancova.params["program"], 2))
''')
ex(5, "Last value carried forward", "Último valor levado adiante", '''
# 1. ⟦Estimate (cell of Section 11.3)|Estimativa (célula da Seção 11.3)⟧
print(locf.round(2).to_dict(), round(locf[1] - locf[0], 2))
''')
ex(6, "Three covariance structures", "Três estruturas de covariância", '''
# 1. ⟦Information criteria and effect at month 24 (cell of Section 11.4)|Critérios de informação e efeito no mês 24 (célula da Seção 11.4)⟧
for kind, npar in [("cs", 2), ("ar1", 2), ("un", 45)]:
    print(kind, round(fits[kind][3], 1), round(-2 * fits[kind][3] + 2 * npar, 1), round(-2 * fits[kind][3] + np.log(n) * npar, 1), round(fits[kind][0][J + 7], 2), round(np.sqrt(fits[kind][1][J + 7, J + 7]), 2))
''')
ex(7, "Standard deviations and correlations", "Desvios padrão e correlações", '''
# 1. ⟦Unstructured fit (cell of Section 11.4)|Ajuste não estruturado (célula da Seção 11.4)⟧
print(np.round(sd, 1).tolist(), np.round([Rm[i, i + 1] for i in range(J - 1)], 2).tolist(), round(Rm[0, 8], 2))
''')
ex(8, "Growth-curve model", "Modelo de curva de crescimento", '''
# 1. ⟦Slope difference, effect at month 24, random effects (cell of Section 11.6)|Diferença de inclinação, efeito no mês 24, efeitos aleatórios (célula da Seção 11.6)⟧
print(round(mm.params["month:program"], 4), round(est, 2), np.round(mm.cov_re.values, 3).tolist(), round(mm.scale, 2))
''')
ex(9, "Random intercept only", "Só intercepto aleatório", '''
# 1. ⟦Standard errors of the slope difference (cell of Section 11.6)|Erros padrão da diferença de inclinação (célula da Seção 11.6)⟧
print(round(mi.bse["month:program"], 4), round(mm.bse["month:program"], 4))
''')
ex(10, "Child-by-child slopes", "Inclinações criança a criança", '''
# 1. ⟦Standard deviations (cell of Section 11.6)|Desvios padrão (célula da Seção 11.6)⟧
print(len(ols), round(ols["slope"].std(), 3), round(around.std(), 3), round(blup[ols["id"]].std(), 3))
''')
ex(11, "GEE", "GEE", '''
# 1. ⟦See the lines printed in the cell of Section 11.7|Veja as linhas impressas na célula da Seção 11.7⟧
for name, cs in [("independence", sm.cov_struct.Independence()), ("exchangeable", sm.cov_struct.Exchangeable())]:
    g = smf.gee("fev1 ~ month * program + age9 + male + atopy", groups="patient_id", data=v, cov_struct=cs).fit()
    Lg = np.zeros(len(g.params))
    Lg[list(g.params.index).index("month:program")] = 24
    Lg[list(g.params.index).index("program")] = 1
    print(name, round(float(Lg @ g.params.values), 2))
print("mixed", round(float(est), 2))
''')
ex(12, "Proof of the factorization", "Prova da fatoração", '')
ex(13, "Sensitivity analysis", "Análise de sensibilidade", '''
# 1. ⟦Results (cell of Section 11.8)|Resultados (célula da Seção 11.8)⟧
print(round(completed24(), 2), [round(completed24(d), 2) for d in [-2, -6, -12]], [round(completed24(0, d), 2) for d in [2, 4, 6]], round(tip, 1))
''')
ex(14, "Time-varying covariate", "Covariável que varia no tempo", '''
# 1. ⟦Program effect with the exacerbation in the model (cell of Section 11.9)|Efeito do programa com a exacerbação no modelo (célula da Seção 11.9)⟧
print(round(bt[J + 7], 2), round(bt[-1], 2))
''')
ex(15, "Repeated trials", "Ensaios repetidos", '''
# 1. ⟦Means of the 60 repetitions (cell of Section 11.8)|Médias das 60 repetições (célula da Seção 11.8)⟧
print(sim[["complete_case", "locf", "gee_independence", "mixed_slope", "mmrm_un"]].mean().round(2).to_dict())
''')

SECTIONS = [
    ("11.1", "Introduction", "Introdução", "The committee asks nine questions; the data are read below.", "O comitê faz nove perguntas; os dados são lidos abaixo.", "load"),
    ("11.2", "Describing repeated measures", "Descrevendo medidas repetidas", "How should the repeated measures and the missing visits be described?", "Como descrever as medidas repetidas e as visitas perdidas?", "s2"),
    ("11.3", "Last visit, change scores, and analysis of covariance", "Última visita, escores de mudança e análise de covariância", "Can the groups be compared at the last visit?", "Os grupos podem ser comparados na última visita?", "s3"),
    ("11.4", "Correlation among repeated measures", "Correlação entre medidas repetidas", "How correlated are the repeated measures?", "Quão correlacionadas são as medidas repetidas?", "s4"),
    ("11.5", "The mixed model for repeated measures", "O modelo misto para medidas repetidas", "What is the effect of the program over time?", "Qual é o efeito do programa ao longo do tempo?", "s5"),
    ("11.6", "Growth curves: random intercepts and slopes", "Curvas de crescimento: interceptos e inclinações aleatórios", "Can a trajectory model give the same answer?", "Um modelo de trajetória pode dar a mesma resposta?", "s6"),
    ("11.7", "Marginal and mixed models with missing visits", "Modelos marginais e mistos com visitas perdidas", "Do they agree when visits are missing?", "Concordam quando há visitas perdidas?", "s7"),
    ("11.8", "Dropout: assumptions and sensitivity", "Perda de seguimento: pressupostos e sensibilidade", "What does dropout do to the result?", "O que a perda de seguimento faz com o resultado?", "s8"),
    ("11.9", "Covariates that change over time", "Covariáveis que mudam no tempo", "What about the exacerbations?", "E as exacerbações?", "s9"),
    ("11.10", "Reporting a longitudinal analysis", "Relatando uma análise longitudinal", "What must the report state?", "O que o relato deve informar?", "s10"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch11" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        part_a.append(("code", C[key]))
    exs = []
    for n_ in range(1, 16):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
