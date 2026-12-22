"""All code cells of the Chapter 12 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; the pooling, the heterogeneity estimators, the funnel tests and the rare-event methods are written out in loops (two small functions only, the REML likelihood and the Paule-Mandel equation, because scipy needs them).
The case: 24 randomized trials of probiotics to prevent antibiotic-associated diarrhea in children."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 12 · Systematic Reviews and Meta-Analysis: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, 24 randomized trials of probiotics against antibiotic-associated diarrhea in children, through the committee's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/probiotic_trials.csv`: 24 rows, one per trial, and ten columns: `study`, `year`, `high_dose`, `risk_of_bias`, `n_prob`, `events_prob`, `n_ctrl`, `events_ctrl`, `severe_prob`, `severe_ctrl`. `data/unpublished_by_construction.csv` holds the 19 trials that the simulator did not publish (the reviewers could not see them; used only in Section 12.10 and Exercise 16).

**Methods.** The inverse-variance pooling, Cochran's Q, the estimators of tau-squared, the random-effects and Hartung-Knapp intervals, the prediction interval, the meta-regression, the funnel tests, the cumulative and leave-one-out analyses, and the rare-event methods are written out in loops, and checked against the book. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 12 · Revisões Sistemáticas e Metanálise: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, 24 ensaios aleatorizados de probióticos contra a diarreia associada a antibióticos em crianças, pelas perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/probiotic_trials.csv`: 24 linhas, uma por ensaio, e dez colunas: `study`, `year`, `high_dose`, `risk_of_bias`, `n_prob`, `events_prob`, `n_ctrl`, `events_ctrl`, `severe_prob`, `severe_ctrl`. `data/unpublished_by_construction.csv` guarda os 19 ensaios que o simulador não publicou (os revisores não podiam vê-los; usado só na Seção 12.10 e no Exercício 16).

**Métodos.** A combinação por variância inversa, o Q de Cochran, os estimadores de tau ao quadrado, os intervalos de efeitos aleatórios e de Hartung-Knapp, o intervalo de predição, a metarregressão, os testes de funil, as análises cumulativa e de omitir um e os métodos para eventos raros são escritos em laços e conferidos com o livro. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 12, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any probiotic.|Dados sintéticos (semente 12, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de probiótico algum.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the file: one row is one trial|Leia o arquivo: uma linha é um ensaio⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats, optimize

d = pd.read_csv("data/probiotic_trials.csv")
k = len(d)

# 2. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Trials:|Ensaios:⟧", k, ", ⟦years:|anos:⟧", d["year"].min(), "-", d["year"].max(), ", ⟦high dose:|dose alta:⟧", int(d["high_dose"].sum()), ", ⟦risk of bias:|risco de viés:⟧", d["risk_of_bias"].value_counts().to_dict())
print("⟦children: probiotic, control, total:|crianças: probiótico, controle, total:⟧", d["n_prob"].sum(), d["n_ctrl"].sum(), d["n_prob"].sum() + d["n_ctrl"].sum(), "; ⟦events:|eventos:⟧", d["events_prob"].sum(), d["events_ctrl"].sum(), "; ⟦crude risks:|riscos brutos:⟧", round(d["events_prob"].sum() / d["n_prob"].sum(), 3), round(d["events_ctrl"].sum() / d["n_ctrl"].sum(), 3))
print("⟦control arm size: median, min, max:|tamanho do braço controle: mediana, mín, máx:⟧", d["n_ctrl"].median(), d["n_ctrl"].min(), d["n_ctrl"].max(), "; ⟦control risk: median, range:|risco no controle: mediana, faixa:⟧", round((d["events_ctrl"] / d["n_ctrl"]).median(), 3), round((d["events_ctrl"] / d["n_ctrl"]).min(), 3), round((d["events_ctrl"] / d["n_ctrl"]).max(), 3))
''')
C["s3"] = R('''
# 1. ⟦Odds ratio, risk ratio and risk difference of each trial, with standard errors|Razão de chances, razão de riscos e diferença de riscos de cada ensaio, com erros padrão⟧
a = d["events_prob"]
b = d["n_prob"] - d["events_prob"]
c = d["events_ctrl"]
e = d["n_ctrl"] - d["events_ctrl"]
d["lor"] = np.log(a * e / (b * c))
d["se_lor"] = np.sqrt(1 / a + 1 / b + 1 / c + 1 / e)
d["lrr"] = np.log((a / d["n_prob"]) / (c / d["n_ctrl"]))
d["se_lrr"] = np.sqrt(1 / a - 1 / d["n_prob"] + 1 / c - 1 / d["n_ctrl"])
d["rd"] = a / d["n_prob"] - c / d["n_ctrl"]
d["se_rd"] = np.sqrt(a / d["n_prob"] * (1 - a / d["n_prob"]) / d["n_prob"] + c / d["n_ctrl"] * (1 - c / d["n_ctrl"]) / d["n_ctrl"])
for s in [1, 4, 17]:
    r = d[d["study"] == s].iloc[0]
    print("⟦trial|ensaio⟧", s, ": log OR", round(r["lor"], 3), ", se", round(r["se_lor"], 3), ", OR", round(np.exp(r["lor"]), 2), "(", round(np.exp(r["lor"] - 1.96 * r["se_lor"]), 2), ",", round(np.exp(r["lor"] + 1.96 * r["se_lor"]), 2), ") , RR", round(np.exp(r["lrr"]), 2), ", RD", round(r["rd"], 3))
print("⟦range of the 24 odds ratios:|faixa das 24 razões de chances:⟧", round(np.exp(d["lor"]).min(), 2), round(np.exp(d["lor"]).max(), 2))
print("⟦crude pooled OR and RR (counts added across trials):|RC e RR brutas (contagens somadas entre ensaios):⟧", round((d["events_prob"].sum() / (d["n_prob"].sum() - d["events_prob"].sum())) / (d["events_ctrl"].sum() / (d["n_ctrl"].sum() - d["events_ctrl"].sum())), 3), round((d["events_prob"].sum() / d["n_prob"].sum()) / (d["events_ctrl"].sum() / d["n_ctrl"].sum()), 3))
''')
C["s4"] = R('''
# 1. ⟦Common-effect (inverse-variance) pooling of the log odds ratio|Combinação de efeito comum (variância inversa) do log da razão de chances⟧
y = d["lor"].to_numpy()
se = d["se_lor"].to_numpy()
w = 1 / se ** 2
pooled = (w * y).sum() / w.sum()
se_pooled = np.sqrt(1 / w.sum())
print("⟦pooled log OR =|log da RC agrupado =⟧", round(pooled, 4), ", se =", round(se_pooled, 4), ", OR =", round(np.exp(pooled), 3), "(", round(np.exp(pooled - 1.96 * se_pooled), 3), ",", round(np.exp(pooled + 1.96 * se_pooled), 3), ") , z =", round(pooled / se_pooled, 2))
share = w / w.sum()
print("⟦largest and smallest weight (%), trial numbers:|maior e menor peso (%), números dos ensaios:⟧", round(100 * share.max(), 1), round(100 * share.min(), 1), d["study"][share.argmax()], d["study"][share.argmin()], "; ⟦five largest together:|cinco maiores juntos:⟧", round(100 * np.sort(share)[-5:].sum(), 1))
for s_ in [17, 19]:
    i_ = int(np.flatnonzero((d["study"] == s_).to_numpy())[0])
    print("⟦trial|ensaio⟧", s_, ": ⟦children|crianças⟧", int(d["n_prob"].iloc[i_] + d["n_ctrl"].iloc[i_]), ", ⟦events|eventos⟧", int(d["events_prob"].iloc[i_] + d["events_ctrl"].iloc[i_]), ", ⟦common-effect weight (%)|peso no efeito comum (%)⟧", round(100 * share[i_], 1))
''')
C["s5"] = R('''
# 1. ⟦Cochran's Q, H and I-squared|Q de Cochran, H e I ao quadrado⟧
q = (w * (y - pooled) ** 2).sum()
print("Q =", round(q, 2), ", df =", k - 1, ", p =", stats.chi2.sf(q, k - 1), ", H =", round(np.sqrt(q / (k - 1)), 2), ", I2 =", round(100 * (q - (k - 1)) / q, 1), "%")
H = np.sqrt(q / (k - 1))
se_logH = 0.5 * (np.log(q) - np.log(k - 1)) / (np.sqrt(2 * q) - np.sqrt(2 * k - 3))
H_lo = np.exp(np.log(H) - 1.96 * se_logH)
H_hi = np.exp(np.log(H) + 1.96 * se_logH)
print("H ⟦95% interval:|intervalo de 95%:⟧", round(H_lo, 2), round(H_hi, 2), ", I2 ⟦95% interval:|intervalo de 95%:⟧", round(100 * (1 - 1 / H_lo ** 2), 1), "%", round(100 * (1 - 1 / H_hi ** 2), 1), "%")
''')
C["s6"] = R('''
# 1. ⟦DerSimonian-Laird tau-squared from its moment formula|tau ao quadrado de DerSimonian-Laird pela fórmula de momentos⟧
c_dl = w.sum() - (w ** 2).sum() / w.sum()
tau2_dl = max(0, (q - (k - 1)) / c_dl)
print("sum w =", round(w.sum(), 2), ", sum w2 / sum w =", round((w ** 2).sum() / w.sum(), 2), ", C =", round(c_dl, 2), ", tau2 (DL) =", round(tau2_dl, 4), ", tau =", round(np.sqrt(tau2_dl), 3))

# 2. ⟦REML: minimize the restricted negative log-likelihood over log tau-squared|REML: minimize a log-verossimilhança restrita negativa sobre o log de tau ao quadrado⟧
def neg_reml(log_t2):
    t2 = np.exp(log_t2)
    wt = 1 / (se ** 2 + t2)
    mu_t = (wt * y).sum() / wt.sum()
    return 0.5 * (np.log(se ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (y - mu_t) ** 2).sum())

res_reml = optimize.minimize_scalar(neg_reml, bounds=(-12, 3), method="bounded")
tau2_reml = float(np.exp(res_reml.x))

# 3. ⟦Paule-Mandel: the tau-squared for which the generalized Q equals k - 1|Paule-Mandel: o tau ao quadrado para o qual o Q generalizado é igual a k - 1⟧
def q_general(t2):
    wt = 1 / (se ** 2 + t2)
    mu_t = (wt * y).sum() / wt.sum()
    return (wt * (y - mu_t) ** 2).sum()

tau2_pm = optimize.brentq(lambda t2: q_general(t2) - (k - 1), 0, 10)
print("tau2: DL", round(tau2_dl, 4), ", REML", round(tau2_reml, 4), ", Paule-Mandel", round(tau2_pm, 4), "(tau", round(np.sqrt(tau2_pm), 3), ")")

# 4. ⟦Q-profile 95% interval for tau-squared|Intervalo de 95% do perfil de Q para tau ao quadrado⟧
lo = optimize.brentq(lambda t2: q_general(t2) - stats.chi2.ppf(0.975, k - 1), 0, 5)
hi = optimize.brentq(lambda t2: q_general(t2) - stats.chi2.ppf(0.025, k - 1), 0, 20)
print("tau2 ⟦Q-profile interval:|intervalo do perfil de Q:⟧", round(lo, 3), "to", round(hi, 3), ", tau", round(np.sqrt(lo), 3), "to", round(np.sqrt(hi), 3))
''')
C["s7"] = R('''
# 1. ⟦Random-effects pooling with each estimator of tau-squared|Combinação de efeitos aleatórios com cada estimador de tau ao quadrado⟧
for name, t2 in [("DL", tau2_dl), ("REML", tau2_reml), ("PM", tau2_pm)]:
    wr_t = 1 / (se ** 2 + t2)
    mu_re = (wr_t * y).sum() / wr_t.sum()
    se_re = np.sqrt(1 / wr_t.sum())
    print(name, ": log OR =", round(mu_re, 4), ", se =", round(se_re, 4), ", OR =", round(np.exp(mu_re), 3), "(", round(np.exp(mu_re - 1.96 * se_re), 3), ",", round(np.exp(mu_re + 1.96 * se_re), 3), ") , z =", round(mu_re / se_re, 2))
wr = 1 / (se ** 2 + tau2_reml)
mu_reml = (wr * y).sum() / wr.sum()
se_reml = np.sqrt(1 / wr.sum())
share_re = wr / wr.sum()
print("⟦REML weights (%): trial 17, trial 13, five largest:|pesos REML (%): ensaio 17, ensaio 13, cinco maiores:⟧", round(100 * share_re[16], 1), round(100 * share_re[12], 1), round(100 * np.sort(share_re)[-5:].sum(), 1))

# 2. ⟦Hartung-Knapp-Sidik-Jonkman interval|Intervalo de Hartung-Knapp-Sidik-Jonkman⟧
q_hk = (wr * (y - mu_reml) ** 2).sum() / (k - 1)
se_hk = np.sqrt(max(1, q_hk) / wr.sum())
t_crit = stats.t.ppf(0.975, k - 1)
print("HKSJ: se =", round(se_hk, 4), ", ⟦ratio to the Wald se =|razão ao erro padrão de Wald =⟧", round(se_hk / se_reml, 3), ", ⟦OR interval|intervalo da razão de chances⟧", round(np.exp(mu_reml - t_crit * se_hk), 3), "⟦to|a⟧", round(np.exp(mu_reml + t_crit * se_hk), 3))

# 3. ⟦Coverage of the Wald and the HKSJ intervals with few studies (simulation, true tau-squared 0.15)|Cobertura dos intervalos de Wald e de HKSJ com poucos estudos (simulação, tau ao quadrado verdadeiro 0,15)⟧
rng = np.random.default_rng(3)
for kk in [5, 10, 24]:
    cover_wald = 0
    cover_hk = 0
    for rep in range(4000):
        s_i = rng.uniform(0.15, 0.5, kk)
        yy = rng.normal(0, np.sqrt(0.15 + s_i ** 2))
        ww = 1 / s_i ** 2
        qq = (ww * (yy - (ww * yy).sum() / ww.sum()) ** 2).sum()
        tt = max(0, (qq - (kk - 1)) / (ww.sum() - (ww ** 2).sum() / ww.sum()))
        wt = 1 / (s_i ** 2 + tt)
        mm = (wt * yy).sum() / wt.sum()
        cover_wald = cover_wald + (abs(mm) <= 1.96 * np.sqrt(1 / wt.sum()))
        sh = np.sqrt(max(1, (wt * (yy - mm) ** 2).sum() / (kk - 1)) / wt.sum())
        cover_hk = cover_hk + (abs(mm) <= stats.t.ppf(0.975, kk - 1) * sh)
    print("k =", kk, ": ⟦coverage of Wald (DL), of HKSJ:|cobertura de Wald (DL), de HKSJ:⟧", round(cover_wald / 4000, 3), round(cover_hk / 4000, 3))
''')
C["s8"] = R('''
# 1. ⟦95% prediction interval (REML)|Intervalo de predição de 95% (REML)⟧
t_pred = stats.t.ppf(0.975, k - 2)
half_pred = t_pred * np.sqrt(tau2_reml + se_reml ** 2)
print("⟦prediction interval for the odds ratio:|intervalo de predição para a razão de chances:⟧", round(np.exp(mu_reml - half_pred), 3), "to", round(np.exp(mu_reml + half_pred), 3))
print("⟦probability that the true effect in a new trial is above 1:|probabilidade de o efeito verdadeiro de um novo ensaio estar acima de 1:⟧", round(1 - stats.norm.cdf((0 - mu_reml) / np.sqrt(tau2_reml + se_reml ** 2)), 3))
''')
C["s9"] = R('''
# 1. ⟦Subgroups by dose: random-effects pooling within each subgroup|Subgrupos por dose: combinação de efeitos aleatórios dentro de cada subgrupo⟧
sub_est = {}
for dose in [0, 1]:
    part = d[d["high_dose"] == dose]
    ys = part["lor"].to_numpy()
    ss = part["se_lor"].to_numpy()
    ws = 1 / ss ** 2
    qs = (ws * (ys - (ws * ys).sum() / ws.sum()) ** 2).sum()

    def neg_reml_sub(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2s = float(np.exp(optimize.minimize_scalar(neg_reml_sub, bounds=(-12, 3), method="bounded").x))
    wts = 1 / (ss ** 2 + t2s)
    mus = (wts * ys).sum() / wts.sum()
    ses = np.sqrt(1 / wts.sum())
    sub_est[dose] = (mus, ses)
    print("⟦high dose =|dose alta =⟧", dose, ": k =", len(part), ", tau2 =", round(t2s, 4), ", OR =", round(np.exp(mus), 3), "(", round(np.exp(mus - 1.96 * ses), 3), ",", round(np.exp(mus + 1.96 * ses), 3), ") , Q =", round(qs, 2), ", I2 =", round(100 * max(0, (qs - (len(part) - 1)) / qs), 1), "%")
q_between = (sub_est[1][0] - sub_est[0][0]) ** 2 / (sub_est[1][1] ** 2 + sub_est[0][1] ** 2)
print("⟦difference between subgroups: Q =|diferença entre subgrupos: Q =⟧", round(q_between, 2), ", p =", round(stats.chi2.sf(q_between, 1), 4), ", ⟦ratio of ORs =|razão das RC =⟧", round(np.exp(sub_est[1][0] - sub_est[0][0]), 3))

# 2. ⟦Meta-regression: REML for tau-squared, then weighted least squares|Metarregressão: REML para tau ao quadrado, depois mínimos quadrados ponderados⟧
d["p_c"] = d["events_ctrl"] / d["n_ctrl"]
d["logit_pc"] = np.log(d["p_c"] / (1 - d["p_c"])) - np.log(0.25 / 0.75)
d["year_c"] = (d["year"] - 2014) / 10
d["rob_high"] = (d["risk_of_bias"] == "high").astype(int)
for cols in [["high_dose"], ["year_c"], ["logit_pc"], ["high_dose", "rob_high"]]:
    X = np.column_stack([np.ones(k)] + [d[col].to_numpy().astype(float) for col in cols])

    def neg_reml_reg(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (se ** 2 + t2)
        V = np.linalg.inv(X.T @ (X * wt[:, None]))
        beta = V @ X.T @ (wt * y)
        return 0.5 * (np.log(se ** 2 + t2).sum() + np.linalg.slogdet(np.linalg.inv(V))[1] + (wt * (y - X @ beta) ** 2).sum())

    t2_reg = float(np.exp(optimize.minimize_scalar(neg_reml_reg, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (se ** 2 + t2_reg)
    V = np.linalg.inv(X.T @ (X * wt[:, None]))
    beta = V @ X.T @ (wt * y)
    print(cols, ": tau2 =", round(t2_reg, 4), ", ⟦coefficients:|coeficientes:⟧", np.round(beta, 3), ", se", np.round(np.sqrt(np.diag(V)), 3), ", p", np.round(2 * stats.norm.sf(np.abs(beta / np.sqrt(np.diag(V)))), 3))

# 3. ⟦Pooling by risk of bias, and without the trials at high risk of bias|Combinação por risco de viés, e sem os ensaios de alto risco de viés⟧
for label in ["low", "some", "high"]:
    part = d[d["risk_of_bias"] == label]
    ys = part["lor"].to_numpy()
    ss = part["se_lor"].to_numpy()

    def neg_reml_rob(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2r = float(np.exp(optimize.minimize_scalar(neg_reml_rob, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2r)
    mu_r = (wt * ys).sum() / wt.sum()
    se_r = np.sqrt(1 / wt.sum())
    print(label, ": k =", len(part), ", OR =", round(np.exp(mu_r), 3), "(", round(np.exp(mu_r - 1.96 * se_r), 3), ",", round(np.exp(mu_r + 1.96 * se_r), 3), ")")
print("⟦crosstab of dose and risk of bias:|tabela cruzada de dose e risco de viés:⟧", pd.crosstab(d["high_dose"], d["risk_of_bias"]).to_dict())
''')
C["s10"] = R('''
# 1. ⟦Egger regression: standardized effect on precision|Regressão de Egger: efeito padronizado sobre a precisão⟧
egger = sm.OLS(y / se, sm.add_constant(1 / se)).fit()
print("Egger: ⟦intercept =|intercepto =⟧", round(egger.params[0], 3), ", se =", round(egger.bse[0], 3), ", p =", round(egger.pvalues[0], 4), ", ⟦slope =|inclinação =⟧", round(egger.params[1], 3))
tau_b, p_b = stats.kendalltau((y - pooled) / np.sqrt(se ** 2 - se_pooled ** 2), se ** 2)
print("⟦Begg-type rank correlation:|correlação de postos do tipo Begg:⟧", round(tau_b, 3), ", p =", round(p_b, 4))

# 2. ⟦The 12 most precise against the 12 least precise trials|Os 12 ensaios mais precisos contra os 12 menos precisos⟧
order = np.argsort(se)
for label, idx in [("⟦most precise|mais precisos⟧", order[:12]), ("⟦least precise|menos precisos⟧", order[12:])]:
    ys = y[idx]
    ss = se[idx]

    def neg_reml_half(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2h = float(np.exp(optimize.minimize_scalar(neg_reml_half, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2h)
    mu_h = (wt * ys).sum() / wt.sum()
    se_h = np.sqrt(1 / wt.sum())
    print(label, ": OR =", round(np.exp(mu_h), 3), "(", round(np.exp(mu_h - 1.96 * se_h), 3), ",", round(np.exp(mu_h + 1.96 * se_h), 3), ")")

# 3. ⟦Published against all trials, known only by construction|Publicados contra todos os ensaios, conhecidos só por construção⟧
u = pd.read_csv("data/unpublished_by_construction.csv")
ua = u["events_prob"]
ub = u["n_prob"] - u["events_prob"]
uc = u["events_ctrl"]
ue = u["n_ctrl"] - u["events_ctrl"]
u_lor = np.log(ua * ue / (ub * uc)).to_numpy()
u_se = np.sqrt(1 / ua + 1 / ub + 1 / uc + 1 / ue).to_numpy()
for label, ys, ss in [("⟦all 43|todos os 43⟧", np.r_[y, u_lor], np.r_[se, u_se]), ("⟦19 unpublished|19 não publicados⟧", u_lor, u_se)]:

    def neg_reml_all(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    res_all = optimize.minimize_scalar(neg_reml_all, bounds=(-12, 3), method="bounded")
    t2a = float(np.exp(res_all.x)) if res_all.x > -11 else 0.0
    wt = 1 / (ss ** 2 + t2a)
    mu_a = (wt * ys).sum() / wt.sum()
    se_a = np.sqrt(1 / wt.sum())
    print(label, ": OR =", round(np.exp(mu_a), 3), "(", round(np.exp(mu_a - 1.96 * se_a), 3), ",", round(np.exp(mu_a + 1.96 * se_a), 3), ") , tau2 =", round(t2a, 3))
print("⟦unpublished: trials, median size in the control and probiotic arms, with a significant benefit:|não publicados: ensaios, tamanho mediano nos braços controle e do probiótico, com benefício significativo:⟧", len(u), u["n_ctrl"].median(), u["n_prob"].median(), int((u_lor / u_se < -1.96).sum()))

# 4. ⟦Trim-and-fill (L0 estimator, fixed-effect center), looking for missing trials on the side of harm|Trim-and-fill (estimador L0, centro de efeito fixo), procurando ensaios ausentes do lado do dano⟧
y_flip = -y
k0 = 0
for it in range(50):
    order_tf = np.argsort(y_flip)
    keep_tf = order_tf[:k - k0]
    w_tf = 1 / se[keep_tf] ** 2
    mu_tf = (w_tf * y_flip[keep_tf]).sum() / w_tf.sum()
    dev = y_flip - mu_tf
    ranks = stats.rankdata(np.abs(dev))
    T_n = ranks[dev > 0].sum()
    L0 = (4 * T_n - k * (k + 1)) / (2 * k - 1)
    new_k0 = max(0, int(round(L0)))
    if new_k0 == k0:
        break
    k0 = new_k0
trimmed = np.argsort(y_flip)[k - k0:]
y_fill = np.r_[y, -(2 * mu_tf - y_flip[trimmed])]
se_fill = np.r_[se, se[trimmed]]

def neg_reml_fill(log_t2):
    t2 = np.exp(log_t2)
    wt = 1 / (se_fill ** 2 + t2)
    mu_t = (wt * y_fill).sum() / wt.sum()
    return 0.5 * (np.log(se_fill ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (y_fill - mu_t) ** 2).sum())

t2_fill = float(np.exp(optimize.minimize_scalar(neg_reml_fill, bounds=(-12, 3), method="bounded").x))
wt = 1 / (se_fill ** 2 + t2_fill)
mu_fill = (wt * y_fill).sum() / wt.sum()
se_fill_pooled = np.sqrt(1 / wt.sum())
print("L0 =", round(L0, 3), ", ⟦missing trials:|ensaios ausentes:⟧", k0, ", ⟦trimmed trials:|ensaios aparados:⟧", d["study"].to_numpy()[trimmed], ", ⟦pooled OR with the filled trials:|RC agrupada com os ensaios preenchidos:⟧", round(np.exp(mu_fill), 3), "(", round(np.exp(mu_fill - 1.96 * se_fill_pooled), 3), ",", round(np.exp(mu_fill + 1.96 * se_fill_pooled), 3), ")")
''')
C["s11"] = R('''
# 1. ⟦Cumulative random-effects meta-analysis by year (REML)|Metanálise cumulativa de efeitos aleatórios por ano (REML)⟧
for year in sorted(d["year"].unique()):
    part = d[d["year"] <= year]
    if len(part) < 3:
        continue
    ys = part["lor"].to_numpy()
    ss = part["se_lor"].to_numpy()

    def neg_reml_cum(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2c = float(np.exp(optimize.minimize_scalar(neg_reml_cum, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2c)
    mu_c = (wt * ys).sum() / wt.sum()
    se_c = np.sqrt(1 / wt.sum())
    print("⟦to|até⟧", year, ": k =", len(part), ", OR =", round(np.exp(mu_c), 3), "(", round(np.exp(mu_c - 1.96 * se_c), 3), ",", round(np.exp(mu_c + 1.96 * se_c), 3), ")")

# 2. ⟦Leave one trial out|Omitir um ensaio por vez⟧
loo = []
for i in range(k):
    keep = np.arange(k) != i
    ys = y[keep]
    ss = se[keep]

    def neg_reml_loo(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2l = float(np.exp(optimize.minimize_scalar(neg_reml_loo, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2l)
    mu_l = (wt * ys).sum() / wt.sum()
    se_l = np.sqrt(1 / wt.sum())
    loo.append((np.exp(mu_l), np.exp(mu_l + 1.96 * se_l)))
loo = np.array(loo)
print("⟦leave-one-out OR: minimum (omitting trial), maximum (omitting trial), largest upper limit:|RC ao omitir um: mínimo (omitindo o ensaio), máximo (omitindo o ensaio), maior limite superior:⟧", round(loo[:, 0].min(), 3), loo[:, 0].argmin() + 1, round(loo[:, 0].max(), 3), loo[:, 0].argmax() + 1, round(loo[:, 1].max(), 3))

# 3. ⟦Excluding the trials at high risk of bias; risk ratio and risk difference|Excluindo os ensaios de alto risco de viés; razão de riscos e diferença de riscos⟧
keep = (d["risk_of_bias"] != "high").to_numpy()
ys = y[keep]
ss = se[keep]

def neg_reml_nobias(log_t2):
    t2 = np.exp(log_t2)
    wt = 1 / (ss ** 2 + t2)
    mu_t = (wt * ys).sum() / wt.sum()
    return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

t2n = float(np.exp(optimize.minimize_scalar(neg_reml_nobias, bounds=(-12, 3), method="bounded").x))
wt = 1 / (ss ** 2 + t2n)
mu_n = (wt * ys).sum() / wt.sum()
se_n = np.sqrt(1 / wt.sum())
print("⟦without high risk of bias: k, OR:|sem alto risco de viés: k, RC:⟧", keep.sum(), round(np.exp(mu_n), 3), "(", round(np.exp(mu_n - 1.96 * se_n), 3), ",", round(np.exp(mu_n + 1.96 * se_n), 3), ")")
for name, col_y, col_s in [("⟦risk ratio|razão de riscos⟧", "lrr", "se_lrr"), ("⟦risk difference|diferença de riscos⟧", "rd", "se_rd")]:
    ys = d[col_y].to_numpy()
    ss = d[col_s].to_numpy()

    def neg_reml_measure(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2m = float(np.exp(optimize.minimize_scalar(neg_reml_measure, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2m)
    mu_m = (wt * ys).sum() / wt.sum()
    se_m = np.sqrt(1 / wt.sum())
    if col_y == "lrr":
        rr_mu = mu_m
        print(name, ": tau2 =", round(t2m, 4), ", RR =", round(np.exp(mu_m), 3), "(", round(np.exp(mu_m - 1.96 * se_m), 3), ",", round(np.exp(mu_m + 1.96 * se_m), 3), ")")
    else:
        print(name, ": tau2 =", round(t2m, 5), ",", round(mu_m, 4), "(", round(mu_m - 1.96 * se_m, 4), ",", round(mu_m + 1.96 * se_m, 4), ")")
''')
C["s12"] = R('''
# 1. ⟦Severe diarrhea: events, zero cells|Diarreia grave: eventos, células zero⟧
sa = d["severe_prob"].to_numpy()
sc = d["severe_ctrl"].to_numpy()
nt = d["n_prob"].to_numpy()
nc = d["n_ctrl"].to_numpy()
sb = nt - sa
se_ = nc - sc
print("⟦events: probiotic, control:|eventos: probiótico, controle:⟧", sa.sum(), sc.sum(), ", ⟦trials with a zero in exactly one arm, in both arms:|ensaios com zero em exatamente um braço, nos dois braços:⟧", int(((sa == 0) ^ (sc == 0)).sum()), int(((sa == 0) & (sc == 0)).sum()))

# 2. ⟦Peto and Mantel-Haenszel odds ratios|Razões de chances de Peto e de Mantel-Haenszel⟧
expected = (sa + sc) * nt / (nt + nc)
var_peto = (sa + sc) * (sb + se_) * nt * nc / ((nt + nc) ** 2 * (nt + nc - 1))
log_peto = (sa - expected).sum() / var_peto.sum()
se_peto = 1 / np.sqrt(var_peto.sum())
print("Peto: OR =", round(np.exp(log_peto), 3), "(", round(np.exp(log_peto - 1.96 * se_peto), 3), ",", round(np.exp(log_peto + 1.96 * se_peto), 3), ")")
N_ = nt + nc
R_ = (sa * se_ / N_).sum()
S_ = (sb * sc / N_).sum()
P_i = (sa + se_) / N_
Q_i = (sb + sc) / N_
R_i = sa * se_ / N_
S_i = sb * sc / N_
var_mh = (P_i * R_i).sum() / (2 * R_ ** 2) + (P_i * S_i + Q_i * R_i).sum() / (2 * R_ * S_) + (Q_i * S_i).sum() / (2 * S_ ** 2)
print("Mantel-Haenszel: OR =", round(R_ / S_, 3), "(", round(np.exp(np.log(R_ / S_) - 1.96 * np.sqrt(var_mh)), 3), ",", round(np.exp(np.log(R_ / S_) + 1.96 * np.sqrt(var_mh)), 3), ")")

# 3. ⟦Inverse variance with 0.5 added to trials with a zero cell, with and without the double-zero trials|Variância inversa com 0,5 somado aos ensaios com célula zero, com e sem os ensaios de duplo zero⟧
any_zero = (sa == 0) | (sc == 0)
a2 = np.where(any_zero, sa + 0.5, sa)
b2 = np.where(any_zero, sb + 0.5, sb)
c2 = np.where(any_zero, sc + 0.5, sc)
e2 = np.where(any_zero, se_ + 0.5, se_)
lo_all = np.log(a2 * e2 / (b2 * c2))
se_all = np.sqrt(1 / a2 + 1 / b2 + 1 / c2 + 1 / e2)
not_double = ~((sa == 0) & (sc == 0))
for label, mask in [("⟦24 trials|24 ensaios⟧", np.ones(k, dtype=bool)), ("⟦double-zero trials dropped|ensaios de duplo zero excluídos⟧", not_double)]:
    ys = lo_all[mask]
    ss = se_all[mask]

    def neg_reml_rare(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2r = float(np.exp(optimize.minimize_scalar(neg_reml_rare, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2r)
    mu_r = (wt * ys).sum() / wt.sum()
    se_r = np.sqrt(1 / wt.sum())
    print(label, ": OR =", round(np.exp(mu_r), 3), "(", round(np.exp(mu_r - 1.96 * se_r), 3), ",", round(np.exp(mu_r + 1.96 * se_r), 3), ")")

# 4. ⟦A constant added to all cells, and logistic regression with a separate intercept per trial|Uma constante somada a todas as células, e regressão logística com intercepto próprio por ensaio⟧
for const in [0.1, 0.5, 1.0]:
    a3 = sa + const
    b3 = sb + const
    c3 = sc + const
    e3 = se_ + const
    ys = np.log(a3 * e3 / (b3 * c3))
    ss = np.sqrt(1 / a3 + 1 / b3 + 1 / c3 + 1 / e3)

    def neg_reml_const(log_t2):
        t2 = np.exp(log_t2)
        wt = 1 / (ss ** 2 + t2)
        mu_t = (wt * ys).sum() / wt.sum()
        return 0.5 * (np.log(ss ** 2 + t2).sum() + np.log(wt.sum()) + (wt * (ys - mu_t) ** 2).sum())

    t2k = float(np.exp(optimize.minimize_scalar(neg_reml_const, bounds=(-12, 3), method="bounded").x))
    wt = 1 / (ss ** 2 + t2k)
    mu_k = (wt * ys).sum() / wt.sum()
    se_k = np.sqrt(1 / wt.sum())
    print("⟦constant|constante⟧", const, ": OR =", round(np.exp(mu_k), 3), "(", round(np.exp(mu_k - 1.96 * se_k), 3), ",", round(np.exp(mu_k + 1.96 * se_k), 3), ")")
long = pd.DataFrame({"study": np.r_[d["study"], d["study"]], "arm": np.r_[np.ones(k), np.zeros(k)], "ev": np.r_[sa, sc], "n": np.r_[nt, nc]})
import statsmodels.formula.api as smf
glm = smf.glm("I(ev / n) ~ C(study) + arm", long, family=sm.families.Binomial(), freq_weights=long["n"]).fit()
print("⟦logistic with a separate intercept per trial: OR =|logística com intercepto próprio por ensaio: RC =⟧", round(np.exp(glm.params["arm"]), 3), "(", round(np.exp(glm.conf_int().loc["arm", 0]), 3), ",", round(np.exp(glm.conf_int().loc["arm", 1]), 3), ")")
''')
C["s13"] = R('''
# 1. ⟦From the pooled odds ratio to the absolute effect at three baseline risks|Da razão de chances agrupada ao efeito absoluto em três riscos basais⟧
for base_risk in [0.15, 0.25, 0.35]:
    odds_new = base_risk / (1 - base_risk) * np.exp(mu_reml)
    risk_new = odds_new / (1 + odds_new)
    print("⟦baseline risk|risco basal⟧", base_risk, ": ⟦risk with the probiotic|risco com o probiótico⟧", round(risk_new, 3), ", ⟦prevented per 100:|evitados por 100:⟧", round(100 * (base_risk - risk_new), 1), ", NNT =", round(1 / (base_risk - risk_new), 1), ", ⟦rounded up|arredondado para cima⟧", int(np.ceil(1 / (base_risk - risk_new))))
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Totals and ranges", "Totais e faixas", '''
# 1. ⟦Totals, crude risks and ranges (cell of Section 12.1)|Totais, riscos brutos e faixas (célula da Seção 12.1)⟧
print(d["n_prob"].sum(), d["events_prob"].sum(), d["n_ctrl"].sum(), d["events_ctrl"].sum(), round((d["events_ctrl"] / d["n_ctrl"]).min(), 3), round((d["events_ctrl"] / d["n_ctrl"]).max(), 3))
''')
ex(2, "Effect measures of three trials", "Medidas de efeito de três ensaios", '''
# 1. ⟦Odds ratio, risk ratio and risk difference with intervals|Razão de chances, razão de riscos e diferença de riscos com intervalos⟧
for s in [1, 4, 17]:
    r = d[d["study"] == s].iloc[0]
    print(s, round(r["se_lrr"], 3), round(r["se_rd"], 3), round(np.exp(r["lrr"] - 1.96 * r["se_lrr"]), 2), round(np.exp(r["lrr"] + 1.96 * r["se_lrr"]), 2), round(r["rd"] - 1.96 * r["se_rd"], 3), round(r["rd"] + 1.96 * r["se_rd"], 3))
''')
ex(3, "Common-effect estimate", "Estimativa de efeito comum", '''
# 1. ⟦Pooled estimate and weights (cell of Section 12.4)|Estimativa agrupada e pesos (célula da Seção 12.4)⟧
print(round(pooled, 4), round(se_pooled, 4), round(np.exp(pooled), 3), round(100 * share.max(), 1), round(100 * share.min(), 1))
''')
ex(4, "Q, I-squared and the DL tau-squared", "Q, I ao quadrado e o tau ao quadrado de DL", '''
# 1. ⟦Q, H, I-squared and tau-squared (cells of Sections 12.5 and 12.6)|Q, H, I ao quadrado e tau ao quadrado (células das Seções 12.5 e 12.6)⟧
print(round(q, 2), round(np.sqrt(q / (k - 1)), 2), round(100 * (q - (k - 1)) / q, 1), round(c_dl, 2), round(tau2_dl, 4))
''')
ex(5, "REML and Paule-Mandel", "REML e Paule-Mandel", '''
# 1. ⟦Three estimates of tau-squared (cell of Section 12.6)|Três estimativas de tau ao quadrado (célula da Seção 12.6)⟧
print(round(tau2_dl, 4), round(tau2_reml, 4), round(tau2_pm, 4), round(lo, 3), round(hi, 3))
''')
ex(6, "Random-effects weights", "Pesos de efeitos aleatórios", '''
# 1. ⟦REML weights against common-effect weights|Pesos REML contra pesos de efeito comum⟧
print(round(100 * share_re[16], 1), round(100 * share[16], 1), round(100 * share_re[12], 1), round(100 * share[12], 1))
''')
ex(7, "Hartung-Knapp-Sidik-Jonkman", "Hartung-Knapp-Sidik-Jonkman", '''
# 1. ⟦HKSJ standard error and interval (cell of Section 12.7)|Erro padrão e intervalo de HKSJ (célula da Seção 12.7)⟧
print(round(se_hk, 4), round(se_reml, 4), round(q_hk, 3), round(np.exp(mu_reml - t_crit * se_hk), 3), round(np.exp(mu_reml + t_crit * se_hk), 3))
''')
ex(8, "Prediction interval", "Intervalo de predição", '''
# 1. ⟦Prediction interval and probability above 1 (cell of Section 12.8)|Intervalo de predição e probabilidade acima de 1 (célula da Seção 12.8)⟧
print(round(np.exp(mu_reml - half_pred), 3), round(np.exp(mu_reml + half_pred), 3), round(1 - stats.norm.cdf((0 - mu_reml) / np.sqrt(tau2_reml + se_reml ** 2)), 3))
''')
ex(9, "Subgroup by dose", "Subgrupo por dose", '''
# 1. ⟦Pooled odds ratio by dose and the test between subgroups (cell of Section 12.9)|Razão de chances agrupada por dose e o teste entre subgrupos (célula da Seção 12.9)⟧
print(round(np.exp(sub_est[0][0]), 3), round(np.exp(sub_est[1][0]), 3), round(q_between, 2), round(stats.chi2.sf(q_between, 1), 3))
''')
ex(10, "Meta-regression", "Metarregressão", '''
# 1. ⟦Last meta-regression fitted: dose and high risk of bias (cell of Section 12.9)|Última metarregressão ajustada: dose e alto risco de viés (célula da Seção 12.9)⟧
print(np.round(beta, 3), round(t2_reg, 4))
''')
ex(11, "Egger and the two halves", "Egger e as duas metades", '''
# 1. ⟦Egger intercept and p (cell of Section 12.10)|Intercepto de Egger e p (célula da Seção 12.10)⟧
print(round(egger.params[0], 3), round(egger.pvalues[0], 3), round(egger.params[1], 3), round(tau_b, 3), k0, round(np.exp(mu_fill), 3))
''')
ex(12, "Cumulative and leave-one-out", "Cumulativa e omitir um", '''
# 1. ⟦Leave-one-out range (cell of Section 12.11)|Faixa de omitir um (célula da Seção 12.11)⟧
print(round(loo[:, 0].min(), 3), round(loo[:, 0].max(), 3), round(loo[:, 1].max(), 3))
''')
ex(13, "Risk ratio and risk difference", "Razão de riscos e diferença de riscos", '''
# 1. ⟦See the last cell of Section 12.11|Veja a última célula da Seção 12.11⟧
print(round(np.exp(rr_mu), 3), round(mu_m, 4), round(t2m, 5))
''')
ex(14, "Rare outcome", "Desfecho raro", '''
# 1. ⟦Peto and Mantel-Haenszel (cell of Section 12.12)|Peto e Mantel-Haenszel (célula da Seção 12.12)⟧
print(round(np.exp(log_peto), 3), round(R_ / S_, 3), round(np.exp(glm.params["arm"]), 3))
''')
ex(15, "Number needed to treat", "Número necessário para tratar", '''
# 1. ⟦NNT for three baseline risks|NNT para três riscos basais⟧
for base_risk in [0.15, 0.25, 0.35]:
    odds_new = base_risk / (1 - base_risk) * np.exp(mu_reml)
    print(base_risk, round(1 / (base_risk - odds_new / (1 + odds_new)), 1), int(np.ceil(1 / (base_risk - odds_new / (1 + odds_new)))))
''')
ex(16, "Unpublished trials", "Ensaios não publicados", '''
# 1. ⟦All 43 trials and the 19 alone (cell of Section 12.10)|Os 43 ensaios e os 19 sozinhos (célula da Seção 12.10)⟧
print(len(u), round(np.exp(mu_a), 3), round(t2a, 3))
''')

SECTIONS = [
    ("12.1", "Introduction", "Introdução", "The committee asks eight questions; the data are read below.", "O comitê faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("12.3", "Effect sizes and their standard errors on the right scale", "Tamanhos de efeito e seus erros padrão na escala certa", "On what scale should each trial be summarized?", "Em que escala cada ensaio deve ser resumido?", "s3"),
    ("12.4", "The common-effect model and inverse-variance weighting", "O modelo de efeito comum e a ponderação pela variância inversa", "What does the pooled estimate say if all trials estimate the same effect?", "O que a estimativa agrupada diz se todos os ensaios estimam o mesmo efeito?", "s4"),
    ("12.5", "Heterogeneity: Cochran's Q and I-squared", "Heterogeneidade: o Q de Cochran e o I ao quadrado", "Do the trials agree with each other?", "Os ensaios concordam entre si?", "s5"),
    ("12.6", "The between-study variance τ²", "A variância entre estudos τ²", "How large are the differences between the trials?", "Quão grandes são as diferenças entre os ensaios?", "s6"),
    ("12.7", "The random-effects model", "O modelo de efeitos aleatórios", "What if the effect differs between trials?", "E se o efeito difere entre ensaios?", "s7"),
    ("12.8", "The prediction interval", "O intervalo de predição", "What will happen in a new setting?", "O que acontecerá em um cenário novo?", "s8"),
    ("12.9", "Subgroups and meta-regression", "Subgrupos e metarregressão", "Can the differences be explained?", "As diferenças podem ser explicadas?", "s9"),
    ("12.10", "Small-study effects and publication bias", "Efeitos de estudos pequenos e viés de publicação", "Are small or unpublished studies distorting the result?", "Estudos pequenos ou não publicados distorcem o resultado?", "s10"),
    ("12.11", "Cumulative meta-analysis and sensitivity analyses", "Metanálise cumulativa e análises de sensibilidade", "How sensitive is the result?", "Quão sensível é o resultado?", "s11"),
    ("12.12", "Rare outcomes and zero cells", "Desfechos raros e células zero", "What about the rare outcome?", "E o desfecho raro?", "s12"),
    ("12.13", "From a pooled estimate to a recommendation", "Da estimativa agrupada a uma recomendação", "What should the committee be told?", "O que o comitê deve ouvir?", "s13"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch12" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for key_ in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[key_]))
    exs = []
    for n_ in range(1, 17):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
