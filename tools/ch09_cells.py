"""All code cells of the notebook of the chapter on recurrent events (Volume 2, book chapter 9; folder ch09): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; four helpers (counting-process rows, the robust Cox fit, Kaplan-Meier, restricted mean) because several sections reuse them.
The case: 800 outpatients with heart failure randomized to telemonitoring or usual care, recurrent admissions and death as a terminal event; the truth by construction is in generate_data.py."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 9 · Recurrent Events, Frailty, and Restricted Mean Survival Time: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, recurrent admissions for heart failure in 800 outpatients randomized to telemonitoring or usual care, through the clinic's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/patients.csv` has `patient_id`, `program`, `age`, `nyha34`, `lvef_low`, `diabetes`, `end_day`, `died`, and `potential_followup`; `data/admissions.csv` has one row per admission (`patient_id`, `day`). `data/unpublished_by_construction.csv` holds the mean number of admissions and survival by arm that the generator implies, computed from 20,000 patients per arm with no censoring: it exists **by construction**; a real analyst never has it, and it is used here only to compare.

**Methods.** Counting-process data, count regression, the mean cumulative function with death as a terminal event, the Andersen-Gill model with a robust variance, the Prentice-Williams-Peterson and Wei-Lin-Weissfeld models, a gamma frailty model by expectation-maximization, a Cox model for death, and restricted mean survival time.
""") if LANG == "en" else R("""
# Capítulo 9 · Eventos Recorrentes, Fragilidade e Tempo Médio de Sobrevida Restrito: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, internações recorrentes por insuficiência cardíaca em 800 pacientes ambulatoriais randomizados para telemonitoramento ou cuidado habitual, pelas perguntas do ambulatório. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/patients.csv` tem `patient_id`, `program`, `age`, `nyha34`, `lvef_low`, `diabetes`, `end_day`, `died` e `potential_followup`; `data/admissions.csv` tem uma linha por internação (`patient_id`, `day`). `data/unpublished_by_construction.csv` traz o número médio de internações e a sobrevida por braço que o gerador implica, calculados de 20.000 pacientes por braço sem censura: existe **por construção**; um analista real nunca o tem, e aqui serve só para comparar.

**Métodos.** Dados de processo de contagem, regressão de contagem, a função média cumulativa com o óbito como evento terminal, o modelo de Andersen-Gill com variância robusta, os modelos de Prentice-Williams-Peterson e de Wei-Lin-Weissfeld, um modelo de fragilidade gama por esperança e maximização, um modelo de Cox para o óbito e o tempo médio de sobrevida restrito.
""")
FOOT = R("---\n*⟦Synthetic data (seed 20, `generate_data.py`). Teaching values only; nothing here describes a real trial.|Dados sintéticos (semente 20, `generate_data.py`). Valores de ensino; nada aqui descreve um ensaio real.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the data and define the helpers (counting-process rows, robust Cox fit, Kaplan-Meier, restricted mean)|Leia os dados e defina os auxiliares (linhas de processo de contagem, ajuste de Cox robusto, Kaplan-Meier, média restrita)⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import gammaln

p = pd.read_csv("data/patients.csv")
a = pd.read_csv("data/admissions.csv")
truth = pd.read_csv("data/unpublished_by_construction.csv")
p["age10"] = (p["age"] - 70) / 10
X = ["program", "age10", "nyha34", "lvef_low", "diabetes"]

def make_counting(p, a):
    # one row per interval (start, stop] between consecutive admissions; death or the end of follow-up ends the last row
    days = a.groupby("patient_id")["day"].apply(sorted).to_dict()
    rows = []
    for r in p.itertuples():
        prev = 0
        k = 0
        for t in [t for t in days.get(r.patient_id, []) if t <= r.end_day]:
            rows.append((r.patient_id, prev, t, 1, k))
            prev = t
            k = k + 1
        if r.end_day > prev:
            rows.append((r.patient_id, prev, r.end_day, 0, k))
    c = pd.DataFrame(rows, columns=["patient_id", "start", "stop", "event", "k"])
    c["gap"] = c["stop"] - c["start"]
    return c.merge(p[["patient_id"] + X], on="patient_id")

def robust_cox(c, strata=None, start="start"):
    # Cox (Breslow) on counting-process rows; model-based and patient-level robust (sandwich) standard errors
    Xm = c[X].to_numpy(float)
    st = np.zeros(len(c), int) if strata is None else np.asarray(strata)
    m = sm.PHReg(c["stop"].to_numpy(), Xm, status=c["event"].to_numpy(), entry=c[start].to_numpy() + 0.5, strata=strata, ties="breslow").fit(disp=0)
    w = np.exp(Xm @ m.params)
    uid, ii = np.unique(c["patient_id"].to_numpy(), return_inverse=True)
    U = np.zeros((len(uid), Xm.shape[1]))
    s0 = c[start].to_numpy()
    s1 = c["stop"].to_numpy()
    ev = c["event"].to_numpy() == 1
    for s in np.unique(st):
        msk = st == s
        for t in np.unique(s1[msk & ev]):
            risk = msk & (s0 < t) & (s1 >= t)
            dm = risk & ev & (s1 == t)
            den = w[risk].sum()
            xbar = (w[risk][:, None] * Xm[risk]).sum(0) / den
            idx = np.where(risk)[0]
            coef = dm[idx].astype(float) - w[idx] * dm.sum() / den
            np.add.at(U, ii[idx], coef[:, None] * (Xm[idx] - xbar))
    A = m.cov_params()
    return m.params, m.bse, np.sqrt(np.diag(A @ (U.T @ U) @ A))

def km(time, event):
    # Kaplan-Meier: table of times and survival
    out = [(0.0, 1.0)]
    S = 1.0
    for t in np.unique(time[event == 1]):
        S = S * (1 - ((time == t) & (event == 1)).sum() / (time >= t).sum())
        out.append((float(t), S))
    return pd.DataFrame(out, columns=["t", "S"])

def rmst(time, event, tau):
    # area under the Kaplan-Meier curve up to tau
    tab = km(time, event)
    t = tab["t"].to_numpy()
    S = tab["S"].to_numpy()
    keep = t < tau
    t = t[keep]
    S = S[keep]
    nxt = np.append(t[1:], tau)
    return float(np.sum(S * (np.minimum(nxt, tau) - t)))

c = make_counting(p, a)

# 2. ⟦Describe the files|Descreva os arquivos⟧
n = len(p)
p["n_adm"] = a.groupby("patient_id").size().reindex(p["patient_id"], fill_value=0).to_numpy()
p["years"] = p["end_day"] / 365.25
print("⟦patients, admissions, deaths, patient-years:|pacientes, internações, óbitos, pessoas-ano:⟧", n, len(a), int(p["died"].sum()), round(p["years"].sum(), 1))
for g in [0, 1]:
    s = p[p["program"] == g]
    print("⟦arm, patients, admissions, deaths, rate per 100 patient-years, mean count:|braço, pacientes, internações, óbitos, taxa por 100 pessoas-ano, contagem média:⟧", g, len(s), int(s["n_adm"].sum()), int(s["died"].sum()), round(100 * s["n_adm"].sum() / s["years"].sum(), 2), round(s["n_adm"].mean(), 3))
''')
C["s2"] = R('''
# 1. ⟦Distribution of the counts, with and without admissions; the first-admission analysis|Distribuição das contagens, com e sem internações; a análise da primeira internação⟧
print("⟦patients with 0, 1, 2, 3, 4+ admissions; maximum; mean; variance:|pacientes com 0, 1, 2, 3, 4+ internações; máximo; média; variância:⟧", np.bincount(np.minimum(p["n_adm"], 4)).tolist(), p["n_adm"].max(), round(p["n_adm"].mean(), 3), round(p["n_adm"].var(), 3))
f = c[c["k"] == 0]
mf = sm.PHReg(f["stop"].to_numpy(), f[X].to_numpy(float), status=f["event"].to_numpy(), ties="efron").fit(disp=0)
ci = np.exp(mf.conf_int()[0])
print("⟦first admission: events, hazard ratio of the program, interval; admissions after the first:|primeira internação: eventos, razão de riscos instantâneos do programa, intervalo; internações depois da primeira:⟧", int(f["event"].sum()), round(np.exp(mf.params[0]), 3), round(ci[0], 3), round(ci[1], 3), int(c["event"].sum() - f["event"].sum()))

# 2. ⟦Poisson and negative binomial regressions with the log of the follow-up in years as an offset|Regressões de Poisson e binomial negativa com o logaritmo do seguimento em anos como deslocamento⟧
Xc = sm.add_constant(p[X])
pois = sm.GLM(p["n_adm"], Xc, family=sm.families.Poisson(), offset=np.log(p["years"])).fit()
ci = np.exp(pois.conf_int().loc["program"])
rob = sm.GLM(p["n_adm"], Xc, family=sm.families.Poisson(), offset=np.log(p["years"])).fit(cov_type="HC1")
cir = np.exp(rob.conf_int().loc["program"])
print("⟦Poisson rate ratio, interval; robust interval; Pearson over degrees of freedom:|Poisson, razão de taxas, intervalo; intervalo robusto; Pearson sobre graus de liberdade:⟧", round(np.exp(pois.params["program"]), 3), round(ci[0], 3), round(ci[1], 3), round(cir[0], 3), round(cir[1], 3), round(pois.pearson_chi2 / pois.df_resid, 2))
alpha = ((p["n_adm"] - pois.mu) ** 2 - pois.mu).sum() / (pois.mu ** 2).sum()
nb = sm.GLM(p["n_adm"], Xc, family=sm.families.NegativeBinomial(alpha=alpha), offset=np.log(p["years"])).fit()
ci = np.exp(nb.conf_int().loc["program"])
print("⟦negative binomial: dispersion, rate ratio, interval:|binomial negativa: dispersão, razão de taxas, intervalo:⟧", round(alpha, 3), round(np.exp(nb.params["program"]), 3), round(ci[0], 3), round(ci[1], 3))

# 3. ⟦Counts expected from the Poisson fit|Contagens esperadas do ajuste de Poisson⟧
exp_counts = []
for k in range(4):
    exp_counts.append(float(round(stats.poisson.pmf(k, pois.mu).sum(), 1)))
exp_counts.append(float(round(n - sum(exp_counts), 1)))
print("⟦expected number of patients with 0, 1, 2, 3, 4+ admissions:|número esperado de pacientes com 0, 1, 2, 3, 4+ internações:⟧", exp_counts)
print("⟦rows of the counting-process file; events:|linhas do arquivo de processo de contagem; eventos:⟧", len(c), int(c["event"].sum()))
''')
C["s3"] = R('''
# 1. ⟦Mean cumulative function by arm: death as censoring and accounting for death|Função média cumulativa por braço: óbito como censura e considerando o óbito⟧
def mcf_arm(pg, ag, days):
    end = pg["end_day"].to_numpy()
    tab = km(end, pg["died"].to_numpy())
    cnt = ag.groupby("day").size()
    naive = 0.0
    proper = 0.0
    out = {}
    for t in range(1, max(days) + 1):
        d_t = cnt.get(t, 0)
        n_t = (end >= t).sum()
        s_prev = tab["S"][tab["t"] <= t - 1].iloc[-1]
        if n_t > 0:
            naive = naive + d_t / n_t
            proper = proper + s_prev * d_t / n_t
        if t in days:
            out[t] = (float(round(naive, 3)), float(round(proper, 3)), int(n_t))
    return out

for g in [0, 1]:
    pg = p[p["program"] == g]
    print("⟦arm; day: (death as censoring, accounting for death, patients under observation):|braço; dia: (óbito como censura, considerando o óbito, pacientes sob observação):⟧", g, mcf_arm(pg, a[a["patient_id"].isin(pg["patient_id"])], [180, 365, 545]))
print(truth.round(4).to_string())

# 2. ⟦Admissions counted directly by day 365, the difference and a bootstrap interval|Internações contadas diretamente até o dia 365, a diferença e um intervalo de bootstrap⟧
p["a365"] = a[a["day"] <= 365].groupby("patient_id").size().reindex(p["patient_id"], fill_value=0).to_numpy()
m1 = p[p["program"] == 1]["a365"]
m0 = p[p["program"] == 0]["a365"]
diffs = []
for r in range(1000):
    diffs.append(m1.sample(400, replace=True, random_state=r).mean() - m0.sample(400, replace=True, random_state=r + 7).mean())
print("⟦mean admissions by day 365, usual care, telemonitoring; difference; 95% interval:|internações médias até o dia 365, cuidado habitual, telemonitoramento; diferença; intervalo de 95%:⟧", round(m0.mean(), 3), round(m1.mean(), 3), round(m1.mean() - m0.mean(), 3), np.round(np.percentile(diffs, [2.5, 97.5]), 3).tolist())
died365 = (p["died"] == 1) & (p["end_day"] <= 365)
print("⟦died by day 365; mean admissions among them and among the others:|morreram até o dia 365; internações médias entre eles e entre os demais:⟧", int(died365.sum()), round(p[died365]["a365"].mean(), 2), round(p[~died365]["a365"].mean(), 2))
''')
C["s4"] = R('''
# 1. ⟦Andersen-Gill model: rate ratios with model-based and robust standard errors|Modelo de Andersen-Gill: razões de taxas com erros padrão do modelo e robustos⟧
b, se, rse = robust_cox(c)
print("⟦covariates:|covariáveis:⟧", X)
print("⟦rate ratios:|razões de taxas:⟧", np.round(np.exp(b), 3).tolist())
print("⟦model-based standard errors:|erros padrão do modelo:⟧", np.round(se, 4).tolist())
print("⟦robust standard errors:|erros padrão robustos:⟧", np.round(rse, 4).tolist())
print("⟦program, robust 95% interval; model-based interval:|programa, intervalo robusto de 95%; intervalo do modelo:⟧", np.round(np.exp(b[0] + np.array([-1.96, 1.96]) * rse[0]), 3).tolist(), np.round(np.exp(b[0] + np.array([-1.96, 1.96]) * se[0]), 3).tolist())
for j in range(1, 5):
    print(X[j], "⟦robust 95% interval:|intervalo robusto de 95%:⟧", np.round(np.exp(b[j] + np.array([-1.96, 1.96]) * rse[j]), 3).tolist())
''')
C["s5"] = R('''
# 1. ⟦Prentice-Williams-Peterson: strata of 0, 1, and 2 or more previous admissions; total time and gap time|Prentice-Williams-Peterson: estratos de 0, 1 e 2 ou mais internações anteriores; tempo total e intervalo⟧
c["kk"] = np.minimum(c["k"], 2)
bt, _, rt = robust_cox(c, strata=c["kk"].to_numpy())
print("⟦events by stratum:|eventos por estrato:⟧", c.groupby("kk")["event"].sum().tolist())
print("⟦total time: program rate ratio, interval:|tempo total: razão de taxas do programa, intervalo:⟧", round(np.exp(bt[0]), 3), np.round(np.exp(bt[0] + np.array([-1.96, 1.96]) * rt[0]), 3).tolist())
cg = c.copy()
cg["start"] = 0.0
cg["stop"] = cg["gap"].astype(float)
bg, _, rg = robust_cox(cg, strata=cg["kk"].to_numpy())
print("⟦gap time: program rate ratio, interval:|intervalo: razão de taxas do programa, intervalo:⟧", round(np.exp(bg[0]), 3), np.round(np.exp(bg[0] + np.array([-1.96, 1.96]) * rg[0]), 3).tolist())

# 2. ⟦Wei-Lin-Weissfeld: the time to the k-th admission for everyone, from randomization|Wei-Lin-Weissfeld: o tempo até a k-ésima internação para todos, desde a randomização⟧
days = a.groupby("patient_id")["day"].apply(sorted).to_dict()
for k in [1, 2, 3]:
    tt = []
    ee = []
    for r in p.itertuples():
        ts = [t for t in days.get(r.patient_id, []) if t <= r.end_day]
        if len(ts) >= k:
            tt.append(ts[k - 1])
            ee.append(1)
        else:
            tt.append(r.end_day)
            ee.append(0)
    m = sm.PHReg(np.array(tt), p[X].to_numpy(float), status=np.array(ee), ties="breslow").fit(disp=0)
    ci = np.exp(m.conf_int()[0])
    print("⟦admission number, events, program hazard ratio, interval:|número da internação, eventos, razão de riscos instantâneos do programa, intervalo:⟧", k, sum(ee), round(np.exp(m.params[0]), 3), round(ci[0], 3), round(ci[1], 3))
''')
C["s6"] = R('''
# 1. ⟦Gamma frailty Andersen-Gill model by expectation-maximization, over a grid of the frailty variance|Modelo de Andersen-Gill com fragilidade gama por esperança e maximização, em uma grade da variância da fragilidade⟧
pid = np.sort(c["patient_id"].unique())
ii = np.searchsorted(pid, c["patient_id"].to_numpy())
d_i = np.bincount(ii, weights=c["event"].to_numpy(), minlength=len(pid))
Xm = c[X].to_numpy(float)
start = c["start"].to_numpy()
stop = c["stop"].to_numpy()
ev = c["event"].to_numpy() == 1
etimes = np.unique(stop[ev])
results = {}
for theta in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    a_par = 1 / theta
    z = np.ones(len(pid))
    off = np.zeros(len(c))
    for it in range(40):
        m = sm.PHReg(stop, Xm, status=c["event"].to_numpy(), entry=start + 0.5, offset=off, ties="breslow").fit(disp=0)
        w = np.exp(Xm @ m.params) * z[ii]
        dl = np.array([(stop[ev] == t).sum() / w[(start < t) & (stop >= t)].sum() for t in etimes])
        cum = np.cumsum(dl)
        L0 = lambda t: 0.0 if (etimes <= t).sum() == 0 else cum[(etimes <= t).sum() - 1]
        H = np.array([L0(s1) - L0(s0) for s1, s0 in zip(stop, start)]) * np.exp(Xm @ m.params)
        H_i = np.bincount(ii, weights=H, minlength=len(pid))
        z_new = (a_par + d_i) / (a_par + H_i)
        done = np.max(np.abs(z_new - z)) < 1e-6
        z = z_new
        off = np.log(z[ii])
        if done:
            break
    jump = dict(zip(etimes, dl))
    lp = Xm @ m.params
    ll = sum(np.log(jump[t]) for t in stop[ev]) + lp[ev].sum() + np.sum(a_par * np.log(a_par) - gammaln(a_par) + gammaln(a_par + d_i) - (a_par + d_i) * np.log(a_par + H_i))
    results[theta] = (ll, np.exp(m.params[0]))
    print("⟦frailty variance, profile log-likelihood, conditional program rate ratio:|variância da fragilidade, log-verossimilhança perfilada, razão de taxas condicional do programa:⟧", theta, round(ll, 2), round(np.exp(m.params[0]), 3))
best = max(results, key=lambda k: results[k][0])
print("⟦variance at the maximum; log-likelihood difference to the generator value 0.7; twice the difference:|variância no máximo; diferença de log-verossimilhança para o valor do gerador 0,7; o dobro da diferença:⟧", best, round(results[best][0] - results[0.7][0], 2), round(2 * (results[best][0] - results[0.7][0]), 1))
''')
C["s7"] = R('''
# 1. ⟦Cox model for death, with and without the number of previous admissions as a time-dependent covariate|Modelo de Cox para o óbito, com e sem o número de internações anteriores como covariável dependente do tempo⟧
print("⟦deaths; deaths with at least one admission; mean admissions by day 365 among those who died by 365 and the others:|óbitos; óbitos com pelo menos uma internação; internações médias até o dia 365 entre os que morreram até 365 e os demais:⟧", int(p["died"].sum()), int(((p["died"] == 1) & (p["n_adm"] > 0)).sum()), round(p[died365]["a365"].mean(), 2), round(p[~died365]["a365"].mean(), 2))
md0 = sm.PHReg(p["end_day"].to_numpy(), p[X].to_numpy(float), status=p["died"].to_numpy(), ties="efron").fit(disp=0)
ci = np.exp(md0.conf_int()[0])
print("⟦without admissions: program hazard ratio, interval:|sem as internações: razão de riscos instantâneos do programa, intervalo:⟧", round(np.exp(md0.params[0]), 3), round(ci[0], 3), round(ci[1], 3))
dd = c.copy()
last = dd.groupby("patient_id")["stop"].transform("max") == dd["stop"]
dd["dev"] = (last & dd["patient_id"].map(p.set_index("patient_id")["died"]).astype(bool)).astype(int)
dd["nadm"] = np.minimum(dd["k"], 3)
Xd = X + ["nadm"]
md = sm.PHReg(dd["stop"].to_numpy(), dd[Xd].to_numpy(float), status=dd["dev"].to_numpy(), entry=dd["start"].to_numpy() + 0.5, ties="breslow").fit(disp=0)
ci = np.exp(md.conf_int())
for j in range(6):
    print(Xd[j], round(np.exp(md.params[j]), 3), round(ci[j, 0], 3), round(ci[j, 1], 3))
''')
C["s8"] = R('''
# 1. ⟦Kaplan-Meier survival and the restricted mean survival time by arm; bootstrap interval of the difference|Sobrevida de Kaplan-Meier e tempo médio de sobrevida restrito por braço; intervalo de bootstrap da diferença⟧
first = a.groupby("patient_id")["day"].min().reindex(p["patient_id"]).to_numpy()
has = ~np.isnan(first)
has = has & (np.nan_to_num(first, nan=1e9) <= p["end_day"].to_numpy())
p["ctime"] = np.where(has, first, p["end_day"].to_numpy()).astype(float)
p["cevent"] = np.where(has, 1, p["died"].to_numpy())
rng = np.random.default_rng(5)
i1 = np.where(p["program"] == 1)[0]
i0 = np.where(p["program"] == 0)[0]
for tau in [365, 545]:
    for name, tcol, ecol in [("⟦death|óbito⟧", "end_day", "died"), ("⟦first admission or death|primeira internação ou óbito⟧", "ctime", "cevent")]:
        s1 = p.iloc[i1]
        s0 = p.iloc[i0]
        r1 = rmst(s1[tcol].to_numpy(), s1[ecol].to_numpy(), tau)
        r0 = rmst(s0[tcol].to_numpy(), s0[ecol].to_numpy(), tau)
        bs = []
        for r in range(1000):
            b1 = p.iloc[rng.choice(i1, 400)]
            b0 = p.iloc[rng.choice(i0, 400)]
            bs.append(rmst(b1[tcol].to_numpy(), b1[ecol].to_numpy(), tau) - rmst(b0[tcol].to_numpy(), b0[ecol].to_numpy(), tau))
        print("⟦outcome, tau, usual care, telemonitoring, difference, 95% interval:|desfecho, tau, cuidado habitual, telemonitoramento, diferença, intervalo de 95%:⟧", name, tau, round(r0, 2), round(r1, 2), round(r1 - r0, 2), np.round(np.percentile(bs, [2.5, 97.5]), 2).tolist())

# 2. ⟦Survival at 365 and 545 days; composite free of both at 365; hazard ratio of the composite|Sobrevida aos 365 e 545 dias; composto livre de ambos aos 365; razão de riscos instantâneos do composto⟧
for g in [0, 1]:
    s = p[p["program"] == g]
    tab = km(s["end_day"].to_numpy(), s["died"].to_numpy())
    tabc = km(s["ctime"].to_numpy(), s["cevent"].to_numpy())
    print("⟦arm; survival at 365 and 545; free of both at 365:|braço; sobrevida aos 365 e 545; livre de ambos aos 365:⟧", g, round(tab["S"][tab["t"] <= 365].iloc[-1], 3), round(tab["S"][tab["t"] <= 545].iloc[-1], 3), round(tabc["S"][tabc["t"] <= 365].iloc[-1], 3))
mc = sm.PHReg(p["ctime"].to_numpy(), p[X].to_numpy(float), status=p["cevent"].to_numpy(), ties="efron").fit(disp=0)
ci = np.exp(mc.conf_int()[0])
print("⟦composite: events, hazard ratio of the program, interval:|composto: eventos, razão de riscos instantâneos do programa, intervalo:⟧", int(p["cevent"].sum()), round(np.exp(mc.params[0]), 3), round(ci[0], 3), round(ci[1], 3))
print("⟦patients under observation at 545, 600, 700, 730 days:|pacientes sob observação aos 545, 600, 700, 730 dias:⟧", [int((p["end_day"] >= t).sum()) for t in [545, 600, 700, 730]])
''')
C["s9"] = R('''
# 1. ⟦Quantities the report should state (counts by arm, minimum interval, gaps between admissions)|Quantidades que o relato deve informar (contagens por braço, intervalo mínimo, intervalos entre internações)⟧
gaps = c[(c["event"] == 1) & (c["k"] >= 1)]["gap"]
print("⟦minimum and median interval between consecutive admissions:|intervalo mínimo e mediano entre internações consecutivas:⟧", gaps.min(), gaps.median())
print("⟦patients with at least one admission by arm:|pacientes com pelo menos uma internação por braço:⟧", p.assign(h=p["n_adm"] > 0).groupby("program")["h"].mean().round(3).to_dict())
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Counts", "Contagens", '''
# 1. ⟦Counts by arm and the distribution of admissions (cell of Section 9.1)|Contagens por braço e distribuição das internações (célula da Seção 9.1)⟧
print(n, len(a), int(p["died"].sum()), round(p["years"].sum(), 1), np.bincount(np.minimum(p["n_adm"], 4)).tolist())
''')
ex(2, "Poisson and negative binomial", "Poisson e binomial negativa", '''
# 1. ⟦Rate ratios and dispersion (cell of Section 9.2)|Razões de taxas e dispersão (célula da Seção 9.2)⟧
print(round(np.exp(pois.params["program"]), 3), round(np.exp(nb.params["program"]), 3), round(alpha, 3), round(pois.pearson_chi2 / pois.df_resid, 2))
''')
ex(3, "Observed and expected counts", "Contagens observadas e esperadas", '''
# 1. ⟦Observed and expected counts (cell of Section 9.2)|Contagens observadas e esperadas (célula da Seção 9.2)⟧
print(np.bincount(np.minimum(p["n_adm"], 4)).tolist(), exp_counts)
''')
ex(4, "Counting-process file", "Arquivo de processo de contagem", '''
# 1. ⟦Rows and events (cell of Section 9.2)|Linhas e eventos (célula da Seção 9.2)⟧
print(len(c), int(c["event"].sum()), c.groupby("k").size().to_dict())
''')
ex(5, "Mean cumulative function", "Função média cumulativa", '''
# 1. ⟦Estimates by arm (cell of Section 9.3)|Estimativas por braço (célula da Seção 9.3)⟧
for g in [0, 1]:
    pg = p[p["program"] == g]
    print(g, mcf_arm(pg, a[a["patient_id"].isin(pg["patient_id"])], [180, 365, 545]))
''')
ex(6, "Difference by day 365", "Diferença até o dia 365", '''
# 1. ⟦Difference and bootstrap interval (cell of Section 9.3)|Diferença e intervalo de bootstrap (célula da Seção 9.3)⟧
print(round(m1.mean() - m0.mean(), 3), np.round(np.percentile(diffs, [2.5, 97.5]), 3).tolist())
''')
ex(7, "Andersen-Gill", "Andersen-Gill", '''
# 1. ⟦Rate ratios and standard errors (cell of Section 9.4)|Razões de taxas e erros padrão (célula da Seção 9.4)⟧
print(np.round(np.exp(b), 3).tolist(), np.round(se, 4).tolist(), np.round(rse, 4).tolist())
''')
ex(8, "Sandwich variance", "Variância sanduíche", '''
# 1. ⟦Robust and model-based standard error of the program coefficient (cell of Section 9.4)|Erro padrão robusto e do modelo do coeficiente do programa (célula da Seção 9.4)⟧
print(round(rse[0], 4), round(se[0], 4))
''')
ex(9, "Prentice-Williams-Peterson", "Prentice-Williams-Peterson", '''
# 1. ⟦Total-time and gap-time models (cell of Section 9.5)|Modelos de tempo total e de intervalo (célula da Seção 9.5)⟧
print(round(np.exp(bt[0]), 3), round(np.exp(bg[0]), 3), c.groupby("kk")["event"].sum().tolist())
''')
ex(10, "Wei-Lin-Weissfeld", "Wei-Lin-Weissfeld", '''
# 1. ⟦The three hazard ratios (cell of Section 9.5)|As três razões de riscos instantâneos (célula da Seção 9.5)⟧
print("⟦see the three lines printed in the cell of Section 9.5|veja as três linhas impressas na célula da Seção 9.5⟧")
''')
ex(11, "Frailty variance", "Variância da fragilidade", '''
# 1. ⟦Grid results (cell of Section 9.6)|Resultados da grade (célula da Seção 9.6)⟧
for theta in results:
    print(theta, round(results[theta][0], 2), round(results[theta][1], 3))
''')
ex(12, "Repeated trials", "Ensaios repetidos", '''
# 1. ⟦The 300 repetitions are in sim_ch09.py (about 4 minutes); results quoted in the book|As 300 repetições estão em sim_ch09.py (cerca de 4 minutos); resultados citados no livro⟧
print("⟦mean 0.738 (rate ratio), standard deviation 0.1088, model-based 0.0912, robust 0.1057; coverage 90.7% and 93.7%|média 0,738 (razão de taxas), desvio padrão 0,1088, do modelo 0,0912, robusto 0,1057; cobertura 90,7% e 93,7%⟧")
''')
ex(13, "Death model", "Modelo para o óbito", '''
# 1. ⟦Without and with the admissions (cell of Section 9.7)|Sem e com as internações (célula da Seção 9.7)⟧
print(round(np.exp(md0.params[0]), 3), np.round(np.exp(md.params), 3).tolist())
''')
ex(14, "Restricted mean survival time", "Tempo médio de sobrevida restrito", '''
# 1. ⟦Restricted mean survival time and survival (cell of Section 9.8)|Tempo médio de sobrevida restrito e sobrevida (célula da Seção 9.8)⟧
print("⟦see the printed lines of the cell of Section 9.8|veja as linhas impressas na célula da Seção 9.8⟧")
''')
ex(15, "Composite outcome", "Desfecho composto", '''
# 1. ⟦Composite hazard ratio (cell of Section 9.8)|Razão de riscos instantâneos do composto (célula da Seção 9.8)⟧
print(int(p["cevent"].sum()), round(np.exp(mc.params[0]), 3))
''')
ex(16, "Choice of tau", "Escolha de tau", '''
# 1. ⟦Patients under observation (cell of Section 9.8)|Pacientes sob observação (célula da Seção 9.8)⟧
print([int((p["end_day"] >= t).sum()) for t in [545, 600, 700, 730]])
''')

SECTIONS = [
    ("9.1", "Introduction", "Introdução", "The clinic asks eight questions; the data are read below.", "O ambulatório faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("9.2", "The structure of recurrent events", "A estrutura dos eventos recorrentes", "Why not count the patients or analyze the first admission?", "Por que não contar os pacientes ou analisar a primeira internação?", "s2"),
    ("9.3", "The mean cumulative function", "A função média cumulativa", "How many admissions should be expected, given death?", "Quantas internações esperar, dado o óbito?", "s3"),
    ("9.4", "The Andersen-Gill model", "O modelo de Andersen-Gill", "What is the effect of the program on the rate?", "Qual é o efeito do programa sobre a taxa?", "s4"),
    ("9.5", "Conditional models", "Modelos condicionais", "Do they answer a different question?", "Respondem a outra pergunta?", "s5"),
    ("9.6", "Frailty", "Fragilidade", "Do patients differ in risk beyond the covariates?", "Os pacientes diferem em risco além das covariáveis?", "s6"),
    ("9.7", "Death as a terminal event", "O óbito como evento terminal", "What does death do to the analysis?", "O que o óbito faz com a análise?", "s7"),
    ("9.8", "Restricted mean survival time", "Tempo médio de sobrevida restrito", "Is there a summary that does not rely on a hazard ratio?", "Existe um resumo que não dependa de uma razão de riscos instantâneos?", "s8"),
    ("9.9", "Reporting", "Relato", "What must the report state?", "O que o relato deve informar?", "s9"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch09" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        part_a.append(("code", C[key]))
    exs = []
    for n_ in range(1, 17):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
