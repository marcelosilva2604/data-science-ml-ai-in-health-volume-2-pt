"""All code cells of the Chapter 7 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings, no helper functions (the Kaplan-Meier estimator, the log-rank statistic and the simulations are written out in loops).
The case: time to first relapse in 260 children with nephrotic syndrome, 8 against 12 weeks of prednisolone."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 7 · Survival Analysis: Kaplan-Meier and the Log-Rank Test: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the time to first relapse in 260 children with nephrotic syndrome, through the committee's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/nephrotic.csv`: 260 rows, one per child, and eight columns: `patient_id`, `arm` (`weeks8` or `weeks12`), `age_onset`, `male`, `entry_day`, `time_days` and `relapse` (1 = relapse observed, 0 = censored) (`end_reason` is the last).

**Methods.** The Kaplan-Meier estimator, Greenwood's variance, the log-rank test and its weighted and stratified versions are written out in loops, and checked against `statsmodels`. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 7 · Análise de Sobrevida: Kaplan-Meier e o Teste de Log-Rank: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, o tempo até a primeira recidiva em 260 crianças com síndrome nefrótica, pelas perguntas do comitê. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/nephrotic.csv`: 260 linhas, uma por criança, e oito colunas: `patient_id`, `arm` (`weeks8` ou `weeks12`), `age_onset`, `male`, `entry_day`, `time_days` e `relapse` (1 = recidiva observada, 0 = censurado) (`end_reason` é a última).

**Métodos.** O estimador de Kaplan-Meier, a variância de Greenwood, o teste de log-rank e suas versões ponderada e estratificada são escritos em laços e conferidos com o `statsmodels`. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 9, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any steroid regimen.|Dados sintéticos (semente 9, `generate_data.py`). Valores de ensino; nada aqui é avaliação clínica de qualquer esquema de corticoide.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the file: one row is one child|Leia o arquivo: uma linha é uma criança⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

d = pd.read_csv("data/nephrotic.csv")
d["w12"] = (d["arm"] == "weeks12").astype(int)
d["young"] = (d["age_onset"] < 5).astype(int)
T = d["time_days"].to_numpy()
E = d["relapse"].to_numpy()
n = len(d)

# 2. ⟦Describe the file|Descreva o arquivo⟧
print("⟦Children:|Crianças:⟧", n, d.groupby("arm").size().to_dict(), "; ⟦relapses:|recidivas:⟧", int(E.sum()), "(", round(100 * E.mean(), 1), "% )", d.groupby("arm")["relapse"].sum().to_dict())
print("⟦end of observation:|fim da observação:⟧", d["end_reason"].value_counts().to_dict(), d.groupby("arm")["end_reason"].value_counts().unstack().to_dict())
print("⟦age at onset: mean, sd, range; under 5:|idade no início: média, dp, faixa; menores de 5:⟧", round(d["age_onset"].mean(), 1), round(d["age_onset"].std(), 1), d["age_onset"].min(), d["age_onset"].max(), int(d["young"].sum()))
print("⟦time: median, mean, maximum; patient-days:|tempo: mediana, média, máximo; pacientes-dia:⟧", np.median(T), round(T.mean(), 1), T.max(), int(T.sum()))
''')
C["s2"] = R('''
# 1. ⟦Naive summaries: proportion relapsed, mean time among those who relapsed|Resumos ingênuos: proporção com recidiva, tempo médio entre as que tiveram recidiva⟧
print("⟦proportion relapsed:|proporção com recidiva:⟧", d.groupby("arm")["relapse"].mean().round(3).to_dict())
print("⟦mean time among relapsed, all children:|tempo médio entre as com recidiva, todas as crianças:⟧", d[d["relapse"] == 1].groupby("arm")["time_days"].mean().round(1).to_dict(), d.groupby("arm")["time_days"].mean().round(1).to_dict())

# 2. ⟦Proportion relapsed by day 365 with complete follow-up, and counting the censored as relapses|Proporção com recidiva até o dia 365 com seguimento completo, e contando as censuradas como recidivas⟧
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    full = g[(g["time_days"] >= 365) | (g["relapse"] == 1)]
    rel365 = ((full["relapse"] == 1) & (full["time_days"] <= 365)).sum()
    print(arm, ": ⟦complete follow-up|seguimento completo⟧", rel365, "/", len(full), "=", round(rel365 / len(full), 3), "; ⟦censored counted as relapse|censuradas contadas como recidiva⟧", round((g["time_days"] <= 365).mean(), 3))

# 3. ⟦Simulation: Kaplan-Meier under independent and informative censoring (200,000 exponential times, mean 400 days)|Simulação: Kaplan-Meier sob censura independente e informativa (200.000 tempos exponenciais, média 400 dias)⟧
rng = np.random.default_rng(77)
N = 200000
lam = 1 / 400
Tt = rng.exponential(1 / lam, N)
print("⟦true S(365), S(730), median:|S(365), S(730), mediana verdadeiros:⟧", round(np.exp(-365 * lam), 4), round(np.exp(-730 * lam), 4), round(np.log(2) / lam, 1))
inf = rng.random(N) < 0.30
scen = {"⟦closure only|só o fechamento⟧": np.full(N, 1095.0),
        "⟦independent loss|perda independente⟧": np.minimum(rng.exponential(1500, N), 1095),
        "⟦30% leave shortly before the event|30% saem pouco antes do evento⟧": np.minimum(np.where(inf, Tt * rng.uniform(0.3, 0.9, N), 1095.0), 1095)}
scen["⟦half of the early relapsers leave|metade das recidivas precoces sai⟧"] = np.minimum(np.where(Tt < 300, np.where(rng.random(N) < 0.5, Tt * rng.uniform(0.3, 0.95, N), 1095.0), 1095.0), 1095)
for name, c in scen.items():
    tt = np.minimum(Tt, c)[:60000]
    ee = (Tt <= c).astype(int)[:60000]
    S = 1.0
    out = {}
    for u in np.unique(tt[ee == 1]):
        S = S * (1 - ((tt == u) & (ee == 1)).sum() / (tt >= u).sum())
        for h in [365, 730]:
            if u <= h:
                out[h] = S
        if S <= 0.5 and "med" not in out:
            out["med"] = u
    print(name, ": ⟦censored|censuradas⟧", round(100 * (1 - (Tt <= c)[:60000].mean()), 1), "% ; S(365) =", round(out[365], 4), ", S(730) =", round(out[730], 4), "; ⟦median|mediana⟧ =", out["med"])
''')
C["s3"] = R('''
# 1. ⟦Relapses and relapses per 100 patient-days in five intervals of time|Recidivas e recidivas por 100 pacientes-dia em cinco intervalos de tempo⟧
cuts = [0, 90, 180, 365, 730, 1100]
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    row = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        person_days = (np.clip(g["time_days"].to_numpy(), lo, hi) - lo).sum()
        events = ((g["time_days"] > lo) & (g["time_days"] <= hi) & (g["relapse"] == 1)).sum()
        row.append((int(events), int(person_days), round(100 * events / person_days, 3)))
    print(arm, row)

# 2. ⟦Nelson-Aalen cumulative hazard and -log S, by arm|Risco acumulado de Nelson-Aalen e -log S, por braço⟧
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    tt = g["time_days"].to_numpy()
    ee = g["relapse"].to_numpy()
    H = {}
    S = 1.0
    cum = 0.0
    for u in np.unique(tt[ee == 1]):
        dd = ((tt == u) & (ee == 1)).sum()
        nn = (tt >= u).sum()
        cum = cum + dd / nn
        S = S * (1 - dd / nn)
        for h in [180, 365, 730]:
            if u <= h:
                H[h] = (round(cum, 3), round(-np.log(S), 3))
    print(arm, "⟦H(t), -log S(t) at 180, 365, 730:|H(t), -log S(t) em 180, 365, 730:⟧", H)
''')
C["s4"] = R('''
# 1. ⟦Kaplan-Meier by hand: one loop over the distinct relapse times, for each arm|Kaplan-Meier à mão: um laço sobre os tempos distintos de recidiva, para cada braço⟧
tabs = {}
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    tt = g["time_days"].to_numpy()
    ee = g["relapse"].to_numpy()
    rows = []
    S = 1.0
    green = 0.0
    for u in np.unique(tt[ee == 1]):
        at_risk = int((tt >= u).sum())
        events = int(((tt == u) & (ee == 1)).sum())
        S = S * (1 - events / at_risk)
        if at_risk > events:
            green = green + events / (at_risk * (at_risk - events))
        rows.append([u, at_risk, events, S, S ** 2 * green])
    tabs[arm] = pd.DataFrame(rows, columns=["t", "n", "d", "S", "var"])

# 2. ⟦Proportion relapse-free at 90, 180, 365 and 730 days, the median, and the numbers at risk|Proporção sem recidiva em 90, 180, 365 e 730 dias, a mediana e os números em risco⟧
for arm in ["weeks8", "weeks12"]:
    t = tabs[arm]
    g = d[d["arm"] == arm]
    print(arm, [round(float(t[t["t"] <= x]["S"].iloc[-1]), 3) for x in [90, 180, 365, 730]], "⟦median|mediana⟧", float(t[t["S"] <= 0.5]["t"].iloc[0]), "; ⟦at risk at 0, 180, 365, 545, 730:|em risco em 0, 180, 365, 545, 730:⟧", [int((g["time_days"] >= x).sum()) for x in [0, 180, 365, 545, 730]])

# 3. ⟦Check against statsmodels|Confira com o statsmodels⟧
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    sf = SurvfuncRight(g["time_days"], g["relapse"])
    t = tabs[arm]
    print(arm, "⟦largest difference of S:|maior diferença de S:⟧", np.max(np.abs(np.interp(t["t"], sf.surv_times, sf.surv_prob) - t["S"])), "; ⟦median statsmodels:|mediana statsmodels:⟧", sf.quantile(0.5))

# 4. ⟦The 12 first children of the 8-week arm, as in the book table|As 12 primeiras crianças do braço de 8 semanas, como na tabela do livro⟧
first = d[d["arm"] == "weeks8"].sort_values("time_days").head(12)
tt = first["time_days"].to_numpy()
ee = first["relapse"].to_numpy()
S = 1.0
for u in np.unique(tt):
    at_risk = int((tt >= u).sum())
    events = int(((tt == u) & (ee == 1)).sum())
    cens = int(((tt == u) & (ee == 0)).sum())
    S = S * (1 - events / at_risk)
    print(u, at_risk, events, cens, round(S, 4))
''')
C["s5"] = R('''
# 1. ⟦Greenwood standard error and three confidence intervals at 365 days|Erro padrão de Greenwood e três intervalos de confiança em 365 dias⟧
for arm in ["weeks8", "weeks12"]:
    t = tabs[arm]
    last = t[t["t"] <= 365].iloc[-1]
    S = last["S"]
    se = np.sqrt(last["var"])
    z = 1.96
    loglog = np.exp(-np.exp(np.log(-np.log(S)) + np.array([z, -z]) * se / (S * abs(np.log(S)))))
    print(arm, ": S =", round(S, 4), ", var =", round(last["var"], 6), ", se =", round(se, 4), "; ⟦plain|simples⟧", round(S - z * se, 3), round(S + z * se, 3), "; log", round(S * np.exp(-z * se / S), 3), round(S * np.exp(z * se / S), 3), "; log-log", round(loglog[0], 3), round(loglog[1], 3))

# 2. ⟦Median and its interval|Mediana e seu intervalo⟧
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    sf = SurvfuncRight(g["time_days"], g["relapse"])
    print(arm, sf.quantile(0.5), sf.quantile_ci(0.5))

# 3. ⟦Restricted mean survival time up to tau, with its variance|Tempo médio de sobrevida restrito até tau, com sua variância⟧
rm = {}
for tau in [365, 730]:
    for arm in ["weeks8", "weeks12"]:
        t = tabs[arm]
        k = t[t["t"] <= tau]
        times = np.concatenate([[0], k["t"].to_numpy(), [tau]])
        surv = np.concatenate([[1], k["S"].to_numpy()])
        area = np.sum(surv * np.diff(times))
        var = 0.0
        for i in range(len(k)):
            j = k.iloc[i]
            if j["n"] > j["d"]:
                kk = t[(t["t"] > j["t"]) & (t["t"] <= tau)]
                tj = np.concatenate([[j["t"]], kk["t"].to_numpy(), [tau]])
                sj = np.concatenate([[float(t[t["t"] <= j["t"]]["S"].iloc[-1])], kk["S"].to_numpy()])
                var = var + np.sum(sj * np.diff(tj)) ** 2 * j["d"] / (j["n"] * (j["n"] - j["d"]))
        rm[(tau, arm)] = (area, np.sqrt(var))
    diff = rm[(tau, "weeks12")][0] - rm[(tau, "weeks8")][0]
    se = np.sqrt(rm[(tau, "weeks12")][1] ** 2 + rm[(tau, "weeks8")][1] ** 2)
    print("tau =", tau, ": 8 ⟦weeks|semanas⟧", round(rm[(tau, "weeks8")][0], 1), "(", round(rm[(tau, "weeks8")][1], 1), "), 12 ⟦weeks|semanas⟧", round(rm[(tau, "weeks12")][0], 1), "(", round(rm[(tau, "weeks12")][1], 1), "), ⟦difference|diferença⟧", round(diff, 1), "(", round(diff - 1.96 * se, 1), ",", round(diff + 1.96 * se, 1), "), p =", round(2 * stats.norm.sf(abs(diff / se)), 4))

# 4. ⟦Median follow-up by the reverse Kaplan-Meier method: the censoring is the event|Mediana de seguimento pelo método de Kaplan-Meier reverso: a censura é o evento⟧
S = 1.0
for u in np.unique(T[E == 0]):
    S = S * (1 - ((T == u) & (E == 0)).sum() / (T >= u).sum())
    if S > 0.5:
        reverse_median = u
print("⟦reverse Kaplan-Meier median (first time with S <= 0.5 follows):|mediana de Kaplan-Meier reverso (segue o primeiro tempo com S <= 0,5):⟧", SurvfuncRight(T, 1 - E).quantile(0.5), "; ⟦median of all observed times, of the censored:|mediana de todos os tempos observados, das censuradas:⟧", np.median(T), np.median(T[E == 0]))
''')
C["s6"] = R('''
# 1. ⟦Log-rank test written out: observed, expected and variance for the 12-week arm|Teste de log-rank por extenso: observados, esperados e variância para o braço de 12 semanas⟧
group = d["w12"].to_numpy()
O1 = 0.0
E1 = 0.0
V = 0.0
for u in np.unique(T[E == 1]):
    at = T >= u
    nn = at.sum()
    n1 = (at & (group == 1)).sum()
    dd = ((T == u) & (E == 1)).sum()
    d1 = ((T == u) & (E == 1) & (group == 1)).sum()
    O1 = O1 + d1
    E1 = E1 + dd * n1 / nn
    V = V + dd * (n1 / nn) * (1 - n1 / nn) * (nn - dd) / (nn - 1)
chi2 = (O1 - E1) ** 2 / V
print("O1 =", O1, ", E1 =", round(E1, 2), ", O0 =", int(E.sum() - O1), ", E0 =", round(E.sum() - E1, 2), ", O1-E1 =", round(O1 - E1, 2), ", V =", round(V, 2), ", chi2 =", round(chi2, 3), ", p =", round(stats.chi2.sf(chi2, 1), 5))
print("statsmodels:", [round(float(x), 5) for x in survdiff(T, E, group)])
print("⟦observed/expected:|observado/esperado:⟧", round(O1 / E1, 2), round((E.sum() - O1) / (E.sum() - E1), 2))

# 2. ⟦Age under 5 as a prognostic factor, and the test stratified by age|Idade menor que 5 como fator prognóstico, e o teste estratificado por idade⟧
Oa = 0.0
Ea = 0.0
Va = 0.0
for u in np.unique(T[E == 1]):
    at = T >= u
    nn = at.sum()
    n1 = (at & (d["young"].to_numpy() == 1)).sum()
    dd = ((T == u) & (E == 1)).sum()
    d1 = ((T == u) & (E == 1) & (d["young"].to_numpy() == 1)).sum()
    Oa = Oa + d1
    Ea = Ea + dd * n1 / nn
    Va = Va + dd * (n1 / nn) * (1 - n1 / nn) * (nn - dd) / (nn - 1)
print("⟦age under 5 against older: O, E, chi2, p:|menores de 5 contra mais velhas: O, E, qui-quadrado, p:⟧", Oa, round(Ea, 2), round((Oa - Ea) ** 2 / Va, 2), round(stats.chi2.sf((Oa - Ea) ** 2 / Va, 1), 4))
Os = 0.0
Es = 0.0
Vs = 0.0
for y in [0, 1]:
    m = d["young"].to_numpy() == y
    t_s = T[m]
    e_s = E[m]
    g_s = group[m]
    o_s = 0.0
    ex_s = 0.0
    v_s = 0.0
    for u in np.unique(t_s[e_s == 1]):
        at = t_s >= u
        nn = at.sum()
        n1 = (at & (g_s == 1)).sum()
        dd = ((t_s == u) & (e_s == 1)).sum()
        d1 = ((t_s == u) & (e_s == 1) & (g_s == 1)).sum()
        o_s = o_s + d1
        ex_s = ex_s + dd * n1 / nn
        if nn > 1:
            v_s = v_s + dd * (n1 / nn) * (1 - n1 / nn) * (nn - dd) / (nn - 1)
    print("⟦stratum young =|estrato menores de 5 =⟧", y, ": n", int(m.sum()), ", chi2 =", round((o_s - ex_s) ** 2 / v_s, 2), ", p =", round(stats.chi2.sf((o_s - ex_s) ** 2 / v_s, 1), 4), ", HR =", round(np.exp((o_s - ex_s) / v_s), 3))
    Os = Os + o_s
    Es = Es + ex_s
    Vs = Vs + v_s
print("⟦stratified:|estratificado:⟧", Os, round(Es, 2), round(Vs, 2), round((Os - Es) ** 2 / Vs, 2), round(stats.chi2.sf((Os - Es) ** 2 / Vs, 1), 5))

# 2b. ⟦Difference of the proportions relapse-free at 180, 365 and 730 days|Diferença das proporções sem recidiva em 180, 365 e 730 dias⟧
for x in [180, 365, 730]:
    a8 = tabs["weeks8"][tabs["weeks8"]["t"] <= x].iloc[-1]
    a12 = tabs["weeks12"][tabs["weeks12"]["t"] <= x].iloc[-1]
    df = a12["S"] - a8["S"]
    se = np.sqrt(a12["var"] + a8["var"])
    print(x, round(df, 4), "se", round(se, 4), "(", round(df - 1.96 * se, 3), ",", round(df + 1.96 * se, 3), "), p =", round(2 * stats.norm.sf(abs(df / se)), 4))

# 3. ⟦Weighted log-rank tests (Fleming-Harrington) and Gehan-Breslow|Testes de log-rank ponderados (Fleming-Harrington) e Gehan-Breslow⟧
pooled = {}
S = 1.0
for u in np.unique(T[E == 1]):
    pooled[u] = S
    S = S * (1 - ((T == u) & (E == 1)).sum() / (T >= u).sum())
for name, rho, gamma, gehan in [("log-rank", 0, 0, False), ("(1,0)", 1, 0, False), ("(0,1)", 0, 1, False), ("(1,1)", 1, 1, False), ("Gehan-Breslow", 0, 0, True)]:
    num = 0.0
    var = 0.0
    for u in np.unique(T[E == 1]):
        at = T >= u
        nn = at.sum()
        n1 = (at & (group == 1)).sum()
        dd = ((T == u) & (E == 1)).sum()
        d1 = ((T == u) & (E == 1) & (group == 1)).sum()
        w = nn if gehan else pooled[u] ** rho * (1 - pooled[u]) ** gamma
        num = num + w * (d1 - dd * n1 / nn)
        var = var + w ** 2 * dd * (n1 / nn) * (1 - n1 / nn) * (nn - dd) / (nn - 1)
    print(name, ": chi2 =", round(num ** 2 / var, 3), ", p =", round(stats.chi2.sf(num ** 2 / var, 1), 5))
''')
C["s7"] = R('''
# 1. ⟦Hazard ratio from the log-rank quantities, and the Cox model as a check|Razão de riscos instantâneos a partir das quantidades do log-rank, e o modelo de Cox como conferência⟧
hr = np.exp((O1 - E1) / V)
se = 1 / np.sqrt(V)
print("HR =", round(hr, 3), "(", round(np.exp(np.log(hr) - 1.96 * se), 3), ",", round(np.exp(np.log(hr) + 1.96 * se), 3), ")")
cox = sm.PHReg(T, d[["w12"]].to_numpy(), status=E).fit()
print("Cox: HR =", round(np.exp(cox.params[0]), 3), np.exp(cox.conf_int()[0]).round(3))
cox2 = sm.PHReg(T, d[["w12", "young"]].to_numpy(), status=E).fit()
print("Cox + ⟦age under 5:|idade menor que 5:⟧", np.exp(cox2.params).round(3), np.exp(cox2.conf_int()).round(3).tolist())

# 2. ⟦Check of proportional hazards: log(-log S) and the proportions predicted by S1 = S0^theta|Verificação dos riscos proporcionais: log(-log S) e as proporções previstas por S1 = S0^theta⟧
for arm in ["weeks8", "weeks12"]:
    t = tabs[arm]
    print(arm, [round(float(np.log(-np.log(t[t["t"] <= x]["S"].iloc[-1]))), 3) for x in [60, 120, 240, 365, 540, 730]])
for x in [180, 365, 730]:
    s8 = float(tabs["weeks8"][tabs["weeks8"]["t"] <= x]["S"].iloc[-1])
    s12 = float(tabs["weeks12"][tabs["weeks12"]["t"] <= x]["S"].iloc[-1])
    print(x, ": ⟦observed 8 weeks, 12 weeks, predicted 12 weeks:|observado 8 semanas, 12 semanas, previsto 12 semanas:⟧", round(s8, 3), round(s12, 3), round(s8 ** hr, 3))

# 3. ⟦Number of events needed for a hazard ratio of 0.62 (80% power, 5% level)|Número de eventos necessário para uma razão de riscos instantâneos de 0,62 (poder de 80%, nível de 5%)⟧
print(round(4 * (1.96 + 0.8416) ** 2 / np.log(0.62) ** 2, 1), "⟦observed events:|eventos observados:⟧", int(E.sum()))
''')
C["s8"] = R('''
# 1. ⟦Sensitivity analyses for the 32 children lost to follow-up|Análises de sensibilidade para as 32 crianças perdidas no seguimento⟧
lost = (d["end_reason"] == "lost").to_numpy()
closure_time = (1095 - d["entry_day"]).to_numpy()
for name, tt, ee in [("⟦every lost child relapsed on the day of loss|toda criança perdida teve recidiva no dia da perda⟧", T, np.where(lost, 1, E)), ("⟦every lost child followed to closure without relapse|toda criança perdida seguida até o fechamento sem recidiva⟧", np.where(lost, closure_time, T), E)]:
    o = 0.0
    ex = 0.0
    v = 0.0
    for u in np.unique(tt[ee == 1]):
        at = tt >= u
        nn = at.sum()
        n1 = (at & (group == 1)).sum()
        dd = ((tt == u) & (ee == 1)).sum()
        d1 = ((tt == u) & (ee == 1) & (group == 1)).sum()
        o = o + d1
        ex = ex + dd * n1 / nn
        v = v + dd * (n1 / nn) * (1 - n1 / nn) * (nn - dd) / (nn - 1)
    print(name, ": O1 =", o, ", chi2 =", round((o - ex) ** 2 / v, 2), ", p =", round(stats.chi2.sf((o - ex) ** 2 / v, 1), 4), ", HR =", round(np.exp((o - ex) / v), 3))

# 2. ⟦The summary table of the report|A tabela-resumo do relatório⟧
print(pd.DataFrame({"S(365)": [round(float(tabs[a][tabs[a]["t"] <= 365]["S"].iloc[-1]), 3) for a in ["weeks8", "weeks12"]], "⟦median|mediana⟧": [float(tabs[a][tabs[a]["S"] <= 0.5]["t"].iloc[0]) for a in ["weeks8", "weeks12"]]}, index=["weeks8", "weeks12"]))

# 3. ⟦A Weibull simulation (shape 0.9, scale 520)|Uma simulação de Weibull (forma 0,9, escala 520)⟧
rng = np.random.default_rng(5)
w = 520 * (-np.log(rng.random(2000000))) ** (1 / 0.9)
for x in [100, 300, 700]:
    print(x, round((w > x).mean(), 4), round(np.exp(-(x / 520) ** 0.9), 4))
''')

EX = {}
def ex(k, en, pt, code): EX[k] = (en, pt, R(code))
ex(1, "Counts and naive summaries", "Contagens e resumos ingênuos", '''
# 1. ⟦Counts and naive summaries by arm|Contagens e resumos ingênuos por braço⟧
print(d.groupby("arm")["end_reason"].value_counts().unstack().to_dict(), d.groupby("arm")["relapse"].mean().round(3).to_dict(), d[d["relapse"] == 1].groupby("arm")["time_days"].mean().round(1).to_dict())
''')
ex(2, "Kaplan-Meier by hand", "Kaplan-Meier à mão", '''
# 1. ⟦Kaplan-Meier for the 12 first children (the cell of Section 7.4 prints the table)|Kaplan-Meier das 12 primeiras crianças (a célula da Seção 7.4 imprime a tabela)⟧
tt = first["time_days"].to_numpy()
ee = first["relapse"].to_numpy()
S = 1.0
for u in np.unique(tt[ee == 1]):
    S = S * (1 - ((tt == u) & (ee == 1)).sum() / (tt >= u).sum())
    print(u, round(S, 4))
''')
ex(3, "Curves, medians and numbers at risk", "Curvas, medianas e números em risco", '''
# 1. ⟦Proportions relapse-free, medians and numbers at risk|Proporções sem recidiva, medianas e números em risco⟧
for arm in ["weeks8", "weeks12"]:
    t = tabs[arm]
    print(arm, [round(float(t[t["t"] <= x]["S"].iloc[-1]), 3) for x in [90, 180, 365, 730]], float(t[t["S"] <= 0.5]["t"].iloc[0]), [int((d[d["arm"] == arm]["time_days"] >= x).sum()) for x in [0, 180, 365, 545, 730]])
''')
ex(4, "Three ways to the proportion relapsed", "Três formas da proporção com recidiva", '''
# 1. ⟦Kaplan-Meier, complete follow-up and censored as relapses at 365 days|Kaplan-Meier, seguimento completo e censuradas como recidivas em 365 dias⟧
for arm in ["weeks8", "weeks12"]:
    g = d[d["arm"] == arm]
    full = g[(g["time_days"] >= 365) | (g["relapse"] == 1)]
    print(arm, round(1 - float(tabs[arm][tabs[arm]["t"] <= 365]["S"].iloc[-1]), 3), round(((full["relapse"] == 1) & (full["time_days"] <= 365)).sum() / len(full), 3), round((g["time_days"] <= 365).mean(), 3))
''')
ex(5, "Greenwood and three intervals", "Greenwood e três intervalos", '''
# 1. ⟦Standard error and intervals at 365 days (see the cell of Section 7.5)|Erro padrão e intervalos em 365 dias (veja a célula da Seção 7.5)⟧
for arm in ["weeks8", "weeks12"]:
    last = tabs[arm][tabs[arm]["t"] <= 365].iloc[-1]
    print(arm, round(last["S"], 4), round(last["var"], 6), round(np.sqrt(last["var"]), 4))
''')
ex(6, "Median and interval", "Mediana e intervalo", '''
# 1. ⟦Median with its interval|Mediana com seu intervalo⟧
for arm in ["weeks8", "weeks12"]:
    sf = SurvfuncRight(d[d["arm"] == arm]["time_days"], d[d["arm"] == arm]["relapse"])
    print(arm, sf.quantile(0.5), sf.quantile_ci(0.5))
''')
ex(7, "Restricted mean survival time", "Tempo médio de sobrevida restrito", '''
# 1. ⟦RMST and the difference (see the cell of Section 7.5)|RMST e a diferença (veja a célula da Seção 7.5)⟧
for tau in [365, 730]:
    print(tau, {k[1]: (round(v[0], 1), round(v[1], 1)) for k, v in rm.items() if k[0] == tau})
''')
ex(8, "Log-rank test and hazard ratio", "Teste de log-rank e razão de riscos instantâneos", '''
# 1. ⟦Observed, expected, variance, statistic and hazard ratio|Observados, esperados, variância, estatística e razão de riscos instantâneos⟧
print(O1, round(E1, 2), round(V, 2), round(chi2, 3), round(stats.chi2.sf(chi2, 1), 5), round(hr, 3), round(np.exp(np.log(hr) - 1.96 * se), 3), round(np.exp(np.log(hr) + 1.96 * se), 3))
''')
ex(9, "Age and the stratified test", "Idade e o teste estratificado", '''
# 1. ⟦Age test and the stratified test (see the cell of Section 7.6)|Teste da idade e o teste estratificado (veja a célula da Seção 7.6)⟧
print(round((Oa - Ea) ** 2 / Va, 2), round((Os - Es) ** 2 / Vs, 2), round(stats.chi2.sf((Os - Es) ** 2 / Vs, 1), 5))
''')
ex(10, "Reverse Kaplan-Meier", "Kaplan-Meier reverso", '''
# 1. ⟦Median follow-up|Mediana de seguimento⟧
print(SurvfuncRight(T, 1 - E).quantile(0.5), np.median(T), np.median(T[E == 0]))
''')
ex(11, "Nelson-Aalen", "Nelson-Aalen", '''
# 1. ⟦Cumulative hazard against -log S (see the cell of Section 7.3)|Risco acumulado contra -log S (veja a célula da Seção 7.3)⟧
for arm in ["weeks8", "weeks12"]:
    t = tabs[arm]
    print(arm, [round(float(np.sum(t[t["t"] <= x]["d"] / t[t["t"] <= x]["n"])), 3) for x in [365, 730]], [round(float(-np.log(t[t["t"] <= x]["S"].iloc[-1])), 3) for x in [365, 730]])
''')
ex(12, "Log-log plot and predicted proportions", "Gráfico log-log e proporções previstas", '''
# 1. ⟦log(-log S) and S0 ** theta|log(-log S) e S0 ** theta⟧
for x in [180, 365, 730]:
    print(x, round(float(tabs["weeks8"][tabs["weeks8"]["t"] <= x]["S"].iloc[-1]) ** 0.618, 3), round(float(tabs["weeks12"][tabs["weeks12"]["t"] <= x]["S"].iloc[-1]), 3))
''')
ex(13, "Sensitivity to the lost children", "Sensibilidade às crianças perdidas", '''
# 1. ⟦See the cell of Section 7.8|Veja a célula da Seção 7.8⟧
print("see Section 7.8")
''')
ex(14, "Number of events", "Número de eventos", '''
# 1. ⟦Events needed for a hazard ratio of 0.62|Eventos necessários para uma razão de riscos instantâneos de 0,62⟧
print(np.ceil(4 * (1.96 + 0.8416) ** 2 / np.log(0.62) ** 2), int(E.sum()))
''')
ex(15, "Rates by interval", "Taxas por intervalo", '''
# 1. ⟦See the cell of Section 7.3|Veja a célula da Seção 7.3⟧
print("see Section 7.3")
''')
ex(16, "Differences at fixed times", "Diferenças em tempos fixos", '''
# 1. ⟦See the cell of Section 7.6|Veja a célula da Seção 7.6⟧
print("see Section 7.6")
''')
ex(17, "Weighted log-rank tests", "Testes de log-rank ponderados", '''
# 1. ⟦See the cell of Section 7.6|Veja a célula da Seção 7.6⟧
print("see Section 7.6")
''')
ex(18, "Simulation of censoring", "Simulação de censura", '''
# 1. ⟦See the cell of Section 7.2|Veja a célula da Seção 7.2⟧
print("see Section 7.2")
''')
ex(19, "Weibull simulation", "Simulação de Weibull", '''
# 1. ⟦See the cell of Section 7.8|Veja a célula da Seção 7.8⟧
print("see Section 7.8")
''')

SECTIONS = [
    ("7.1", "Introduction", "Introdução", "The committee asks eight questions; the data are read below.", "O comitê faz oito perguntas; os dados são lidos abaixo.", "load"),
    ("7.2", "Censoring and why the usual summaries fail", "Censura e por que os resumos usuais falham", "What is censoring, and why do the usual summaries fail?", "O que é censura, e por que os resumos usuais falham?", "s2"),
    ("7.3", "The survival function, the hazard, and the cumulative hazard", "A função de sobrevida, o risco instantâneo e o risco acumulado", "How are they defined, and how do they relate?", "Como se definem, e como se relacionam?", "s3"),
    ("7.4", "The Kaplan-Meier estimator", "O estimador de Kaplan-Meier", "How is the proportion relapse-free estimated when some children are censored?", "Como se estima a proporção sem recidiva quando algumas crianças são censuradas?", "s4"),
    ("7.5", "Uncertainty and summaries of a survival curve", "Incerteza e resumos de uma curva de sobrevida", "How uncertain is the curve, and what summaries does it give?", "Quão incerta é a curva, e que resumos ela dá?", "s5"),
    ("7.6", "Comparing two curves: the log-rank test", "Comparar duas curvas: o teste de log-rank", "Do the two curves differ?", "As duas curvas diferem?", "s6"),
    ("7.7", "The hazard ratio", "A razão de riscos instantâneos", "How large is the difference, and what does the hazard ratio mean?", "Quão grande é a diferença, e o que significa a razão de riscos instantâneos?", "s7"),
    ("7.8", "Reporting a time-to-event analysis", "Relatar uma análise de tempo até o evento", "What if the children lost to follow-up were different, and what must the report state?", "E se as crianças perdidas fossem diferentes, e o que o relatório deve informar?", "s8"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch07" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 20):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
