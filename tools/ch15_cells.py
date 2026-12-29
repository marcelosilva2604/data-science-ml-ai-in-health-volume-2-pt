"""All code cells of the Chapter 15 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; one helper only (the standardization by a logistic outcome model, g-formula), because several sections reuse it.
The case: early corticosteroid and death by 30 days in 6,000 adults hospitalized with pneumonia; the truth is known by construction."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 15 · Confounding and Causal Diagrams: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, early corticosteroid and death by 30 days in a pneumonia cohort, through the hospital group's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/pneumonia_cohort.csv` is what an analyst sees (6,000 patients). `data/pneumonia_truth.csv` has the unmeasured frailty and both potential outcomes for every patient: it exists **by construction**; a real analyst never has it. Columns of the cohort file: `patient_id`, `severity`, `age`, `diabetes`, `comorbidity`, `steroid`, `ventilation`, `delirium`, `death`.

**Methods.** Counterfactual contrasts, stratification and Mantel-Haenszel, standardization by a logistic outcome model (g-formula), the bootstrap, subgroup effects, and the E-value are computed with `pandas`, `numpy`, and `statsmodels`. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 15 · Confusão e Diagramas Causais: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, corticoide precoce e óbito em 30 dias em uma coorte de pneumonia, pelas perguntas do grupo hospitalar. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/pneumonia_cohort.csv` é o que um analista vê (6.000 pacientes). `data/pneumonia_truth.csv` tem a fragilidade não medida e os dois desfechos potenciais de cada paciente: existe **por construção**; um analista real nunca o tem. Colunas do arquivo da coorte: `patient_id`, `severity`, `age`, `diabetes`, `comorbidity`, `steroid`, `ventilation`, `delirium`, `death`.

**Métodos.** Contrastes contrafactuais, estratificação e Mantel-Haenszel, padronização por um modelo logístico de desfecho (fórmula g), o bootstrap, efeitos em subgrupos e o E-value são calculados com `pandas`, `numpy` e `statsmodels`. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 16, `generate_data.py`). Teaching values only; nothing here is a recommendation about corticosteroids in pneumonia.|Dados sintéticos (semente 16, `generate_data.py`). Valores de ensino; nada aqui é recomendação sobre corticoides na pneumonia.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the files and define the one helper: standardization by a logistic outcome model (g-formula)|Leia os arquivos e defina o único auxiliar: padronização por um modelo logístico de desfecho (fórmula g)⟧
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

d = pd.read_csv("data/pneumonia_cohort.csv")
t = pd.read_csv("data/pneumonia_truth.csv")
n = len(d)
A = d["steroid"].to_numpy()
Y0 = t["death_if_untreated"].to_numpy()
Y1 = t["death_if_treated"].to_numpy()
f_full = "death ~ steroid + severity + age + diabetes + comorbidity"

def gformula(data, formula):
    # fit the logistic model, predict every patient with steroid = 1 and with steroid = 0, average
    model = smf.logit(formula, data).fit(disp=0)
    d1 = data.copy()
    d1["steroid"] = 1
    d0 = data.copy()
    d0["steroid"] = 0
    r1 = model.predict(d1).mean()
    r0 = model.predict(d0).mean()
    return r1 - r0, r1 / r0, r1, r0, model

# 2. ⟦Describe the cohort|Descreva a coorte⟧
print("⟦Patients, treated, deaths:|Pacientes, tratados, óbitos:⟧", n, int(A.sum()), "(", round(100 * A.mean(), 1), "%) ,", int(d["death"].sum()), "(", round(100 * d["death"].mean(), 1), "%)")
print("⟦age mean, sd:|idade média, dp:⟧", round(d["age"].mean(), 1), round(d["age"].std(), 1), "; ⟦diabetes:|diabetes:⟧", round(100 * d["diabetes"].mean(), 1), "% ; ⟦ventilation:|ventilação:⟧", round(100 * d["ventilation"].mean(), 1), "% ; delirium", round(100 * d["delirium"].mean(), 1), "%")
''')
C["s2"] = R('''
# 1. ⟦The truth known by construction: both potential outcomes|A verdade conhecida por construção: os dois desfechos potenciais⟧
print("⟦risk if all treated, if none; effect (difference, ratio):|risco se todos tratados, se nenhum; efeito (diferença, razão):⟧", round(Y1.mean(), 4), round(Y0.mean(), 4), round(Y1.mean() - Y0.mean(), 4), round(Y1.mean() / Y0.mean(), 3))
print("⟦effect among the treated, among the untreated:|efeito entre os tratados, entre os não tratados:⟧", round((Y1 - Y0)[A == 1].mean(), 4), round((Y1 - Y0)[A == 0].mean(), 4))
print("⟦first six patients: treatment, death if untreated, death if treated, observed:|seis primeiros pacientes: tratamento, óbito se não tratado, óbito se tratado, observado:⟧", [int(v) for v in A[:6]], [int(v) for v in Y0[:6]], [int(v) for v in Y1[:6]], [int(v) for v in d["death"][:6]])

# 2. ⟦What the analyst sees: the crude comparison|O que o analista vê: a comparação bruta⟧
r1 = d["death"][A == 1].mean()
r0 = d["death"][A == 0].mean()
se = np.sqrt(r1 * (1 - r1) / (A == 1).sum() + r0 * (1 - r0) / (A == 0).sum())
print("⟦risk treated, untreated; difference, interval; ratio; odds ratio:|risco tratados, não tratados; diferença, intervalo; razão; razão de chances:⟧", round(r1, 4), round(r0, 4), round(r1 - r0, 4), round(r1 - r0 - 1.96 * se, 4), round(r1 - r0 + 1.96 * se, 4), round(r1 / r0, 3), round((r1 / (1 - r1)) / (r0 / (1 - r0)), 3))
print("⟦crude error against the truth:|erro bruto contra a verdade:⟧", round(r1 - r0 - (Y1 - Y0).mean(), 4))
''')
C["s3"] = R('''
# 1. ⟦Table 15.2: means by treatment group|Tabela 15.2: médias por grupo de tratamento⟧
print(d.groupby("steroid")[["severity", "age", "diabetes", "comorbidity", "ventilation", "delirium", "death"]].mean().round(3))

# 2. ⟦Treatment and death by fifth of severity|Tratamento e óbito por quinto de gravidade⟧
q = pd.qcut(d["severity"], 5, labels=False)
print("⟦proportion treated by fifth:|proporção tratada por quinto:⟧", d.groupby(q)["steroid"].mean().round(3).tolist(), "; ⟦death:|óbito:⟧", d.groupby(q)["death"].mean().round(3).tolist(), "; ⟦correlation severity-treatment:|correlação gravidade-tratamento:⟧", round(np.corrcoef(d["severity"], A)[0, 1], 3))

# 3. ⟦Positivity: range of severity, treated share by tenth, and the 15 cells severity fifth x age group|Positividade: faixa da gravidade, proporção tratada por décimo e as 15 células quinto de gravidade x faixa etária⟧
print("⟦severity range, treated and untreated:|faixa de gravidade, tratados e não tratados:⟧", round(d["severity"][A == 1].min(), 2), round(d["severity"][A == 1].max(), 2), round(d["severity"][A == 0].min(), 2), round(d["severity"][A == 0].max(), 2))
dec = d.groupby(pd.qcut(d["severity"], 10))["steroid"].mean()
print("⟦treated share in the lowest and highest tenth:|proporção tratada no décimo mais baixo e no mais alto:⟧", round(dec.iloc[0], 3), round(dec.iloc[-1], 3), "; ⟦tenths with no one or everyone treated:|décimos sem ninguém ou com todos tratados:⟧", int(((dec == 0) | (dec == 1)).sum()))
d["sev_q"] = q
d["age_g"] = pd.cut(d["age"], [0, 60, 75, 120], labels=False, right=False)
cells = d.groupby(["sev_q", "age_g"])["steroid"].agg(["size", "sum"])
cells["untreated"] = cells["size"] - cells["sum"]
print("⟦fewest treated, fewest untreated in a cell:|menos tratados, menos não tratados em uma célula:⟧", int(cells["sum"].min()), int(cells["untreated"].min()), "(", len(cells), "⟦cells|células⟧", ")")
''')
C["s4"] = R('''
# 1. ⟦Association of the treatment with measured variables and with the unmeasured frailty (the open backdoor paths)|Associação do tratamento com variáveis medidas e com a fragilidade não medida (os caminhos de porta dos fundos abertos)⟧
dd = d.merge(t, on="patient_id")
print("⟦correlation of treatment with severity, age, frailty:|correlação do tratamento com gravidade, idade, fragilidade:⟧", round(np.corrcoef(dd["steroid"], dd["severity"])[0, 1], 3), round(np.corrcoef(dd["steroid"], dd["age"])[0, 1], 3), round(np.corrcoef(dd["steroid"], dd["frailty"])[0, 1], 3))
print("⟦correlation of death with severity, age, frailty:|correlação do óbito com gravidade, idade, fragilidade:⟧", round(np.corrcoef(dd["death"], dd["severity"])[0, 1], 3), round(np.corrcoef(dd["death"], dd["age"])[0, 1], 3), round(np.corrcoef(dd["death"], dd["frailty"])[0, 1], 3))

# 2. ⟦Frailty odds ratios from separate treatment and outcome models: with the treatment and with death|Razões de chances da fragilidade em modelos separados de tratamento e desfecho: com o tratamento e com o óbito⟧
m_t = smf.logit("steroid ~ severity + age + diabetes + frailty", dd).fit(disp=0)
m_y = smf.logit(f_full + " + frailty", dd).fit(disp=0)
print("⟦frailty, odds ratio per unit of the score with treatment, with death:|fragilidade, razão de chances por unidade do escore com o tratamento, com o óbito:⟧", round(np.exp(m_t.params["frailty"]), 2), round(np.exp(m_y.params["frailty"]), 2))
''')
C["s5"] = R('''
# 1. ⟦Stratification by fifth of severity: risks, differences, ratios|Estratificação por quinto de gravidade: riscos, diferenças, razões⟧
rows = []
for k, g in d.groupby("sev_q"):
    a1 = g["death"][g["steroid"] == 1].mean()
    a0 = g["death"][g["steroid"] == 0].mean()
    rows.append([k + 1, len(g), int(g["steroid"].sum()), float(round(a1, 4)), float(round(a0, 4)), float(round(a1 - a0, 4)), float(round(a1 / a0, 3))])
print(pd.DataFrame(rows, columns=["fifth", "patients", "treated", "risk_T", "risk_U", "diff", "ratio"]).to_string(index=False))
sizes = [r[1] for r in rows]
print("⟦standardized difference (stratum sizes):|diferença padronizada (tamanhos dos estratos):⟧", round(sum(len(g) * (g["death"][g["steroid"] == 1].mean() - g["death"][g["steroid"] == 0].mean()) for _, g in d.groupby("sev_q")) / len(d), 4))

# 2. ⟦Mantel-Haenszel risk ratio: by fifth of severity, and by fifth x age group (15 strata)|Razão de riscos de Mantel-Haenszel: por quinto de gravidade e por quinto x faixa etária (15 estratos)⟧
for label, keys in [("⟦severity fifths|quintos de gravidade⟧", ["sev_q"]), ("⟦severity x age (15)|gravidade x idade (15)⟧", ["sev_q", "age_g"])]:
    num = 0.0
    den = 0.0
    for key, g in d.groupby(keys):
        a = ((g["steroid"] == 1) & (g["death"] == 1)).sum()
        n1 = (g["steroid"] == 1).sum()
        c = ((g["steroid"] == 0) & (g["death"] == 1)).sum()
        n0 = (g["steroid"] == 0).sum()
        num = num + a * n0 / len(g)
        den = den + c * n1 / len(g)
    print(label, ":", round(num / den, 3))

# 3. ⟦Standardization (g-formula) with the measured confounders, and its bootstrap interval (2,000 samples)|Padronização (fórmula g) com os confundidores medidos e seu intervalo bootstrap (2.000 amostras)⟧
rd, rr, p1, p0, model = gformula(d, f_full)
print("⟦odds ratio of the drug, interval:|razão de chances do medicamento, intervalo:⟧", round(np.exp(model.params["steroid"]), 3), np.round(np.exp(model.conf_int().loc["steroid"]).to_numpy(), 3))
print("⟦standardized risk if treated, if untreated; difference; ratio:|risco padronizado se tratados, se não tratados; diferença; razão:⟧", round(p1, 4), round(p0, 4), round(rd, 4), round(rr, 3))
rng = np.random.default_rng(3)
boot_rd = []
boot_rr = []
for b in range(2000):
    sample = d.iloc[rng.integers(0, n, n)]
    r_ = gformula(sample, f_full)
    boot_rd.append(r_[0])
    boot_rr.append(r_[1])
print("⟦bootstrap interval of the difference, of the ratio:|intervalo bootstrap da diferença, da razão:⟧", np.round(np.percentile(boot_rd, [2.5, 97.5]), 4), np.round(np.percentile(boot_rr, [2.5, 97.5]), 3))
print("⟦error against the truth:|erro contra a verdade:⟧", round(rd - (Y1 - Y0).mean(), 4))

# 4. ⟦The oracle: adding the unmeasured frailty to the model|O oráculo: acrescentando ao modelo a fragilidade não medida⟧
rdo, rro, p1o, p0o, mo = gformula(dd, f_full + " + frailty")
print("⟦oracle: difference, ratio, odds ratio:|oráculo: diferença, razão, razão de chances:⟧", round(rdo, 4), round(rro, 3), round(np.exp(mo.params["steroid"]), 3))
''')
C["s6"] = R('''
# 1. ⟦Adjusting for the mediator (mechanical ventilation)|Ajustando para o mediador (ventilação mecânica)⟧
rdm, rrm, p1m, p0m, mm = gformula(d, f_full + " + ventilation")
print("⟦with ventilation: odds ratio, difference, ratio:|com ventilação: razão de chances, diferença, razão:⟧", round(np.exp(mm.params["steroid"]), 3), round(rdm, 4), round(rrm, 3))

# 2. ⟦Adjusting for the collider (delirium), and restricting to delirium or not|Ajustando para o colisor (delirium) e restringindo ou não ao delirium⟧
rdc, rrc, p1c, p0c, mc = gformula(d, f_full + " + delirium")
print("⟦with delirium: odds ratio, difference, ratio:|com delirium: razão de chances, diferença, razão:⟧", round(np.exp(mc.params["steroid"]), 3), round(rdc, 4), round(rrc, 3))
for k in [0, 1]:
    g = d[d["delirium"] == k]
    rdk, rrk, p1k, p0k, mk = gformula(g, f_full)
    print("delirium =", k, ": n", len(g), ", ⟦crude difference|diferença bruta⟧", round(g["death"][g["steroid"] == 1].mean() - g["death"][g["steroid"] == 0].mean(), 4), ", ⟦adjusted OR|RC ajustada⟧", round(np.exp(mk.params["steroid"]), 3), ", ⟦standardized difference|diferença padronizada⟧", round(rdk, 4))
print("⟦correlation of the drug with frailty: overall, delirium, no delirium:|correlação do medicamento com a fragilidade: total, com delirium, sem delirium⟧", round(np.corrcoef(dd["steroid"], dd["frailty"])[0, 1], 3), round(np.corrcoef(dd[dd["delirium"] == 1]["steroid"], dd[dd["delirium"] == 1]["frailty"])[0, 1], 3), round(np.corrcoef(dd[dd["delirium"] == 0]["steroid"], dd[dd["delirium"] == 0]["frailty"])[0, 1], 3))

# 3. ⟦Pitfall: one regression with everything, and the standardized difference with mediator and collider together|Armadilha: uma regressão com tudo e a diferença padronizada com mediador e colisor juntos⟧
m_all = smf.logit("death ~ steroid + severity + age + diabetes + comorbidity + ventilation + delirium", d).fit(disp=0)
print("⟦odds ratios:|razões de chances:⟧", np.round(np.exp(m_all.params.drop("Intercept")), 3).to_dict())
rd_both = gformula(d, f_full + " + ventilation + delirium")[0]
print("⟦standardized difference with both:|diferença padronizada com os dois:⟧", round(rd_both, 4))
print("⟦errors against the truth: crude, measured confounders, oracle, mediator, collider:|erros contra a verdade: bruta, confundidores medidos, oráculo, mediador, colisor:⟧", round(r1 - r0 - (Y1 - Y0).mean(), 4), round(rd - (Y1 - Y0).mean(), 4), round(rdo - (Y1 - Y0).mean(), 4), round(rdm - (Y1 - Y0).mean(), 4), round(rdc - (Y1 - Y0).mean(), 4))
''')
C["s7"] = R('''
# 1. ⟦Standardized and true differences by age group and by third of severity|Diferenças padronizada e verdadeira por faixa etária e por terço de gravidade⟧
dd["age_g"] = pd.cut(dd["age"], [0, 60, 75, 120], labels=["<60", "60-74", ">=75"], right=False)
dd["sev_t"] = pd.qcut(dd["severity"], 3, labels=["low", "mid", "high"])
for col in ["age_g", "sev_t"]:
    for lev, g in dd.groupby(col):
        rd_g = gformula(g, f_full)[0]
        true_g = (g["death_if_treated"] - g["death_if_untreated"]).mean()
        print(col, lev, ": n", len(g), ", ⟦risk if untreated (true)|risco se não tratados (verdadeiro)⟧", round(g["death_if_untreated"].mean(), 3), ", ⟦adjusted|ajustada⟧", round(rd_g, 4), ", ⟦true|verdadeira⟧", round(true_g, 4))

# 2. ⟦Interaction on the conditional log-odds scale: drug x severity|Interação na escala do logaritmo das chances condicionais: medicamento x gravidade⟧
m_int = smf.logit("death ~ steroid * severity + age + diabetes + comorbidity", d).fit(disp=0)
print("⟦interaction coefficient, p value:|coeficiente de interação, valor p:⟧", round(m_int.params["steroid:severity"], 3), round(m_int.pvalues["steroid:severity"], 3))
''')
C["s8"] = R('''
# 1. ⟦E-value: RR* + sqrt(RR* (RR* - 1)), with RR* = 1/RR when RR < 1|E-value: RR* + raiz(RR* (RR* - 1)), com RR* = 1/RR quando RR < 1⟧
def evalue(rr_):
    if rr_ < 1:
        rr_ = 1 / rr_
    return rr_ + np.sqrt(rr_ * (rr_ - 1))
ci_rr = np.percentile(boot_rr, [2.5, 97.5])
print("⟦adjusted RR, E-value; E-value for the limit closest to 1; crude RR, E-value:|RR ajustada, E-value; E-value do limite mais próximo de 1; RR bruta, E-value:⟧", round(rr, 3), round(evalue(rr), 2), round(evalue(ci_rr[1]), 2), round(r1 / r0, 3), round(evalue(r1 / r0), 2))
print("⟦frailty, fitted odds ratios per unit of the score (not the E-value sensitivity parameters): with treatment inverse, with death:|fragilidade, razões de chances ajustadas por unidade do escore (não são os parâmetros de sensibilidade do E-value): inverso com o tratamento, com o óbito:⟧", round(1 / np.exp(m_t.params["frailty"]), 2), round(np.exp(m_y.params["frailty"]), 2))
''')
C["s9"] = R('''
# 1. ⟦The table of estimates of the report (percentage points)|A tabela de estimativas do relatório (pontos percentuais)⟧
truth_rd = (Y1 - Y0).mean()
table = [("⟦truth (by construction)|verdade (por construção)⟧", truth_rd), ("⟦crude|bruta⟧", r1 - r0), ("⟦severity fifths only|só quintos de gravidade⟧", np.average([r_[5] for r_ in rows], weights=sizes)), ("⟦measured confounders (g-formula)|confundidores medidos (fórmula g)⟧", rd), ("⟦+ frailty (oracle)|+ fragilidade (oráculo)⟧", rdo), ("⟦+ ventilation (mediator)|+ ventilação (mediador)⟧", rdm), ("⟦+ delirium (collider)|+ delirium (colisor)⟧", rdc)]
for label, est in table:
    print(label, ":", round(100 * est, 1), "⟦points; error|pontos; erro⟧", round(100 * (est - truth_rd), 1))
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Cohort and Table 15.2", "Coorte e Tabela 15.2", '''
# 1. ⟦Treated, deaths, means by group (cell of Section 15.3)|Tratados, óbitos, médias por grupo (célula da Seção 15.3)⟧
print(int(A.sum()), round(d["death"].mean(), 3))
print(d.groupby("steroid")[["severity", "age", "diabetes", "comorbidity", "ventilation", "delirium", "death"]].mean().round(3))
''')
ex(2, "Crude comparison", "Comparação bruta", '''
# 1. ⟦Crude risks, difference with interval, ratio, odds ratio|Riscos brutos, diferença com intervalo, razão, razão de chances⟧
print(round(r1, 4), round(r0, 4), round(r1 - r0, 4), round(r1 - r0 - 1.96 * se, 4), round(r1 - r0 + 1.96 * se, 4), round(r1 / r0, 3), round((r1 / (1 - r1)) / (r0 / (1 - r0)), 3))
''')
ex(3, "The truth by construction", "A verdade por construção", '''
# 1. ⟦True risks, effect, effect among the treated and among the untreated|Riscos verdadeiros, efeito, efeito entre os tratados e entre os não tratados⟧
print(round(Y1.mean(), 4), round(Y0.mean(), 4), round(Y1.mean() - Y0.mean(), 4), round(Y1.mean() / Y0.mean(), 3), round((Y1 - Y0)[A == 1].mean(), 4), round((Y1 - Y0)[A == 0].mean(), 4))
''')
ex(4, "Treatment and death by severity", "Tratamento e óbito por gravidade", '''
# 1. ⟦By fifth of severity (cell of Section 15.3)|Por quinto de gravidade (célula da Seção 15.3)⟧
print(d.groupby("sev_q")["steroid"].mean().round(3).tolist(), d.groupby("sev_q")["death"].mean().round(3).tolist(), round(np.corrcoef(d["severity"], A)[0, 1], 3))
''')
ex(5, "Positivity", "Positividade", '''
# 1. ⟦Severity ranges and treated share by tenth|Faixas de gravidade e proporção tratada por décimo⟧
print(round(d["severity"][A == 1].min(), 2), round(d["severity"][A == 1].max(), 2), round(d["severity"][A == 0].min(), 2), round(d["severity"][A == 0].max(), 2), dec.round(3).tolist())
''')
ex(6, "Stratified risks", "Riscos estratificados", '''
# 1. ⟦Rows of the stratified table and the standardized difference|Linhas da tabela estratificada e a diferença padronizada⟧
for r_ in rows:
    print(r_)
print("⟦standardized difference (unrounded strata)|diferença padronizada (estratos sem arredondar)⟧", round(sum(len(g) * (g["death"][g["steroid"] == 1].mean() - g["death"][g["steroid"] == 0].mean()) for _, g in d.groupby("sev_q")) / len(d), 4))
''')
ex(7, "Mantel-Haenszel", "Mantel-Haenszel", '''
# 1. ⟦Mantel-Haenszel ratios (cell of Section 15.5)|Razões de Mantel-Haenszel (célula da Seção 15.5)⟧
for keys in [["sev_q"], ["sev_q", "age_g"]]:
    num = 0.0
    den = 0.0
    for key, g in d.groupby(keys):
        num = num + ((g["steroid"] == 1) & (g["death"] == 1)).sum() * (g["steroid"] == 0).sum() / len(g)
        den = den + ((g["steroid"] == 0) & (g["death"] == 1)).sum() * (g["steroid"] == 1).sum() / len(g)
    print(keys, round(num / den, 3))
''')
ex(8, "Logistic outcome model", "Modelo logístico de desfecho", '''
# 1. ⟦Odds ratio of the drug and the coefficients|Razão de chances do medicamento e os coeficientes⟧
print(round(np.exp(model.params["steroid"]), 3), np.round(np.exp(model.conf_int().loc["steroid"]).to_numpy(), 3), model.params.round(3).to_dict())
''')
ex(9, "Standardization", "Padronização", '''
# 1. ⟦Standardized risks, difference, ratio|Riscos padronizados, diferença, razão⟧
print(round(p1, 4), round(p0, 4), round(rd, 4), round(rr, 3))
''')
ex(10, "Bootstrap interval", "Intervalo bootstrap", '''
# 1. ⟦Bootstrap intervals (2,000 samples)|Intervalos bootstrap (2.000 amostras)⟧
print(np.round(np.percentile(boot_rd, [2.5, 97.5]), 4), np.round(np.percentile(boot_rr, [2.5, 97.5]), 3))
''')
ex(11, "Truth and oracle", "Verdade e oráculo", '''
# 1. ⟦Error against the truth and the oracle result|Erro contra a verdade e o resultado do oráculo⟧
print(round(rd - (Y1 - Y0).mean(), 4), round(rdo, 4), round(rro, 3), round(np.exp(mo.params["steroid"]), 3))
''')
ex(12, "Adjusting for the mediator", "Ajustando para o mediador", '''
# 1. ⟦With ventilation in the model (cell of Section 15.6)|Com ventilação no modelo (célula da Seção 15.6)⟧
print(round(np.exp(mm.params["steroid"]), 3), round(rdm, 4), round(rrm, 3))
''')
ex(13, "Adjusting for the collider", "Ajustando para o colisor", '''
# 1. ⟦With delirium in the model, and restricted|Com delirium no modelo e restrito⟧
print(round(np.exp(mc.params["steroid"]), 3), round(rdc, 4), round(rrc, 3))
for k in [0, 1]:
    g = d[d["delirium"] == k]
    print(k, len(g), round(gformula(g, f_full)[0], 4))
# 2. ⟦Correlation of the drug with the frailty: overall, with delirium, without delirium|Correlação do medicamento com a fragilidade: total, com delirium, sem delirium⟧
print(round(np.corrcoef(dd["steroid"], dd["frailty"])[0, 1], 3), round(np.corrcoef(dd[dd["delirium"] == 1]["steroid"], dd[dd["delirium"] == 1]["frailty"])[0, 1], 3), round(np.corrcoef(dd[dd["delirium"] == 0]["steroid"], dd[dd["delirium"] == 0]["frailty"])[0, 1], 3))
''')
ex(14, "One regression with everything", "Uma regressão com tudo", '''
# 1. ⟦Odds ratios of the model with every measured variable|Razões de chances do modelo com toda variável medida⟧
print(np.round(np.exp(m_all.params.drop("Intercept")), 3).to_dict(), round(rd_both, 4))
''')
ex(15, "Subgroups and interaction", "Subgrupos e interação", '''
# 1. ⟦Interaction coefficient (cell of Section 15.7)|Coeficiente de interação (célula da Seção 15.7)⟧
print(round(m_int.params["steroid:severity"], 3), round(m_int.pvalues["steroid:severity"], 3))
for col_ in ["age_g", "sev_t"]:
    for lev, g in dd.groupby(col_):
        print(col_, lev, len(g), round(gformula(g, f_full)[0], 3), round((g["death_if_treated"] - g["death_if_untreated"]).mean(), 3))
''')
ex(16, "E-values", "E-values", '''
# 1. ⟦E-values (cell of Section 15.8)|E-values (célula da Seção 15.8)⟧
print(round(evalue(rr), 2), round(evalue(ci_rr[1]), 2), round(evalue(r1 / r0), 2))
''')
ex(17, "Frailty odds ratios and the E-value", "Razões de chances da fragilidade e o E-value", '''
# 1. ⟦Fitted frailty odds ratios (not placeable on the E-value diagram)|Razões de chances ajustadas da fragilidade (não situáveis no diagrama do E-value)⟧
print(round(np.exp(m_t.params["frailty"]), 2), round(1 / np.exp(m_t.params["frailty"]), 2), round(np.exp(m_y.params["frailty"]), 2))
''')

SECTIONS = [
    ("15.1", "Introduction", "Introdução", "The hospital group asks the following questions; the data are read below.", "O grupo hospitalar faz as seguintes perguntas; os dados são lidos abaixo.", "load"),
    ("15.2", "Counterfactual outcomes and the causal effect", "Desfechos contrafactuais e o efeito causal", "What does it mean for the drug to have an effect?", "O que significa o medicamento ter efeito?", "s2"),
    ("15.3", "Consistency, exchangeability, and positivity", "Consistência, permutabilidade e positividade", "Why does comparing treated and untreated patients not answer it?", "Por que comparar tratados e não tratados não responde a isso?", "s3"),
    ("15.4", "Causal diagrams", "Diagramas causais", "Which variables need adjustment, and which must not be adjusted for?", "Que variáveis precisam de ajuste, e quais não devem ser ajustadas?", "s4"),
    ("15.5", "Adjusting for confounding", "Ajustar para a confusão", "How is the adjustment done?", "Como o ajuste é feito?", "s5"),
    ("15.6", "What not to adjust for: mediators and colliders", "O que não ajustar: mediadores e colisores", "Why not adjust for everything that was measured?", "Por que não ajustar para tudo que foi medido?", "s6"),
    ("15.7", "Effect modification", "Modificação do efeito", "Does the effect differ across patients?", "O efeito difere entre os pacientes?", "s7"),
    ("15.8", "Unmeasured confounding and the E-value", "Confusão não medida e o E-value", "What happens if a variable that matters was not measured?", "O que acontece se uma variável que importa não foi medida?", "s8"),
    ("15.9", "Reporting a causal analysis and what the hospital group can conclude", "Relatar uma análise causal e o que o grupo hospitalar pode concluir", "What must the report state?", "O que o relatório deve informar?", "s9"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch15" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        part_a.append(("code", C[key]))
    exs = []
    for n_ in range(1, 18):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
