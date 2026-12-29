"""All code cells of the Chapter 14 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; the weights, the linearization, the jackknife, the bootstrap and the simulation are written out with groupby and loops
(one helper only, the linearized variance of a weighted ratio, because every section reuses it).
The case: full vaccination for age in a synthetic survey of 218,020 children in five regions, 1,800 sampled in 120 census areas, 1,310 responders."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 14 · Complex Surveys and Weighting: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, the coverage of full vaccination for age in a stratified two-stage survey, through the program's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/survey_children.csv` is the survey file (1,800 sampled children; vaccination known only for the 1,310 responders). `data/population_totals.csv` has the census counts by region and urban area. The population itself (`data/population_children.csv.gz`, 218,020 children) and `data/population_truth.csv` exist **by construction**; a real analyst never has them. Columns of the survey file: `child_id`, `stratum` (region), `psu_id` (census area), `urban`, `age_months`, `mother_edu`, `wealth`, `distance_km`, `responded`, `vaccinated`, `n_psu_region`, `psu_size`, `w_design`.

**Methods.** Weights, nonresponse adjustment, post-stratification, raking, the Horvitz-Thompson total, Taylor linearization, jackknife, bootstrap, design effects, domains, weighted regression, and repeated sampling are computed with `pandas` and `numpy`. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 14 · Inquéritos Complexos e Ponderação: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, a cobertura de vacinação completa para a idade em um inquérito estratificado em dois estágios, pelas perguntas do programa. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/survey_children.csv` é o arquivo do inquérito (1.800 crianças amostradas; vacinação conhecida só para os 1.310 respondentes). `data/population_totals.csv` tem as contagens do censo por região e área urbana. A própria população (`data/population_children.csv.gz`, 218.020 crianças) e `data/population_truth.csv` existem **por construção**; um analista real nunca os tem. Colunas do arquivo do inquérito: `child_id`, `stratum` (região), `psu_id` (setor censitário), `urban`, `age_months`, `mother_edu`, `wealth`, `distance_km`, `responded`, `vaccinated`, `n_psu_region`, `psu_size`, `w_design`.

**Métodos.** Pesos, ajuste de não resposta, pós-estratificação, raking, o total de Horvitz-Thompson, linearização de Taylor, jackknife, bootstrap, efeitos de desenho, domínios, regressão ponderada e amostragem repetida são calculados com `pandas` e `numpy`. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 14, `generate_data.py`). Teaching values only; nothing here describes a real immunization program.|Dados sintéticos (semente 14, `generate_data.py`). Valores de ensino; nada aqui descreve um programa de imunização real.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the files and define the one helper: linearized standard error of a weighted ratio|Leia os arquivos e defina o único auxiliar: erro padrão linearizado de uma razão ponderada⟧
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

d = pd.read_csv("data/survey_children.csv")
tot = pd.read_csv("data/population_totals.csv")
truth = pd.read_csv("data/population_truth.csv", index_col=0)
N = int(truth.loc["all", "children"])
T = float(truth.loc["all", "coverage"])

def ratio_se(df, y, x, w):
    # linearized variable z = w (y - ratio) / total of x; totals per PSU; variance within strata (PSUs as ultimate clusters)
    ratio = (w * y).sum() / (w * x).sum()
    z = w * (y - ratio * x) / (w * x).sum()
    tab = pd.DataFrame({"s": df["stratum"].to_numpy(), "p": df["psu_id"].to_numpy(), "z": z.to_numpy()}).groupby(["s", "p"])["z"].sum().reset_index()
    var = 0.0
    n_psu = 0
    for s, g in tab.groupby("s"):
        n_h = len(g)
        var = var + n_h / (n_h - 1) * ((g["z"] - g["z"].mean()) ** 2).sum()
        n_psu = n_psu + n_h
    return ratio, var, n_psu - tab["s"].nunique()

# 2. ⟦Describe the survey|Descreva o inquérito⟧
r = d[d["responded"] == 1].copy()
print("⟦Sampled children, PSUs, responders:|Crianças amostradas, UPAs, respondentes:⟧", len(d), d["psu_id"].nunique(), len(r), "(", round(100 * len(r) / len(d), 1), "%) ; ⟦population children:|crianças na população:⟧", N)
print("⟦True coverage in the population (known by construction):|Cobertura verdadeira na população (conhecida por construção):⟧", round(T, 4), ", ⟦by region:|por região:⟧", truth["coverage"][:5].round(4).to_dict())
''')
C["s2"] = R('''
# 1. ⟦Design weights: sum, range, coefficient of variation, mean by region|Pesos de desenho: soma, faixa, coeficiente de variação, média por região⟧
w = d["w_design"]
print("⟦sum of design weights, population:|soma dos pesos de desenho, população:⟧", round(w.sum()), N, "; ⟦min, max, CV:|mín, máx, CV:⟧", round(w.min(), 1), round(w.max(), 1), round(w.std(ddof=0) / w.mean(), 3))
by = pd.DataFrame({"sampled": d.groupby("stratum").size(), "responders": r.groupby("stratum").size(), "rate": d.groupby("stratum")["responded"].mean().round(3), "pop_children": truth["children"][:5].astype(int).to_numpy(), "mean_weight": d.groupby("stratum")["w_design"].mean().round(1)})
by["sampling_fraction"] = (by["sampled"] / by["pop_children"]).round(5)
print(by)

# 2. ⟦The design weight from the design: (M_h / 24) x (N_hj / 15)|O peso de desenho pelo desenho: (M_h / 24) x (N_hj / 15)⟧
check = (d["n_psu_region"] / 24) * (d["psu_size"] / 15)
print("⟦largest difference to the file's weight:|maior diferença para o peso do arquivo:⟧", round((check - w).abs().max(), 6))
''')
C["s3"] = R('''
# 1. ⟦Response by group among the sampled children|Resposta por grupo entre as crianças amostradas⟧
print("⟦response by education:|resposta por escolaridade:⟧", d.groupby("mother_edu")["responded"].mean().round(3).to_dict(), "; ⟦by urban:|por área urbana:⟧", d.groupby("urban")["responded"].mean().round(3).to_dict())

# 2. ⟦Nonresponse adjustment: weighting classes region x urban|Ajuste de não resposta: classes de ponderação região x urbano⟧
d["w_nr"] = np.nan
cells = []
for key, g in d.groupby(["stratum", "urban"]):
    factor = g["w_design"].sum() / g.loc[g["responded"] == 1, "w_design"].sum()
    d.loc[g.index[g["responded"] == 1], "w_nr"] = g.loc[g["responded"] == 1, "w_design"] * factor
    cells.append([key[0], key[1], len(g), int(g["responded"].sum()), round(g["responded"].mean(), 3), round(factor, 3)])
print(pd.DataFrame(cells, columns=["region", "urban", "sampled", "responders", "rate", "factor"]).to_string(index=False))
r = d[d["responded"] == 1].copy()
print("⟦sum of adjusted weights, sum of design weights of the sample:|soma dos pesos ajustados, soma dos pesos de desenho da amostra:⟧", round(r["w_nr"].sum()), round(d["w_design"].sum()))

# 3. ⟦Post-stratification to the census counts (region x urban)|Pós-estratificação às contagens do censo (região x urbano)⟧
r["w_ps"] = r["w_nr"]
for i in range(len(tot)):
    m = (r["stratum"] == tot.loc[i, "region"]) & (r["urban"] == tot.loc[i, "urban"])
    r.loc[m, "w_ps"] = r.loc[m, "w_nr"] * tot.loc[i, "children"] / r.loc[m, "w_nr"].sum()
ratio_ps = r["w_ps"] / r["w_nr"]
print("⟦post-stratification factors, range:|fatores de pós-estratificação, faixa:⟧", round(ratio_ps.min(), 3), round(ratio_ps.max(), 3), "; ⟦sum of weights:|soma dos pesos:⟧", round(r["w_ps"].sum()), "; ⟦CV, max weight:|CV, peso máximo:⟧", round(r["w_ps"].std(ddof=0) / r["w_ps"].mean(), 3), round(r["w_ps"].max(), 1))

# 4. ⟦Raking to the margins by region and by urban area|Raking às margens por região e por área urbana⟧
w_rake = r["w_nr"].to_numpy().copy()
margin_region = tot.groupby("region")["children"].sum()
margin_urban = tot.groupby("urban")["children"].sum()
for it in range(50):
    for lev in margin_region.index:
        m = (r["stratum"] == lev).to_numpy()
        w_rake[m] = w_rake[m] * margin_region[lev] / w_rake[m].sum()
    for lev in margin_urban.index:
        m = (r["urban"] == lev).to_numpy()
        w_rake[m] = w_rake[m] * margin_urban[lev] / w_rake[m].sum()
r["w_rake"] = w_rake
print("⟦raked weights by region:|pesos com raking por região:⟧", r.groupby("stratum")["w_rake"].sum().round(0).to_dict(), "⟦by urban:|por urbano:⟧", r.groupby("urban")["w_rake"].sum().round(0).to_dict())

# 5. ⟦Estimates of the coverage at each step|Estimativas da cobertura em cada etapa⟧
print("⟦unweighted mean:|média sem pesos:⟧", round(r["vaccinated"].mean(), 4))
for label, col in [("⟦design weights|pesos de desenho⟧", "w_design"), ("⟦+ nonresponse|+ não resposta⟧", "w_nr"), ("⟦+ post-stratification|+ pós-estratificação⟧", "w_ps"), ("raking", "w_rake")]:
    est, var, dfree = ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r[col])
    half = stats.t.ppf(0.975, dfree) * np.sqrt(var)
    print(label, ":", round(est, 4), ", ⟦se|ep⟧", round(np.sqrt(var), 4), ", ⟦interval|intervalo⟧", round(est - half, 4), round(est + half, 4), ", ⟦sum of weights|soma dos pesos⟧", round(r[col].sum()))
''')
C["s4"] = R('''
# 1. ⟦Weighted total of vaccinated children (post-stratified weights)|Total ponderado de crianças vacinadas (pesos pós-estratificados)⟧
total = (r["w_ps"] * r["vaccinated"]).sum()
# the post-stratified weights sum to N, so the total is N times the proportion and its standard error is N times that of the proportion
p_ps, var_p, df_p = ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r["w_ps"])
se_total = N * np.sqrt(var_p)
half_total = stats.t.ppf(0.975, df_p) * se_total
print("⟦total of vaccinated children, se, interval (t, 115 df):|total de crianças vacinadas, ep, intervalo (t, 115 gl):⟧", round(total), round(se_total), round(total - half_total), round(total + half_total), "; ⟦true total (known by construction):|total verdadeiro (conhecido por construção):⟧", round(T * N))

# 2. ⟦The ratio: total of vaccinated divided by the estimated number of children|A razão: total de vacinadas dividido pelo número estimado de crianças⟧
print("⟦estimated number of children:|número estimado de crianças:⟧", round(r["w_ps"].sum()), ", ⟦coverage:|cobertura:⟧", round(total / r["w_ps"].sum(), 4))

# 3. ⟦Pitfall: weights as frequency weights|Armadilha: pesos como pesos de frequência⟧
p_hat = total / r["w_ps"].sum()
print("⟦standard error if the weights were frequencies:|erro padrão se os pesos fossem frequências:⟧", round(np.sqrt(p_hat * (1 - p_hat) / r["w_ps"].sum()), 4), "⟦ against the design-based|contra o baseado no desenho⟧", round(np.sqrt(ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r["w_ps"])[1]), 4))
''')
C["s5"] = R('''
# 1. ⟦Linearized variance, degrees of freedom, interval|Variância linearizada, graus de liberdade, intervalo⟧
est, var, dfree = ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r["w_ps"])
half = stats.t.ppf(0.975, dfree) * np.sqrt(var)
print("⟦coverage, variance, se, degrees of freedom:|cobertura, variância, ep, graus de liberdade:⟧", round(est, 4), round(var, 6), round(np.sqrt(var), 4), dfree, "; ⟦interval:|intervalo:⟧", round(est - half, 4), round(est + half, 4))

# 2. ⟦What a simple random sample formula would give|O que daria a fórmula da amostra aleatória simples⟧
print("⟦se of the unweighted proportion by the simple formula:|ep da proporção sem pesos pela fórmula simples:⟧", round(np.sqrt(r["vaccinated"].mean() * (1 - r["vaccinated"].mean()) / len(r)), 4), "; ⟦design-based / simple:|baseado no desenho / simples:⟧", round(np.sqrt(var) / np.sqrt(r["vaccinated"].mean() * (1 - r["vaccinated"].mean()) / len(r)), 3))
''')
C["s6"] = R('''
# 1. ⟦One function that repeats the whole weighting (nonresponse adjustment and post-stratification) and returns the weighted mean|Uma função que repete toda a ponderação (ajuste de não resposta e pós-estratificação) e devolve a média ponderada⟧
def full_estimate(dd):
    dd = dd.copy()
    dd["w_a"] = np.nan
    for key, g in dd.groupby(["stratum", "urban"]):
        factor = g["w_design"].sum() / g.loc[g["responded"] == 1, "w_design"].sum()
        dd.loc[g.index[g["responded"] == 1], "w_a"] = g.loc[g["responded"] == 1, "w_design"] * factor
    rr = dd[dd["responded"] == 1].copy()
    rr["w_b"] = rr["w_a"]
    # ⟦a region with no responders in one of its cells: the cells are combined and the weights go to the region total|uma região sem respondentes em uma de suas células: as células são combinadas e os pesos vão ao total da região⟧
    for reg, tr in tot.groupby("region"):
        cells = [((rr["stratum"] == t.region) & (rr["urban"] == t.urban), t.children) for _, t in tr.iterrows()]
        if all(m.any() for m, _ in cells):
            for m, n in cells: rr.loc[m, "w_b"] = rr.loc[m, "w_a"] * n / rr.loc[m, "w_a"].sum()
        else:
            m = rr["stratum"] == reg; rr.loc[m, "w_b"] = rr.loc[m, "w_a"] * tr.children.sum() / rr.loc[m, "w_a"].sum()
    return (rr["w_b"] * rr["vaccinated"]).sum() / rr["w_b"].sum()

# 2. ⟦Delete-one-PSU jackknife (JKn): 120 replicates|Jackknife com exclusão de uma UPA (JKn): 120 réplicas⟧
est0 = full_estimate(d)
var_jk = 0.0
for s, gs in d.groupby("stratum"):
    psus = gs["psu_id"].unique()
    n_h = len(psus)
    for p in psus:
        dd = d[~((d["stratum"] == s) & (d["psu_id"] == p))].copy()
        m = dd["stratum"] == s
        dd.loc[m, "w_design"] = dd.loc[m, "w_design"] * n_h / (n_h - 1)
        var_jk = var_jk + (n_h - 1) / n_h * (full_estimate(dd) - est0) ** 2
print("⟦estimate, jackknife se:|estimativa, ep do jackknife:⟧", round(est0, 4), round(np.sqrt(var_jk), 4))

# 3. ⟦Rescaled bootstrap: n_h - 1 PSUs drawn with replacement in each stratum, 500 replicates|Bootstrap reescalonado: n_h - 1 UPAs sorteadas com reposição em cada estrato, 500 réplicas⟧
rng = np.random.default_rng(5)
psu_by = {}
for s, g in d.groupby("stratum"):
    psu_by[s] = g["psu_id"].unique()
boot = []
for b in range(500):
    parts = []
    for s, psus in psu_by.items():
        n_h = len(psus)
        pick = rng.choice(psus, n_h - 1, replace=True)
        counts = pd.Series(pick).value_counts()
        gs = d[d["stratum"] == s].copy()
        f = (n_h / (n_h - 1)) * gs["psu_id"].map(counts).fillna(0).to_numpy()
        gs["w_design"] = gs["w_design"] * f
        parts.append(gs[f > 0])
    boot.append(full_estimate(pd.concat(parts)))
print("⟦bootstrap: mean, se:|bootstrap: média, ep:⟧", round(np.mean(boot), 4), round(np.std(boot, ddof=1), 4))
''')
C["s7"] = R('''
# 1. ⟦Design effect and effective sample size|Efeito de desenho e tamanho efetivo da amostra⟧
p = r["vaccinated"].mean()
est, var, dfree = ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r["w_ps"])
var_srs = est * (1 - est) / len(r)
print("⟦design variance, simple random sample variance, DEFF, effective n:|variância do desenho, variância da amostra aleatória simples, DEFF, n efetivo:⟧", round(var, 6), round(var_srs, 6), round(var / var_srs, 3), round(len(r) / (var / var_srs)))

# 2. ⟦Kish effect of the weights|Efeito de Kish dos pesos⟧
kish = len(r) * (r["w_ps"] ** 2).sum() / r["w_ps"].sum() ** 2
print("⟦Kish 1 + CV^2:|Kish 1 + CV^2:⟧", round(kish, 3))

# 3. ⟦Intraclass correlation (analysis of variance estimator) and the cluster design effect|Correlação intraclasse (estimador da análise de variância) e efeito de desenho do conglomerado⟧
g = r.groupby("psu_id")["vaccinated"]
n_j = g.size().to_numpy()
J = len(n_j)
ybar = r["vaccinated"].mean()
ssb = (n_j * (g.mean().to_numpy() - ybar) ** 2).sum()
ssw = ((r["vaccinated"] - g.transform("mean")) ** 2).sum()
msb = ssb / (J - 1)
msw = ssw / (len(r) - J)
n0 = (len(r) - (n_j ** 2).sum() / len(r)) / (J - 1)
icc = (msb - msw) / (msb + (n0 - 1) * msw)
print("⟦ICC, n0, 1 + (n0 - 1) ICC:|ICC, n0, 1 + (n0 - 1) ICC:⟧", round(icc, 4), round(n0, 2), round(1 + (n0 - 1) * icc, 3))
''')
C["s8"] = R('''
# 1. ⟦Domain estimates by region, mother's education and wealth (ratio with the domain indicator, whole design)|Estimativas de domínios por região, escolaridade da mãe e riqueza (razão com o indicador do domínio, desenho inteiro)⟧
for var_name in ["stratum", "mother_edu", "wealth"]:
    print(var_name)
    for lev in sorted(r[var_name].unique()):
        ind = (r[var_name] == lev).astype(float)
        e, v, df_ = ratio_se(r, r["vaccinated"] * ind, ind, r["w_ps"])
        extra = ""
        if var_name == "stratum":
            extra = "⟦ ; population value:| ; valor populacional:⟧ " + str(round(truth.loc[str(lev), "coverage"], 3))
        print("  ", lev, ": n", int(ind.sum()), ", ⟦estimate|estimativa⟧", round(e, 3), ", ⟦se|ep⟧", round(np.sqrt(v), 3), extra)

# 2. ⟦A small domain: whole design against the subset against the simple formula|Um domínio pequeno: desenho inteiro contra subconjunto contra fórmula simples⟧
ind = ((r["stratum"] == 5) & (r["urban"] == 0) & (r["mother_edu"] >= 3)).astype(float)
e, v, df_ = ratio_se(r, r["vaccinated"] * ind, ind, r["w_ps"])
sub = r[ind == 1]
e2, v2, df2 = ratio_se(sub, sub["vaccinated"], pd.Series(1.0, index=sub.index), sub["w_ps"])
print("⟦domain n, PSUs; whole design se; subset se; simple formula se:|domínio n, UPAs; ep do desenho inteiro; ep do subconjunto; ep da fórmula simples:⟧", len(sub), sub["psu_id"].nunique(), round(e, 3), round(np.sqrt(v), 3), round(np.sqrt(v2), 3), round(np.sqrt(e * (1 - e) / len(sub)), 3))
''')
C["s9"] = R('''
# 1. ⟦Weighted and unweighted logistic regression|Regressão logística ponderada e sem pesos⟧
form = "vaccinated ~ mother_edu + wealth + distance_km + urban"
fit_u = smf.logit(form, r).fit(disp=0)
fit_w = smf.glm(form, r, family=sm.families.Binomial(), freq_weights=r["w_ps"]).fit()

# 2. ⟦Design-based (sandwich) variance for both fits: scores summed by PSU, variance within strata; unit weights for the unweighted fit|Variância baseada no desenho (sanduíche) nos dois ajustes: escores somados por UPA, variância dentro dos estratos; pesos unitários no ajuste sem pesos⟧
X = fit_w.model.exog
pop = pd.read_csv("data/population_coefs.csv", index_col=0)["coef"]
ses = {}
for label, fit, wts in [("weighted", fit_w, r["w_ps"].to_numpy()), ("unweighted", fit_u, np.ones(len(r)))]:
    mu = np.asarray(fit.predict())
    scores = pd.DataFrame((wts * (r["vaccinated"].to_numpy() - mu))[:, None] * X)
    scores["s"] = r["stratum"].to_numpy()
    scores["p"] = r["psu_id"].to_numpy()
    by_psu = scores.groupby(["s", "p"]).sum().reset_index()
    meat = np.zeros((X.shape[1], X.shape[1]))
    for s, g in by_psu.groupby("s"):
        a = g.iloc[:, 2:].to_numpy()
        n_h = len(g)
        a = a - a.mean(axis=0)
        meat = meat + n_h / (n_h - 1) * a.T @ a
    bread = np.linalg.inv((X * (wts * mu * (1 - mu))[:, None]).T @ X)
    ses[label] = np.sqrt(np.diag(bread @ meat @ bread))
V = np.diag(ses["weighted"] ** 2)
print("%-12s %9s %9s %9s %10s %10s %10s" % ("term", "weighted", "se_design", "se_freq", "unweighted", "se_design", "population"))
for i, name in enumerate(fit_w.params.index):
    print("%-12s %9.3f %9.3f %9.3f %10.3f %10.3f %10.3f" % (name, fit_w.params.iloc[i], ses["weighted"][i], fit_w.bse.iloc[i], fit_u.params.iloc[i], ses["unweighted"][i], pop[name]))
i = list(fit_w.params.index).index("mother_edu")
print("⟦odds ratio per level of education, interval:|razão de chances por nível de escolaridade, intervalo:⟧", round(np.exp(fit_w.params.iloc[i]), 2), round(np.exp(fit_w.params.iloc[i] - 1.96 * ses["weighted"][i]), 2), round(np.exp(fit_w.params.iloc[i] + 1.96 * ses["weighted"][i]), 2))

# 3. ⟦Adding the region|Acrescentando a região⟧
fit_u2 = smf.logit(form + " + C(stratum)", r).fit(disp=0)
fit_w2 = smf.glm(form + " + C(stratum)", r, family=sm.families.Binomial(), freq_weights=r["w_ps"]).fit()
print("⟦education coefficient with region, weighted and unweighted:|coeficiente da escolaridade com região, ponderado e sem pesos:⟧", round(fit_w2.params["mother_edu"], 3), round(fit_u2.params["mother_edu"], 3))
''')
C["s10"] = R('''
# 1. ⟦Repeated surveys from the population (200 here; the book used 500): same design, same response model|Inquéritos repetidos da população (200 aqui; o livro usou 500): mesmo desenho, mesmo modelo de resposta⟧
popu = pd.read_csv("data/population_children.csv.gz")
psu_tab = popu.groupby("psu").agg(region=("region", "first"), size=("vaccinated", "size")).reset_index()
rows_of = popu.groupby("psu").indices
n_psu_region = psu_tab.groupby("region").size()
rng = np.random.default_rng(15)
est_sim = {"unw": [], "design": [], "ps": []}
hit = {"unw": 0, "design": 0, "ps": 0}
n_sim = 200
for b in range(n_sim):
    parts = []
    for h in range(1, 6):
        chosen = rng.choice(psu_tab.loc[psu_tab["region"] == h, "psu"].to_numpy(), 24, replace=False)
        for p in chosen:
            take = rng.choice(rows_of[p], 15, replace=False)
            s = popu.iloc[take].copy()
            s["n_psu_region"] = n_psu_region[h]
            s["psu_size"] = len(rows_of[p])
            parts.append(s)
    sm_ = pd.concat(parts, ignore_index=True)
    sm_["w_design"] = (sm_["n_psu_region"] / 24) * (sm_["psu_size"] / 15)
    pr = 1 / (1 + np.exp(-(1.35 + 0.15 * (sm_["region"] - 3) - 0.55 * sm_["urban"] + 0.30 * (sm_["mother_edu"] - 2.5))))
    sm_["responded"] = (rng.random(len(sm_)) < pr).astype(int)
    sm_ = sm_.rename(columns={"psu": "psu_id"})
    sm_["stratum"] = sm_["region"]
    rr_ = sm_[sm_["responded"] == 1].copy()
    # unweighted mean with the simple-random-sample interval
    e1 = rr_["vaccinated"].mean()
    est_sim["unw"].append(e1)
    hit["unw"] = hit["unw"] + (abs(e1 - T) <= 1.96 * np.sqrt(e1 * (1 - e1) / len(rr_)))
    # design weights, linearization
    e2, v2, f2 = ratio_se(rr_, rr_["vaccinated"], pd.Series(1.0, index=rr_.index), rr_["w_design"])
    est_sim["design"].append(e2)
    hit["design"] = hit["design"] + (abs(e2 - T) <= 1.96 * np.sqrt(v2))
    # nonresponse adjustment and post-stratification
    sm_["w_a"] = np.nan
    for key, g in sm_.groupby(["stratum", "urban"]):
        factor = g["w_design"].sum() / g.loc[g["responded"] == 1, "w_design"].sum()
        sm_.loc[g.index[g["responded"] == 1], "w_a"] = g.loc[g["responded"] == 1, "w_design"] * factor
    rr_ = sm_[sm_["responded"] == 1].copy()
    rr_["w_b"] = rr_["w_a"]
    # ⟦a region with no responders in one of its cells: the cells are combined and the weights go to the region total|uma região sem respondentes em uma de suas células: as células são combinadas e os pesos vão ao total da região⟧
    for reg, tr in tot.groupby("region"):
        cells = [((rr_["stratum"] == t.region) & (rr_["urban"] == t.urban), t.children) for _, t in tr.iterrows()]
        if all(m.any() for m, _ in cells):
            for m, n in cells: rr_.loc[m, "w_b"] = rr_.loc[m, "w_a"] * n / rr_.loc[m, "w_a"].sum()
        else:
            m = rr_["stratum"] == reg; rr_.loc[m, "w_b"] = rr_.loc[m, "w_a"] * tr.children.sum() / rr_.loc[m, "w_a"].sum()
    e3, v3, f3 = ratio_se(rr_, rr_["vaccinated"], pd.Series(1.0, index=rr_.index), rr_["w_b"])
    est_sim["ps"].append(e3)
    hit["ps"] = hit["ps"] + (abs(e3 - T) <= 1.96 * np.sqrt(v3))
for k, label in [("unw", "⟦unweighted, simple interval|sem pesos, intervalo simples⟧"), ("design", "⟦design weights|pesos de desenho⟧"), ("ps", "⟦nonresponse + post-stratification|não resposta + pós-estratificação⟧")]:
    x = np.array(est_sim[k])
    print(label, ": ⟦mean|média⟧", round(x.mean(), 4), ", ⟦bias|viés⟧", round(x.mean() - T, 4), ", ⟦sd|dp⟧", round(x.std(ddof=1), 4), ", ⟦coverage|cobertura⟧", round(hit[k] / n_sim, 3))
''')
C["s11"] = R('''
# 1. ⟦The summary of the report|O resumo do relatório⟧
est, var, dfree = ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r["w_ps"])
half = stats.t.ppf(0.975, dfree) * np.sqrt(var)
print("⟦coverage, interval:|cobertura, intervalo:⟧", round(100 * est, 1), round(100 * (est - half), 1), round(100 * (est + half), 1), "; DEFF", round(var / (est * (1 - est) / len(r)), 2), "; ⟦effective n:|n efetivo:⟧", round(len(r) / (var / (est * (1 - est) / len(r)))))
print("⟦population value (known by construction):|valor populacional (conhecido por construção):⟧", round(100 * T, 1), "⟦ (not a validation of the method for real data)| (não é validação do método para dados reais)⟧")
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Responders and sampling fractions by region", "Respondentes e frações de amostragem por região", '''
# 1. ⟦Table by region (cell of Section 14.2)|Tabela por região (célula da Seção 14.2)⟧
print(by)
''')
ex(2, "Weights sum and distribution", "Soma e distribuição dos pesos", '''
# 1. ⟦Sum, minimum, maximum, CV of the design weights|Soma, mínimo, máximo, CV dos pesos de desenho⟧
print(round(d["w_design"].sum()), round(d["w_design"].min(), 1), round(d["w_design"].max(), 1), round(d["w_design"].std(ddof=0) / d["w_design"].mean(), 3))
''')
ex(3, "Unweighted and design-weighted means", "Médias sem pesos e com pesos de desenho", '''
# 1. ⟦Unweighted and design-weighted coverage|Cobertura sem pesos e com pesos de desenho⟧
print(round(r["vaccinated"].mean(), 4), round((r["w_design"] * r["vaccinated"]).sum() / r["w_design"].sum(), 4))
''')
ex(4, "Nonresponse adjustment", "Ajuste de não resposta", '''
# 1. ⟦Factors and the sum of the adjusted weights (cell of Section 14.3)|Fatores e soma dos pesos ajustados (célula da Seção 14.3)⟧
print(round((r["w_nr"] / r["w_design"]).min(), 3), round((r["w_nr"] / r["w_design"]).max(), 3), round(r["w_nr"].sum()), round(d["w_design"].sum()))
''')
ex(5, "Post-stratification", "Pós-estratificação", '''
# 1. ⟦Factors and the weighted mean|Fatores e média ponderada⟧
print(round(ratio_ps.min(), 3), round(ratio_ps.max(), 3), round((r["w_ps"] * r["vaccinated"]).sum() / r["w_ps"].sum(), 4))
''')
ex(6, "Raking", "Raking", '''
# 1. ⟦Raked weighted mean against post-stratified|Média ponderada com raking contra pós-estratificada⟧
print(round((r["w_rake"] * r["vaccinated"]).sum() / r["w_rake"].sum(), 4), round((r["w_ps"] * r["vaccinated"]).sum() / r["w_ps"].sum(), 4))
''')
ex(7, "Total of vaccinated children", "Total de crianças vacinadas", '''
# 1. ⟦Total and its standard error (cell of Section 14.4)|Total e seu erro padrão (célula da Seção 14.4)⟧
print(round(total), round(se_total), round(total - half_total), round(total + half_total))
''')
ex(8, "Linearized variance of the coverage", "Variância linearizada da cobertura", '''
# 1. ⟦Estimate, variance, degrees of freedom, interval (cell of Section 14.5)|Estimativa, variância, graus de liberdade, intervalo (célula da Seção 14.5)⟧
est, var, dfree = ratio_se(r, r["vaccinated"], pd.Series(1.0, index=r.index), r["w_ps"])
print(round(est, 4), round(var, 6), dfree, round(est - stats.t.ppf(0.975, dfree) * np.sqrt(var), 4), round(est + stats.t.ppf(0.975, dfree) * np.sqrt(var), 4))
''')
ex(9, "Design effect", "Efeito de desenho", '''
# 1. ⟦DEFF and effective sample size|DEFF e tamanho efetivo da amostra⟧
print(round(var / var_srs, 3), round(len(r) / (var / var_srs)))
''')
ex(10, "Kish effect and intraclass correlation", "Efeito de Kish e correlação intraclasse", '''
# 1. ⟦Kish, ICC and cluster design effect (cell of Section 14.7)|Kish, ICC e efeito de desenho do conglomerado (célula da Seção 14.7)⟧
print(round(kish, 3), round(icc, 4), round(1 + (n0 - 1) * icc, 3))
''')
ex(11, "Jackknife", "Jackknife", '''
# 1. ⟦Jackknife standard error (cell of Section 14.6)|Erro padrão do jackknife (célula da Seção 14.6)⟧
print(round(np.sqrt(var_jk), 4))
''')
ex(12, "Bootstrap", "Bootstrap", '''
# 1. ⟦Bootstrap standard error|Erro padrão do bootstrap⟧
print(round(np.std(boot, ddof=1), 4), round(np.mean(boot), 4))
''')
ex(13, "Domains by region and mother's education", "Domínios por região e escolaridade da mãe", '''
# 1. ⟦Estimates of the region domains (cell of Section 14.8)|Estimativas dos domínios de região (célula da Seção 14.8)⟧
for lev in range(1, 6):
    ind = (r["stratum"] == lev).astype(float)
    e, v, df_ = ratio_se(r, r["vaccinated"] * ind, ind, r["w_ps"])
    print(lev, round(e, 3), round(np.sqrt(v), 3), round(truth.loc[str(lev), "coverage"], 3))

# 2. ⟦Estimates of the education domains (whole design)|Estimativas dos domínios de escolaridade (desenho inteiro)⟧
for lev in range(1, 5):
    ind = (r["mother_edu"] == lev).astype(float)
    e, v, df_ = ratio_se(r, r["vaccinated"] * ind, ind, r["w_ps"])
    print(lev, round(e, 3), round(np.sqrt(v), 3))
''')
ex(14, "A small domain", "Um domínio pequeno", '''
# 1. ⟦Whole design, subset and simple formula (cell of Section 14.8)|Desenho inteiro, subconjunto e fórmula simples (célula da Seção 14.8)⟧
ind = ((r["stratum"] == 5) & (r["urban"] == 0) & (r["mother_edu"] >= 3)).astype(float)
e, v, df_ = ratio_se(r, r["vaccinated"] * ind, ind, r["w_ps"])
sub = r[ind == 1]
e2, v2, df2 = ratio_se(sub, sub["vaccinated"], pd.Series(1.0, index=sub.index), sub["w_ps"])
print(len(sub), sub["psu_id"].nunique(), round(e, 3), round(np.sqrt(v), 3), round(np.sqrt(v2), 3))
''')
ex(15, "Weighted logistic regression", "Regressão logística ponderada", '''
# 1. ⟦Weighted, design standard error, unweighted and population coefficients (cell of Section 14.9)|Coeficientes ponderados, erro padrão do desenho, sem pesos e populacionais (célula da Seção 14.9)⟧
for i, name in enumerate(fit_w.params.index):
    print(name, round(fit_w.params.iloc[i], 3), round(ses["weighted"][i], 3), round(fit_u.params.iloc[i], 3), round(ses["unweighted"][i], 3), round(pop[name], 3))
''')
ex(16, "Repeated surveys", "Inquéritos repetidos", '''
# 1. ⟦Bias and coverage of the weighted estimator (cell of Section 14.10)|Viés e cobertura do estimador ponderado (célula da Seção 14.10)⟧
x = np.array(est_sim["ps"])
print(round(x.mean() - T, 4), round(hit["ps"] / n_sim, 3))
''')

SECTIONS = [
    ("14.1", "Introduction", "Introdução", "The program asks the following questions; the data are read below.", "O programa faz as seguintes perguntas; os dados são lidos abaixo.", "load"),
    ("14.2", "Why a survey is not a simple random sample", "Por que um inquérito não é uma amostra aleatória simples", "What does each sampled child represent?", "O que cada criança amostrada representa?", "s2"),
    ("14.3", "Weights: design, nonresponse, calibration", "Pesos: desenho, não resposta, calibração", "How are the weights corrected for nonresponse?", "Como os pesos são corrigidos para a não resposta?", "s3"),
    ("14.4", "Estimating a total, a proportion, and a ratio", "Estimar um total, uma proporção e uma razão", "How are the coverage and the number of vaccinated children estimated?", "Como se estimam a cobertura e o número de crianças vacinadas?", "s4"),
    ("14.5", "Variance by Taylor linearization", "Variância por linearização de Taylor", "How is the uncertainty computed?", "Como se calcula a incerteza?", "s5"),
    ("14.6", "Replicate weights", "Pesos replicados", "Is there a way that works for any estimator?", "Há um modo que sirva para qualquer estimador?", "s6"),
    ("14.7", "The design effect and the effective sample size", "O efeito de desenho e o tamanho efetivo da amostra", "How much did the design cost in precision?", "Quanto o desenho custou em precisão?", "s7"),
    ("14.8", "Subpopulations (domains)", "Subpopulações (domínios)", "What can be said about a region or a group of children?", "O que se pode dizer de uma região ou de um grupo de crianças?", "s8"),
    ("14.9", "Regression with survey data", "Regressão com dados de inquérito", "Should the weights be used in a regression?", "Os pesos devem ser usados em uma regressão?", "s9"),
    ("14.10", "Repeated surveys: bias and coverage", "Inquéritos repetidos: viés e cobertura", "How do the methods perform over many surveys?", "Como os métodos se comportam em muitos inquéritos?", "s10"),
    ("14.11", "Reporting a survey analysis and what the program can conclude", "Relatar uma análise de inquérito e o que o programa pode concluir", "What must the report state?", "O que o relatório deve informar?", "s11"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch14" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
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
