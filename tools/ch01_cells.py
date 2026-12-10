"""All code cells of the Chapter 1 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments,
output as plain sentences. Beginner-friendly Python: print with commas, round(), no f-strings, no helper functions."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 1 · Bayesian Inference: Prior, Likelihood, and Posterior: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, a reduced-dose anticoagulant protocol and the hospital's pharmacy and therapeutics committee, through the committee's eight questions. **Part B** gives the code and the written solution of each chapter exercise.

## Part A. The case

**Data.** `data/anticoag.csv`: 480 rows, one per patient, and five columns: `patient_id`, `period` (earlier = the register of the hospital that adopted the protocol first, new = the committee's hospital; the reduced-dose protocol is the same), `age`, `bleed` (1 = major bleed in the six months, 0 = none) and `months` (months at risk: the time to the first bleed, or 6).
""".replace("Chapter 1 · Bayesian Inference: Prior, Likelihood, and Posterior: companion notebook", "Chapter 1 · Bayesian Inference: Prior, Likelihood, and Posterior: companion notebook")) if LANG == "en" else R("""
# Capítulo 1 · Inferência Bayesiana: Priori, Verossimilhança e Posteriori: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, um protocolo de anticoagulante em dose reduzida e a comissão de farmácia e terapêutica do hospital, pelas oito perguntas do comitê. A **Parte B** traz o código e a solução escrita de cada exercício do capítulo.

## Parte A. O caso

**Dados.** `data/anticoag.csv`: 480 linhas, uma por paciente, e cinco colunas: `patient_id`, `period` (earlier = o registro do hospital que adotou o protocolo primeiro, new = o hospital da comissão; o protocolo de dose reduzida é o mesmo), `age`, `bleed` (1 = sangramento maior nos seis meses, 0 = nenhum) e `months` (meses em risco: o tempo até o primeiro sangramento, ou 6).
""")

FOOT = R("---\n*⟦Synthetic data (seed 2, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any anticoagulant.|Dados sintéticos (semente 2, `generate_data.py`). Valores apenas didáticos; nada aqui é avaliação clínica de qualquer anticoagulante.⟧*")


def S(title_en, title_pt, q_en, q_pt):
    return ("md", R("### %s\n\n*%s*" % ("⟦" + title_en + "|" + title_pt + "⟧", "⟦" + q_en + "|" + q_pt + "⟧")))


C = {}

C["load"] = R('''
# 1. ⟦Read the anticoagulant file: one row is one patient|Leia o arquivo do anticoagulante: uma linha é um paciente⟧
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

df = pd.read_csv("data/anticoag.csv")
new = df[df["period"] == "new"]
register = df[df["period"] == "earlier"]

# 2. ⟦Count rows, columns, patients and major bleeds in each hospital|Conte linhas, colunas, pacientes e sangramentos maiores em cada hospital⟧
print("⟦The file has|O arquivo tem⟧", df.shape[0], "⟦rows (one per patient) and|linhas (uma por paciente) e⟧", df.shape[1], "⟦columns.|colunas.⟧")
print("⟦Committee's hospital:|Hospital da comissão:⟧", len(new), "⟦patients,|pacientes,⟧", new["bleed"].sum(), "⟦major bleeds,|sangramentos maiores,⟧", round(100 * new["bleed"].mean(), 1), "%")
print("⟦Register (other hospital, same protocol):|Registro (outro hospital, mesmo protocolo):⟧", len(register), "⟦patients,|pacientes,⟧", register["bleed"].sum(), "⟦major bleeds,|sangramentos maiores,⟧", round(100 * register["bleed"].mean(), 1), "%")
df.head()                                      # ⟦The first five rows|As cinco primeiras linhas⟧
''')

C["s2"] = R('''
# 1. ⟦The data of the committee's hospital: k bleeds in n patients|Os dados do hospital da comissão: k sangramentos em n pacientes⟧
k = int(new["bleed"].sum())
n = len(new)
print("⟦Observed share:|Fração observada:⟧", k, "/", n, "=", round(100 * k / n, 1), "%")

# 2. ⟦With a flat prior Beta(1, 1) the posterior is Beta(1 + k, 1 + n - k)|Com priori plana Beta(1; 1) a posteriori é Beta(1 + k, 1 + n - k)⟧
posterior = stats.beta(1 + k, 1 + n - k)

# 3. ⟦The probability that the risk exceeds the 5% limit is the area of the posterior above 0.05|A probabilidade de o risco superar o limite de 5% é a área da posteriori acima de 0,05⟧
print("⟦Probability that the risk exceeds 5%:|Probabilidade de o risco superar 5%:⟧", round(posterior.sf(0.05), 2))

# 4. ⟦The frequentist reading: 40 repeated studies of 80 patients with a true risk fixed at 6% (a value chosen for illustration)|A leitura frequentista: 40 estudos repetidos de 80 pacientes com risco verdadeiro fixado em 6% (valor escolhido para ilustrar)⟧
from statsmodels.stats.proportion import proportion_confint
true_risk = 0.06
rng = np.random.default_rng(20261209)
counts = rng.binomial(n, true_risk, 40)
low, high = proportion_confint(counts, n, method="wilson")
print("⟦Intervals that contain the true risk:|Intervalos que contêm o risco verdadeiro:⟧", int(((low <= true_risk) & (true_risk <= high)).sum()), "⟦of 40|de 40⟧")

# 5. ⟦The long-run share of such intervals that contain the true risk, computed exactly over all possible counts|A fração de longo prazo desses intervalos que contêm o risco verdadeiro, calculada de forma exata sobre todas as contagens possíveis⟧
all_counts = np.arange(n + 1)
lo_all, hi_all = proportion_confint(all_counts, n, method="wilson")
covers = (lo_all <= true_risk) & (true_risk <= hi_all)
print("⟦Exact long-run coverage of the 95% Wilson interval:|Cobertura exata de longo prazo do intervalo de Wilson de 95%:⟧", round(stats.binom(n, true_risk).pmf(all_counts)[covers].sum(), 3))
''')

C["s3"] = R('''
# 1. ⟦Three candidate values for the risk, each with prior probability 1/3|Três valores candidatos para o risco, cada um com probabilidade a priori 1/3⟧
candidates = np.array([0.04, 0.06, 0.08])
prior = np.array([1, 1, 1]) / 3

# 2. ⟦Likelihood of 6 bleeds in 80 patients under each value (binomial probability)|Verossimilhança de 6 sangramentos em 80 pacientes sob cada valor (probabilidade binomial)⟧
likelihood = stats.binom.pmf(6, 80, candidates)

# 3. ⟦Prior times likelihood, the total, and the posterior|Priori vezes verossimilhança, o total e a posteriori⟧
product = prior * likelihood
total = product.sum()
posterior = product / total
for i in range(3):
    print("⟦Risk|Risco⟧", candidates[i], ":", "⟦prior|priori⟧", round(prior[i], 3), ", ⟦likelihood|verossimilhança⟧", round(likelihood[i], 3), ", ⟦prior x likelihood|priori x verossimilhança⟧", round(product[i], 4), ", ⟦posterior|posteriori⟧", round(posterior[i], 3))
print("⟦Total of prior x likelihood:|Total de priori x verossimilhança:⟧", round(total, 4))
''')

C["s4"] = R('''
# 1. ⟦Flat prior Beta(1, 1) and the data: 6 bleeds and 74 non-bleeds|Priori plana Beta(1; 1) e os dados: 6 sangramentos e 74 não sangramentos⟧
a = 1 + 6
b = 1 + 74
posterior = stats.beta(a, b)
print("⟦Posterior: Beta(|Posteriori: Beta(⟧", a, ",", b, ")")
print("⟦Mean:|Média:⟧", round(posterior.mean(), 3), "⟦; standard deviation:|; desvio padrão:⟧", round(posterior.std(), 3))

# 2. ⟦The probability that the risk exceeds 5%|A probabilidade de o risco superar 5%⟧
print("⟦Probability that the risk exceeds 5%:|Probabilidade de o risco superar 5%:⟧", round(posterior.sf(0.05), 2))

# 3. ⟦The strength of a prior is a + b, read as patients|A força de uma priori é a + b, lida como pacientes⟧
print("⟦Strength of the flat prior:|Força da priori plana:⟧", 1 + 1, "; ⟦of the register in full:|do registro por inteiro:⟧", 17 + 385)
''')

C["s5"] = R('''
# 1. ⟦The register as a prior: 16 bleeds and 384 non-bleeds added to a flat prior|O registro como priori: 16 sangramentos e 384 não sangramentos somados a uma priori plana⟧
prior_a = 1 + 16
prior_b = 1 + 384
print("⟦Register prior: Beta(|Priori do registro: Beta(⟧", prior_a, ",", prior_b, "), ⟦mean|média⟧", round(prior_a / (prior_a + prior_b), 3))

# 2. ⟦Update with the 80 patients of the committee's hospital: 6 bleeds and 74 non-bleeds|Atualize com os 80 pacientes do hospital da comissão: 6 sangramentos e 74 não sangramentos⟧
posterior = stats.beta(prior_a + 6, prior_b + 74)
print("⟦Posterior: Beta(|Posteriori: Beta(⟧", prior_a + 6, ",", prior_b + 74, "), ⟦mean|média⟧", round(posterior.mean(), 3))
print("⟦95% range:|Faixa de 95%:⟧", round(posterior.ppf(0.025), 3), "⟦to|a⟧", round(posterior.ppf(0.975), 3))
print("⟦Probability that the risk exceeds 5%:|Probabilidade de o risco superar 5%:⟧", round(posterior.sf(0.05), 2))

# 3. ⟦The register counted as worth 40 patients (a tenth of its size)|O registro contado como o equivalente a 40 pacientes (um décimo de seu tamanho)⟧
weight = 40
a40 = 1 + 0.04 * weight
b40 = 1 + 0.96 * weight
posterior40 = stats.beta(a40 + 6, b40 + 74)
print("⟦Prior Beta(|Priori Beta(⟧", round(a40, 1), ",", round(b40, 1), "), ⟦probability above 5%:|probabilidade acima de 5%:⟧", round(posterior40.sf(0.05), 2))
''')

C["s6"] = R('''
# 1. ⟦The register is weighted from 0 patients' worth (flat prior) to 400 (in full)|O registro é ponderado de 0 paciente (priori plana) a 400 (por inteiro)⟧
print("⟦weight|peso⟧", "|", "⟦mean|média⟧", "|", "P(⟦risk|risco⟧ > 5%)", "|", "⟦95% credible interval|intervalo de credibilidade de 95%⟧")
for weight in [0, 10, 50, 100, 200, 400]:
    a = 1 + 0.04 * weight
    b = 1 + 0.96 * weight
    posterior = stats.beta(a + 6, b + 74)
    print(weight, "|", round(posterior.mean(), 3), "|", round(posterior.sf(0.05), 2), "|", round(posterior.ppf(0.025), 3), "⟦to|a⟧", round(posterior.ppf(0.975), 3))

# 2. ⟦The weight at which the probability crosses one half|O peso em que a probabilidade cruza um meio⟧
crossing = brentq(lambda w: stats.beta(1 + 0.04 * w + 6, 1 + 0.96 * w + 74).sf(0.05) - 0.5, 1, 400)
print("⟦The probability is 0.5 at a weight of|A probabilidade é 0,5 com um peso de⟧", round(crossing, 1), "⟦patients' worth|pacientes⟧")
''')

C["s7"] = R('''
# 1. ⟦Suppose the observed share stays at 7.5% as the number of patients grows|Suponha que a fração observada fique em 7,5% à medida que o número de pacientes cresce⟧
print("⟦patients|pacientes⟧", "|", "⟦prior|priori⟧", "|", "⟦mean|média⟧", "|", "P(⟦risk|risco⟧ > 5%)")
for patients in [80, 200, 800, 3200]:
    bleeds = round(0.075 * patients)
    flat = stats.beta(1 + bleeds, 1 + patients - bleeds)
    full = stats.beta(17 + bleeds, 385 + patients - bleeds)
    print(patients, "| ⟦flat|plana⟧ |", round(flat.mean(), 3), "|", round(flat.sf(0.05), 3))
    print(patients, "| ⟦register in full|registro por inteiro⟧ |", round(full.mean(), 3), "|", round(full.sf(0.05), 3))

# 2. ⟦With 800 patients the flat-prior credible interval and the Wilson confidence interval agree|Com 800 pacientes o intervalo de credibilidade da priori plana e o intervalo de confiança de Wilson concordam⟧
from statsmodels.stats.proportion import proportion_confint
flat800 = stats.beta(1 + 60, 1 + 740)
wilson800 = proportion_confint(60, 800, method="wilson")
print("⟦Credible interval:|Intervalo de credibilidade:⟧", round(flat800.ppf(0.025), 3), "⟦to|a⟧", round(flat800.ppf(0.975), 3))
print("⟦Wilson interval:|Intervalo de Wilson:⟧", round(wilson800[0], 3), "⟦to|a⟧", round(wilson800[1], 3))
''')

C["s8"] = R('''
# 1. ⟦Credible intervals for the risk: flat prior and the register in full|Intervalos de credibilidade para o risco: priori plana e registro por inteiro⟧
flat = stats.beta(1 + 6, 1 + 74)
full = stats.beta(17 + 6, 385 + 74)
print("⟦Flat prior:|Priori plana:⟧", round(flat.ppf(0.025), 3), "⟦to|a⟧", round(flat.ppf(0.975), 3))
print("⟦Register in full:|Registro por inteiro:⟧", round(full.ppf(0.025), 3), "⟦to|a⟧", round(full.ppf(0.975), 3))

# 2. ⟦Confidence intervals for the same 6 of 80: Wilson and exact Clopper-Pearson|Intervalos de confiança para os mesmos 6 de 80: Wilson e Clopper-Pearson exato⟧
from statsmodels.stats.proportion import proportion_confint
wilson = proportion_confint(6, 80, method="wilson")
exact = proportion_confint(6, 80, method="beta")
print("Wilson:", round(wilson[0], 3), "⟦to|a⟧", round(wilson[1], 3))
print("Clopper-Pearson:", round(exact[0], 3), "⟦to|a⟧", round(exact[1], 3))
''')

C["s9"] = R('''
# 1. ⟦Patient-years at risk and bleeding rates per 100 patient-years in each hospital|Pacientes-ano em risco e taxas de sangramento por 100 pacientes-ano em cada hospital⟧
months_new = new["months"].sum()
months_register = register["months"].sum()
years_new = months_new / 12
years_register = months_register / 12
print("⟦Committee's hospital:|Hospital da comissão:⟧", round(months_new, 1), "⟦months =|meses =⟧", round(years_new, 1), "⟦patient-years; rate|pacientes-ano; taxa⟧", round(6 / years_new * 100, 1), "⟦per 100 patient-years|por 100 pacientes-ano⟧")
print("⟦Register:|Registro:⟧", round(months_register, 1), "⟦months =|meses =⟧", round(years_register, 1), "⟦patient-years; rate|pacientes-ano; taxa⟧", round(16 / years_register * 100, 1), "⟦per 100 patient-years|por 100 pacientes-ano⟧")

# 2. ⟦The limit of 5% in six months as a rate, if the rate is constant|O limite de 5% em seis meses como taxa, se a taxa for constante⟧
limit = -np.log(0.95) / 0.5 * 100
print("⟦Limit as a rate per 100 patient-years:|Limite como taxa por 100 pacientes-ano:⟧", round(limit, 1))

# 3. ⟦Gamma(1, 0.1) prior; exposure in units of 100 patient-years; posterior Gamma(a + events, rate + exposure)|Priori Gama(1; 0,1); exposição em unidades de 100 pacientes-ano; posteriori Gama(a + eventos, taxa + exposição)⟧
exposure_new = years_new / 100
exposure_register = years_register / 100
post_new = stats.gamma(1 + 6, scale=1 / (0.1 + exposure_new))
post_register = stats.gamma(1 + 16, scale=1 / (0.1 + exposure_register))
print("⟦Committee's hospital: mean|Hospital da comissão: média⟧", round(post_new.mean(), 1), ", ⟦standard deviation|desvio padrão⟧", round(post_new.std(), 1), ", 95%:", round(post_new.ppf(0.025), 1), "⟦to|a⟧", round(post_new.ppf(0.975), 1))
print("⟦Register: mean|Registro: média⟧", round(post_register.mean(), 1), ", ⟦standard deviation|desvio padrão⟧", round(post_register.std(), 1), ", 95%:", round(post_register.ppf(0.025), 1), "⟦to|a⟧", round(post_register.ppf(0.975), 1))

# 4. ⟦Probability that each true rate exceeds the limit|Probabilidade de cada taxa verdadeira superar o limite⟧
print("⟦Committee's hospital above the limit:|Hospital da comissão acima do limite:⟧", round(post_new.sf(limit), 2))
print("⟦Register above the limit:|Registro acima do limite:⟧", round(post_register.sf(limit), 2))

# 5. ⟦Compare the two rates by drawing many pairs from the two posteriors|Compare as duas taxas sorteando muitos pares das duas posteriores⟧
rng = np.random.default_rng(2)
draws_new = post_new.rvs(2000000, random_state=rng)
draws_register = post_register.rvs(2000000, random_state=rng)
ratio = draws_new / draws_register
print("⟦Probability that the rate of the committee's hospital exceeds the register's:|Probabilidade de a taxa do hospital da comissão superar a do registro:⟧", round((draws_new > draws_register).mean(), 2))
print("⟦Ratio of the rates: median|Razão das taxas: mediana⟧", round(np.median(ratio), 1), ", 95%:", round(np.percentile(ratio, 2.5), 1), "⟦to|a⟧", round(np.percentile(ratio, 97.5), 1))

# 6. ⟦Exact Poisson interval for the rate of the committee's hospital (6 events)|Intervalo exato de Poisson para a taxa do hospital da comissão (6 eventos)⟧
low = stats.chi2.ppf(0.025, 2 * 6) / 2 / exposure_new
high = stats.chi2.ppf(0.975, 2 * 6 + 2) / 2 / exposure_new
print("⟦Exact Poisson 95% interval:|Intervalo exato de Poisson de 95%:⟧", round(low, 1), "⟦to|a⟧", round(high, 1))
''')

C["s10"] = R('''
# 1. ⟦Posterior predictive for the next 100 patients: draw a risk, then a count from the binomial at that risk|Preditiva a posteriori para os próximos 100 pacientes: sorteie um risco e depois uma contagem da binomial nesse risco⟧
rng = np.random.default_rng(2)
for name, a, b in [("⟦flat prior|priori plana⟧", 1, 1), ("⟦register in full|registro por inteiro⟧", 17, 385)]:
    posterior = stats.beta(a + 6, b + 74)
    risks = posterior.rvs(200000, random_state=rng)
    counts = rng.binomial(100, risks)
    print(name, ": ⟦mean|média⟧", round(counts.mean(), 1), ", ⟦standard deviation|desvio padrão⟧", round(counts.std(), 1), ", ⟦central 95% range|faixa central de 95%⟧", np.percentile(counts, 2.5), "⟦to|a⟧", np.percentile(counts, 97.5))
    exact = stats.betabinom(100, a + 6, b + 74)
    print("   ⟦exact: P(8 or more) =|exato: P(8 ou mais) =⟧", round(exact.sf(7), 2))

# 2. ⟦Closed form for the flat prior: mean and variance of the predicted count|Forma fechada para a priori plana: média e variância da contagem prevista⟧
posterior = stats.beta(7, 75)
mean_risk = posterior.mean()
var_risk = posterior.var()
binomial_term = 100 * mean_risk * (1 - mean_risk)
parameter_term = 100 * 99 * var_risk
print("⟦Expected count:|Contagem esperada:⟧", round(100 * mean_risk, 1))
print("⟦Binomial term:|Termo binomial:⟧", round(binomial_term, 1), "; ⟦parameter term:|termo do parâmetro:⟧", round(parameter_term, 1))
print("⟦Predictive standard deviation:|Desvio padrão preditivo:⟧", round(np.sqrt(binomial_term + parameter_term), 1), "⟦against the binomial's|contra o da binomial⟧", round(np.sqrt(binomial_term), 1))
''')

C["s11"] = R('''
# 1. ⟦The priors of the report and their strength (a + b, in patients)|As prioris do relatório e sua força (a + b, em pacientes)⟧
print("Beta(1, 1): ⟦strength|força⟧", 1 + 1)
print("Beta(2.6, 39.4): ⟦strength|força⟧", 2.6 + 39.4)
print("Beta(17, 385): ⟦strength|força⟧", 17 + 385)
print("⟦Gamma(1, 0.1)|Gama(1; 0,1)⟧ ⟦per 100 patient-years: worth|por 100 pacientes-ano: vale⟧", 0.1 * 100, "⟦patient-years|pacientes-ano⟧")
''')

SECTIONS = [
    ("1.1", "Introduction", "Introdução", "Questions of the committee", "Perguntas do comitê", "load", ("The committee asks eight questions; the first is below.", "O comitê faz oito perguntas; a primeira está abaixo.")),
    ("1.2", "Two readings of the same data", "Duas leituras dos mesmos dados", "What is the probability that the risk of a major bleed is above 5%?", "Qual é a probabilidade de o risco de sangramento maior ser superior a 5%?", "s2", None),
    ("1.3", "Prior, likelihood, and posterior", "Priori, verossimilhança e posteriori", "How are what the committee assumed and what the 80 patients showed put together?", "Como se juntam o que o comitê supôs e o que os 80 pacientes mostraram?", "s3", None),
    ("1.4", "The beta distribution and the update", "A distribuição beta e a atualização", "With a prior over the whole range, what is the probability that the risk exceeds 5%?", "Com uma priori sobre toda a faixa, qual é a probabilidade de o risco superar 5%?", "s4", None),
    ("1.5", "Counting the register: informative priors", "Contando o registro: prioris informativas", "How does the probability change when the register is counted as evidence?", "Como a probabilidade muda quando o registro é contado como evidência?", "s5", None),
    ("1.6", "Does the prior decide the conclusion?", "A priori decide a conclusão?", "Does it matter which prior the committee starts from?", "Importa de qual priori o comitê parte?", "s6", None),
    ("1.7", "When the data are many", "Quando os dados são muitos", "Would more patients settle the matter?", "Mais pacientes resolveriam a questão?", "s7", None),
    ("1.8", "The credible interval and the confidence interval", "O intervalo de credibilidade e o intervalo de confiança", "What interval can the committee quote for the risk?", "Que intervalo o comitê pode citar para o risco?", "s8", None),
    ("1.9", "A rate per patient-year: the gamma-Poisson model", "Uma taxa por paciente-ano: o modelo gama-Poisson", "At what rate per 100 patient-years do the patients bleed, and is it above the rate of the register?", "Com que taxa por 100 pacientes-ano os pacientes sangram, e ela está acima da taxa do registro?", "s9", None),
    ("1.10", "The next 100 patients", "Os próximos 100 pacientes", "How many major bleeds should the committee expect among the next 100 patients?", "Quantos sangramentos maiores o comitê deve esperar entre os próximos 100 pacientes?", "s10", None),
    ("1.11", "What the report must state", "O que o relatório deve declarar", "What must the report of the analysis state, so that another reader can check it?", "O que o relatório da análise deve declarar, para que outro leitor possa conferi-la?", "s11", None),
]

EX = {}
EX[1] = ("Register alone", "Só o registro", R('''
# 1. ⟦Flat prior and the register's 16 bleeds and 384 non-bleeds|Priori plana e os 16 sangramentos e 384 não sangramentos do registro⟧
posterior = stats.beta(1 + 16, 1 + 384)
print("⟦Posterior Beta(17, 385): mean|Posteriori Beta(17; 385): média⟧", round(posterior.mean(), 3), ", P(⟦risk|risco⟧ > 5%) =", round(posterior.sf(0.05), 2))
'''))
EX[2] = ("Probability above 8%", "Probabilidade acima de 8%", R('''
# 1. ⟦Flat prior and the 80 patients of the committee's hospital: Beta(7, 75)|Priori plana e os 80 pacientes do hospital da comissão: Beta(7; 75)⟧
posterior = stats.beta(7, 75)
print("P(⟦risk|risco⟧ > 8%) =", round(posterior.sf(0.08), 2))
'''))
EX[3] = ("Jeffreys prior", "Priori de Jeffreys", R('''
# 1. ⟦Jeffreys prior Beta(0.5, 0.5) and the data: Beta(6.5, 74.5)|Priori de Jeffreys Beta(0,5; 0,5) e os dados: Beta(6,5; 74,5)⟧
posterior = stats.beta(0.5 + 6, 0.5 + 74)
print("⟦Mean|Média⟧", round(posterior.mean(), 3), ", P(⟦risk|risco⟧ > 5%) =", round(posterior.sf(0.05), 2), "(⟦flat prior: 0.89|priori plana: 0,89⟧)")
'''))
EX[4] = ("Weight of the data", "Peso dos dados", R('''
# 1. ⟦Weights in the posterior mean: prior a + b = 402, data n = 80|Pesos na média a posteriori: priori a + b = 402, dados n = 80⟧
prior_strength = 17 + 385
data_weight = 80 / (prior_strength + 80)
print("⟦Weight of the data:|Peso dos dados:⟧", round(data_weight, 3), "; ⟦weight of the prior:|peso da priori:⟧", round(1 - data_weight, 3))
'''))
EX[5] = ("Three bleeds instead of six", "Três sangramentos em vez de seis", R('''
# 1. ⟦Flat prior, 3 bleeds and 77 non-bleeds: Beta(4, 78)|Priori plana, 3 sangramentos e 77 não sangramentos: Beta(4; 78)⟧
posterior = stats.beta(1 + 3, 1 + 77)
print("⟦Mean|Média⟧", round(posterior.mean(), 3), ", P(⟦risk|risco⟧ > 5%) =", round(posterior.sf(0.05), 2))
'''))
EX[6] = ("Counting the patients twice", "Contando os pacientes duas vezes", R('''
# 1. ⟦A prior with mean 7.5% and strength 80 is Beta(6, 74); adding the same 80 patients|Uma priori com média 7,5% e força 80 é Beta(6; 74); somar os mesmos 80 pacientes⟧
twice = stats.beta(6 + 6, 74 + 74)
once = stats.beta(7, 75)
print("⟦Counted twice, Beta(12, 148): interval|Contados duas vezes, Beta(12; 148): intervalo⟧", round(twice.ppf(0.025), 3), "⟦to|a⟧", round(twice.ppf(0.975), 3), ", ⟦width|largura⟧", round(twice.ppf(0.975) - twice.ppf(0.025), 3))
print("⟦Counted once, Beta(7, 75): interval|Contados uma vez, Beta(7; 75): intervalo⟧", round(once.ppf(0.025), 3), "⟦to|a⟧", round(once.ppf(0.975), 3), ", ⟦width|largura⟧", round(once.ppf(0.975) - once.ppf(0.025), 3))
'''))
EX[7] = ("Credible and Wilson intervals for the register", "Intervalos de credibilidade e de Wilson para o registro", R('''
# 1. ⟦Credible interval of the register from a flat prior, and the Wilson interval for 16 of 400|Intervalo de credibilidade do registro com priori plana, e o intervalo de Wilson para 16 de 400⟧
from statsmodels.stats.proportion import proportion_confint
posterior = stats.beta(1 + 16, 1 + 384)
wilson = proportion_confint(16, 400, method="wilson")
print("⟦Credible:|Credibilidade:⟧", round(posterior.ppf(0.025), 3), "⟦to|a⟧", round(posterior.ppf(0.975), 3))
print("Wilson:", round(wilson[0], 3), "⟦to|a⟧", round(wilson[1], 3))
'''))
EX[8] = ("The register counted as 100 patients' worth", "O registro contado como o equivalente a 100 pacientes", R('''
# 1. ⟦Prior Beta(1 + 0.04 x 100, 1 + 0.96 x 100) = Beta(5, 97); posterior with the 80 patients|Priori Beta(1 + 0,04 x 100, 1 + 0,96 x 100) = Beta(5; 97); posteriori com os 80 pacientes⟧
posterior = stats.beta(5 + 6, 97 + 74)
print("⟦Posterior Beta(11, 171): mean|Posteriori Beta(11; 171): média⟧", round(posterior.mean(), 3), ", P(⟦risk|risco⟧ > 5%) =", round(posterior.sf(0.05), 2))
'''))
EX[9] = ("Three candidate values", "Três valores candidatos", R('''
# 1. ⟦Candidate values 3%, 5%, 7% with equal prior probability|Valores candidatos 3%, 5%, 7% com probabilidade a priori igual⟧
candidates = np.array([0.03, 0.05, 0.07])
likelihood = stats.binom.pmf(6, 80, candidates)
posterior = (likelihood / 3) / (likelihood / 3).sum()
print("⟦Likelihoods:|Verossimilhanças:⟧", np.round(likelihood, 4))
print("⟦Posterior probabilities:|Probabilidades a posteriori:⟧", np.round(posterior, 3))
'''))
EX[10] = ("The register's bleeding rate", "A taxa de sangramento do registro", R('''
# 1. ⟦Register: 16 bleeds; exposure in units of 100 patient-years; Gamma(1, 0.1) prior|Registro: 16 sangramentos; exposição em unidades de 100 pacientes-ano; priori Gama(1; 0,1)⟧
exposure = register["months"].sum() / 12 / 100
posterior = stats.gamma(1 + 16, scale=1 / (0.1 + exposure))
limit = -np.log(0.95) / 0.5 * 100
print("⟦Exposure (units of 100 patient-years):|Exposição (unidades de 100 pacientes-ano):⟧", round(exposure, 3))
print("⟦Posterior mean:|Média a posteriori:⟧", round(posterior.mean(), 1), ", P(⟦rate|taxa⟧ > ", round(limit, 1), ") =", round(posterior.sf(limit), 2))
'''))
EX[11] = ("Why the predictive distribution is wider", "Por que a distribuição preditiva é mais larga", R('''
# 1. ⟦Variance of the predicted count for Beta(7, 75) and n = 100: binomial term plus parameter term|Variância da contagem prevista para Beta(7; 75) e n = 100: termo binomial mais termo do parâmetro⟧
posterior = stats.beta(7, 75)
p = posterior.mean()
v = posterior.var()
binomial_term = 100 * p * (1 - p)
parameter_term = 100 * 99 * v
print("⟦Binomial term:|Termo binomial:⟧", round(binomial_term, 1), "; ⟦parameter term:|termo do parâmetro:⟧", round(parameter_term, 1))
print("⟦Standard deviation:|Desvio padrão:⟧", round(np.sqrt(binomial_term + parameter_term), 1), "⟦against|contra⟧", round(np.sqrt(binomial_term), 1))
'''))
EX[12] = ("Weights at which the committee stops", "Pesos em que o comitê suspende", R('''
# 1. ⟦The probability of exceeding 5% is 0.80 at a weight w; the committee stops for smaller weights|A probabilidade de superar 5% é 0,80 num peso w; o comitê suspende para pesos menores⟧
weight_at_080 = brentq(lambda w: stats.beta(1 + 0.04 * w + 6, 1 + 0.96 * w + 74).sf(0.05) - 0.80, 0, 100)
print("⟦The probability is 0.80 at a weight of|A probabilidade é 0,80 com um peso de⟧", round(weight_at_080, 1), "⟦patients' worth|pacientes⟧")
'''))


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_dir = here / "chapters" / "ch01"
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key, note in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en if note is None else note[0], q_pt if note is None else note[1]))))
        part_a.append(("code", C[key]))
    sol_file = sol_dir / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    exs = []
    for k in range(1, 13):
        t_en, t_pt, code = EX[k]
        exs.append((k, R("⟦%s|%s⟧" % (t_en, t_pt)), code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
