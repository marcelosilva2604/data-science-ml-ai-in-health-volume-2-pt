"""All code cells of the Chapter 2 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments,
output as plain sentences. Beginner-friendly Python: print with commas, round(), no f-strings, no helper functions.
The model: log(days) ~ Normal(mu, sigma) in each group; mu ~ Normal(2, 1^2); sigma ~ half-Normal(scale 1)."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 2 · Bayesian Models and Computation: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, early mobilization after hip fracture surgery and the rehabilitation unit's quality committee, through the committee's nine questions. **Part B** gives the code and the written solution of each chapter exercise.

## Part A. The case

**Data.** `data/hipwalk.csv`: 120 rows, one per patient, and four columns: `patient_id`, `group` (early or usual), `age` and `days` (days from surgery to walking 10 meters without help).

**Model.** The log of the days is normal in each group, with mean `mu` and standard deviation `sigma`; the priors are `mu ~ Normal(mean 2, sd 1)` and `sigma ~ half-normal(1)`. The sampler works with `l = log(sigma)`, so the log posterior carries the extra term `l` of the change of variable.
""") if LANG == "en" else R("""
# Capítulo 2 · Modelos Bayesianos e Cálculo: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, a mobilização precoce após cirurgia de fratura de quadril e o comitê de qualidade da unidade de reabilitação, pelas nove perguntas do comitê. A **Parte B** traz o código e a solução escrita de cada exercício do capítulo.

## Parte A. O caso

**Dados.** `data/hipwalk.csv`: 120 linhas, uma por paciente, e quatro colunas: `patient_id`, `group` (early ou usual), `age` e `days` (dias da cirurgia até caminhar 10 metros sem ajuda).

**Modelo.** O logaritmo dos dias é normal em cada grupo, com média `mu` e desvio padrão `sigma`; as prioris são `mu ~ Normal(média 2, dp 1)` e `sigma ~ meia-normal(1)`. O amostrador trabalha com `l = log(sigma)`, de modo que o log da posteriori traz o termo extra `l` da mudança de variável.
""")

FOOT = R("---\n*⟦Synthetic data (seed 3, `generate_data.py`). Teaching values only; nothing here is a clinical assessment of any rehabilitation program.|Dados sintéticos (semente 3, `generate_data.py`). Valores apenas didáticos; nada aqui é avaliação clínica de qualquer programa de reabilitação.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the hip fracture file: one row is one patient|Leia o arquivo da fratura de quadril: uma linha é um paciente⟧
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/hipwalk.csv")
usual_days = df[df["group"] == "usual"]["days"].to_numpy()
early_days = df[df["group"] == "early"]["days"].to_numpy()

# 2. ⟦The model works on the log of the days|O modelo trabalha com o logaritmo dos dias⟧
usual_log = np.log(usual_days)
early_log = np.log(early_days)
print("⟦The file has|O arquivo tem⟧", df.shape[0], "⟦rows and|linhas e⟧", df.shape[1], "⟦columns;|colunas;⟧", len(usual_days), "⟦patients under usual care and|pacientes no cuidado usual e⟧", len(early_days), "⟦under early mobilization.|na mobilização precoce.⟧")
df.head()                                      # ⟦The first five rows|As cinco primeiras linhas⟧
''')

C["s2"] = R('''
# 1. ⟦Treat the standard deviation on the log scale as known: the one observed under usual care|Trate o desvio padrão na escala logarítmica como conhecido: o observado no cuidado usual⟧
n = len(usual_log)
sigma_known = usual_log.std(ddof=1)

# 2. ⟦Precisions: prior Normal(mean 2, sd 1) has precision 1; the data have precision n / sigma^2|Precisões: a priori Normal(média 2, dp 1) tem precisão 1; os dados têm precisão n / sigma^2⟧
prior_precision = 1 / 1**2
data_precision = n / sigma_known**2
posterior_precision = prior_precision + data_precision

# 3. ⟦Posterior mean: average of the prior mean and the sample mean weighted by precision|Média a posteriori: média da média a priori e da média amostral ponderadas pela precisão⟧
posterior_mean = (2 / 1**2 + n * usual_log.mean() / sigma_known**2) / posterior_precision
posterior_sd = posterior_precision ** -0.5
print("⟦Known standard deviation:|Desvio padrão conhecido:⟧", round(sigma_known, 3))
print("⟦Data precision:|Precisão dos dados:⟧", round(data_precision, 1), "; ⟦posterior precision:|precisão a posteriori:⟧", round(posterior_precision, 1))
print("⟦Posterior mean:|Média a posteriori:⟧", round(posterior_mean, 4), "; ⟦standard deviation:|desvio padrão:⟧", round(posterior_sd, 4))
print("⟦Weight of the prior:|Peso da priori:⟧", round(prior_precision / posterior_precision, 4))

# 4. ⟦95% interval for mu and the geometric mean in days|Intervalo de 95% para mu e a média geométrica em dias⟧
low = posterior_mean - 1.96 * posterior_sd
high = posterior_mean + 1.96 * posterior_sd
print("⟦95% interval for mu:|Intervalo de 95% para mu:⟧", round(low, 3), "⟦to|a⟧", round(high, 3))
print("⟦Geometric mean:|Média geométrica:⟧", round(np.exp(posterior_mean), 2), "⟦days; 95% interval|dias; intervalo de 95%⟧", round(np.exp(low), 2), "⟦to|a⟧", round(np.exp(high), 2))
''')

C["s3"] = R('''
# 1. ⟦Describe the days and the log of the days in each group|Descreva os dias e o logaritmo dos dias em cada grupo⟧
for name, days in [("usual", usual_days), ("early", early_days)]:
    logs = np.log(days)
    print(name, ": ⟦days: mean|dias: média⟧", round(days.mean(), 2), ", ⟦standard deviation|desvio padrão⟧", round(days.std(ddof=1), 2), ", ⟦median|mediana⟧", np.median(days), ", ⟦maximum|máximo⟧", days.max(), ", ⟦skewness|assimetria⟧", round(stats.skew(days), 2))
    print("      ⟦log: mean|log: média⟧", round(logs.mean(), 3), ", ⟦standard deviation|desvio padrão⟧", round(logs.std(ddof=1), 3), ", ⟦skewness|assimetria⟧", round(stats.skew(logs), 2), ", ⟦geometric mean|média geométrica⟧", round(np.exp(logs.mean()), 2))

# 2. ⟦Prior predictive check: draw mu and sigma from the priors, then the days of one patient|Verificação preditiva a priori: sorteie mu e sigma das prioris e depois os dias de um paciente⟧
rng = np.random.default_rng(3)
mu_prior = rng.normal(2, 1, 200000)
sigma_prior = np.abs(rng.normal(0, 1, 200000))
days_prior = np.exp(rng.normal(mu_prior, sigma_prior))
print("⟦Quantiles of one patient's days (2.5, 25, 50, 75, 97.5%):|Quantis dos dias de um paciente (2,5; 25; 50; 75; 97,5%):⟧", np.round(np.percentile(days_prior, [2.5, 25, 50, 75, 97.5]), 1))
print("⟦Share under 1 day:|Fração abaixo de 1 dia:⟧", round((days_prior < 1).mean(), 3), "; ⟦over 100 days:|acima de 100 dias:⟧", round((days_prior > 100).mean(), 3), "; ⟦between 2 and 40 days:|entre 2 e 40 dias:⟧", round(((days_prior >= 2) & (days_prior <= 40)).mean(), 3))
print("⟦95% range of the prior of the geometric mean:|Faixa de 95% da priori da média geométrica:⟧", np.round(np.percentile(np.exp(mu_prior), [2.5, 97.5]), 1))
''')

C["s4"] = R('''
# 1. ⟦A grid of values of mu and sigma, and the log posterior on the grid for each group|Uma grade de valores de mu e sigma, e o log da posteriori na grade para cada grupo⟧
mus = np.linspace(1.4, 3.0, 481)
sigmas = np.linspace(0.15, 1.2, 421)
print("⟦Grid points per group:|Pontos da grade por grupo:⟧", len(mus) * len(sigmas), "; ⟦for the four parameters together:|para os quatro parâmetros juntos:⟧", float(len(mus) * len(sigmas)) ** 2)
grids = {}
for name, y in [("usual", usual_log), ("early", early_log)]:
    n = len(y)
    s1 = y.sum()
    s2 = (y ** 2).sum()
    mu_grid = mus[:, None]
    sigma_grid = sigmas[None, :]
    # 2. ⟦log likelihood + log prior of mu + log prior of sigma, constants dropped|log verossimilhança + log priori de mu + log priori de sigma, constantes descartadas⟧
    log_post = -n * np.log(sigma_grid) - (s2 - 2 * mu_grid * s1 + n * mu_grid ** 2) / (2 * sigma_grid ** 2) - 0.5 * (mu_grid - 2) ** 2 - 0.5 * sigma_grid ** 2
    post = np.exp(log_post - log_post.max())
    grids[name] = post / post.sum()

# 3. ⟦Marginal posteriors of mu and sigma, with interpolated 95% limits|Posteriores marginais de mu e sigma, com limites de 95% interpolados⟧
for name in ["usual", "early"]:
    p_mu = grids[name].sum(axis=1)
    p_sigma = grids[name].sum(axis=0)
    cdf = np.cumsum(p_mu) - p_mu / 2
    low = np.interp(0.025, cdf, mus)
    high = np.interp(0.975, cdf, mus)
    mean = (mus * p_mu).sum()
    sd = np.sqrt(((mus - mean) ** 2 * p_mu).sum())
    print(name, ": mu ⟦mean|média⟧", round(mean, 3), ", ⟦standard deviation|desvio padrão⟧", round(sd, 3), ", 95%:", round(low, 3), "⟦to|a⟧", round(high, 3))
    print("      ⟦geometric mean|média geométrica⟧", round(np.exp(mean), 2), "⟦days; 95% interval|dias; intervalo de 95%⟧", round(np.exp(low), 2), "⟦to|a⟧", round(np.exp(high), 2), "; sigma ⟦mean|média⟧", round((sigmas * p_sigma).sum(), 3))

# 4. ⟦Reference-prior t interval for usual care, for comparison|Intervalo t da priori de referência para o cuidado usual, para comparação⟧
y = usual_log
t_dist = stats.t(len(y) - 1, y.mean(), y.std(ddof=1) / np.sqrt(len(y)))
print("⟦t interval for the geometric mean, usual care:|Intervalo t para a média geométrica, cuidado usual:⟧", np.round(np.exp(t_dist.interval(0.95)), 2))
''')

C["s4b"] = R('''
from scipy.optimize import brentq

# 1. ⟦Recompute the posterior under other priors: for each, probability that the ratio of geometric means is below 0.90|Recalcule a posteriori sob outras prioris: para cada uma, a probabilidade de a razão das médias geométricas ser inferior a 0,90⟧
configs = [("mu Normal(⟦mean|média⟧ 2, ⟦sd|dp⟧ 1) ⟦(this chapter)|(este capítulo)⟧", 2.0, 1.0, 1.0), ("mu Normal(⟦mean|média⟧ 2, ⟦sd|dp⟧ 10) ⟦vague|vaga⟧", 2.0, 10.0, 1.0), ("mu Normal(⟦mean|média⟧ 2, ⟦sd|dp⟧ 0.1) ⟦strong|forte⟧", 2.0, 0.1, 1.0),
           ("mu Normal(⟦mean|média⟧ 3, ⟦sd|dp⟧ 0.5) ⟦displaced|deslocada⟧", 3.0, 0.5, 1.0), ("sigma ⟦half-normal|meia-normal⟧(0.5)", 2.0, 1.0, 0.5), ("sigma ⟦half-normal|meia-normal⟧(5)", 2.0, 1.0, 5.0)]
for label, mu0, sd0, sig_scale in configs:
    marginals = {}
    for name, y in [("usual", usual_log), ("early", early_log)]:
        n = len(y)
        s1 = y.sum()
        s2 = (y ** 2).sum()
        mu_grid = mus[:, None]
        sigma_grid = sigmas[None, :]
        log_post = -n * np.log(sigma_grid) - (s2 - 2 * mu_grid * s1 + n * mu_grid ** 2) / (2 * sigma_grid ** 2) - 0.5 * ((mu_grid - mu0) / sd0) ** 2 - 0.5 * (sigma_grid / sig_scale) ** 2
        post = np.exp(log_post - log_post.max())
        post = post / post.sum()
        marginals[name] = post.sum(axis=1)
    # 2. ⟦Probability that the ratio is below 0.90, on the grids and without Monte Carlo|Probabilidade de a razão ser inferior a 0,90, nas grades e sem Monte Carlo⟧
    cdf_early = np.cumsum(marginals["early"]) - marginals["early"] / 2
    prob = 0
    for i in range(len(mus)):
        prob = prob + marginals["usual"][i] * np.interp(mus[i] + np.log(0.9), mus, cdf_early, left=0, right=1)
    def prob_below(c):
        total = 0
        for i in range(len(mus)):
            total = total + marginals["usual"][i] * np.interp(mus[i] + np.log(c), mus, cdf_early, left=0, right=1)
        return total
    median_ratio = brentq(lambda c: prob_below(c) - 0.5, 0.3, 1.5)
    cdf_usual = np.cumsum(marginals["usual"]) - marginals["usual"] / 2
    low = np.interp(0.025, cdf_usual, mus)
    high = np.interp(0.975, cdf_usual, mus)
    mean_usual = (mus * marginals["usual"]).sum()
    print(label, "| ⟦geometric mean, usual|média geométrica, usual⟧", round(np.exp(mean_usual), 1), "(", round(np.exp(low), 1), "⟦to|a⟧", round(np.exp(high), 1), ") | ⟦median ratio|razão mediana⟧", round(median_ratio, 2), "| P(⟦ratio|razão⟧ < 0.90) =", round(prob, 3))
''')

C["s5"] = R('''
# 1. ⟦Draw pairs (mu usual, mu early) from the two marginal posteriors of the grids|Sorteie pares (mu usual, mu early) das duas posteriores marginais das grades⟧
rng = np.random.default_rng(3)
draws = {}
for name in ["usual", "early"]:
    flat = grids[name].ravel()
    index = rng.choice(flat.size, 400000, p=flat)
    row, column = np.unravel_index(index, grids[name].shape)
    draws[name] = mus[row] + rng.uniform(-1, 1, 400000) * (mus[1] - mus[0]) / 2

# 2. ⟦The ratio of geometric means, early over usual|A razão das médias geométricas, precoce sobre usual⟧
ratio = np.exp(draws["early"] - draws["usual"])
print("⟦Ratio: median|Razão: mediana⟧", round(np.median(ratio), 3), ", 95%:", round(np.percentile(ratio, 2.5), 3), "⟦to|a⟧", round(np.percentile(ratio, 97.5), 3))

# 3. ⟦Probabilities on the grids, without Monte Carlo: P(ratio < c)|Probabilidades nas grades, sem Monte Carlo: P(razão < c)⟧
p_usual = grids["usual"].sum(axis=1)
p_early = grids["early"].sum(axis=1)
cdf_early = np.cumsum(p_early) - p_early / 2
for c in [1.0, 0.9, 1.1, 0.8]:
    prob = 0
    for i in range(len(mus)):
        prob = prob + p_usual[i] * np.interp(mus[i] + np.log(c), mus, cdf_early, left=0, right=1)
    print("P(⟦ratio|razão⟧ <", c, ") =", round(prob, 4))

# 4. ⟦Difference in typical time, usual minus early geometric mean, on the grids and without Monte Carlo|Diferença no tempo típico, média geométrica usual menos precoce, nas grades e sem Monte Carlo⟧
G_usual = np.exp(mus)

def prob_difference_below(d):
    total = 0
    for i in range(len(mus)):
        gap = G_usual[i] - d
        total = total + p_usual[i] * (1.0 if gap <= 0 else 1 - np.interp(np.log(gap), mus, cdf_early, left=0, right=1))
    return total

mean_difference = (G_usual * p_usual).sum() - (G_usual * p_early).sum()
low_difference = brentq(lambda d: prob_difference_below(d) - 0.025, -3, 8)
high_difference = brentq(lambda d: prob_difference_below(d) - 0.975, -3, 8)
print("⟦Difference in typical time: mean|Diferença no tempo típico: média⟧", round(mean_difference, 2), "⟦days; 95% interval|dias; intervalo de 95%⟧", round(low_difference, 2), "⟦to|a⟧", round(high_difference, 2))
print("⟦Probability that the difference is at least one day:|Probabilidade de a diferença ser de pelo menos um dia:⟧", round(1 - prob_difference_below(1.0), 3))
''')

C["s6"] = R('''
# 1. ⟦Data summaries used by the log posterior: n, sum of y, sum of y squared, per group|Resumos dos dados usados pelo log da posteriori: n, soma de y, soma de y ao quadrado, por grupo⟧
n_usual = len(usual_log)
s1_usual = usual_log.sum()
s2_usual = (usual_log ** 2).sum()
n_early = len(early_log)
s1_early = early_log.sum()
s2_early = (early_log ** 2).sum()

# 2. ⟦Four chains of the Metropolis algorithm for theta = (mu usual, l usual, mu early, l early), l = log sigma; several runs|Quatro cadeias do algoritmo de Metropolis para theta = (mu usual, l usual, mu early, l early), l = log sigma; várias rodadas⟧
starts = [[1.0, -1.5, 3.2, 0.5], [3.2, 0.5, 1.0, -1.5], [1.0, 0.5, 3.2, -1.5], [3.2, -1.5, 1.0, 0.5]]
runs = [("short", 0.12, 6000, 1000, 10, 4), ("final", 0.12, 21000, 1000, 50, 4), ("small step", 0.01, 1200, 200, 20, 4), ("large step", 1.5, 6000, 1000, 31, 1)]
RUN_LABEL = {"short": "⟦short|curta⟧", "final": "final", "small step": "⟦small step|passo pequeno⟧", "large step": "⟦large step|passo grande⟧"}
chains = {}
for run_name, step, iterations, warmup, first_seed, number_of_chains in runs:
    kept = []
    acceptance = []
    for c in range(number_of_chains):
        rng = np.random.default_rng(first_seed + c)
        theta = np.array(starts[c], float)
        # 3. ⟦Log posterior at the starting point (constants dropped); the extra term l is the change of variable|Log da posteriori no ponto inicial (constantes descartadas); o termo extra l é a mudança de variável⟧
        sigma_u = np.exp(theta[1])
        sigma_e = np.exp(theta[3])
        current = (-n_usual * theta[1] - (s2_usual - 2 * theta[0] * s1_usual + n_usual * theta[0] ** 2) / (2 * sigma_u ** 2) - 0.5 * (theta[0] - 2) ** 2 - 0.5 * sigma_u ** 2 + theta[1]
                   - n_early * theta[3] - (s2_early - 2 * theta[2] * s1_early + n_early * theta[2] ** 2) / (2 * sigma_e ** 2) - 0.5 * (theta[2] - 2) ** 2 - 0.5 * sigma_e ** 2 + theta[3])
        path = np.empty((iterations, 4))
        accepted = 0
        for iteration in range(iterations):
            # 4. ⟦Propose a normal step, compute the log posterior there, accept with probability min(1, ratio)|Proponha um passo normal, calcule o log da posteriori ali e aceite com probabilidade min(1, razão)⟧
            proposal = theta + rng.normal(0, step, 4)
            sigma_u = np.exp(proposal[1])
            sigma_e = np.exp(proposal[3])
            new = (-n_usual * proposal[1] - (s2_usual - 2 * proposal[0] * s1_usual + n_usual * proposal[0] ** 2) / (2 * sigma_u ** 2) - 0.5 * (proposal[0] - 2) ** 2 - 0.5 * sigma_u ** 2 + proposal[1]
                   - n_early * proposal[3] - (s2_early - 2 * proposal[2] * s1_early + n_early * proposal[2] ** 2) / (2 * sigma_e ** 2) - 0.5 * (proposal[2] - 2) ** 2 - 0.5 * sigma_e ** 2 + proposal[3])
            if np.log(rng.uniform()) < new - current:
                theta = proposal
                current = new
                accepted = accepted + 1
            path[iteration] = theta
        kept.append(path[warmup:])
        acceptance.append(accepted / iterations)
    chains[run_name] = np.array(kept)
    print(RUN_LABEL[run_name], ": ⟦step|passo⟧", step, ", ⟦acceptance rate|taxa de aceitação⟧", round(float(np.mean(acceptance)), 3), "(⟦per chain|por cadeia⟧", round(float(np.min(acceptance)), 3), "⟦to|a⟧", round(float(np.max(acceptance)), 3), ")", ", ⟦draws kept per chain|sorteios retidos por cadeia⟧", chains[run_name].shape[1])

# 5. ⟦The final run: posterior means of the four parameters and the ratio of geometric means|A rodada final: médias a posteriori dos quatro parâmetros e a razão das médias geométricas⟧
final = chains["final"]
print("⟦Posterior means (mu usual, l usual, mu early, l early):|Médias a posteriori (mu usual, l usual, mu early, l early):⟧", np.round(final.mean(axis=(0, 1)), 3))
ratio_final = np.exp(final[:, :, 2] - final[:, :, 0])
print("⟦Ratio: median|Razão: mediana⟧", round(float(np.median(ratio_final)), 3), ", 95%:", round(float(np.percentile(ratio_final, 2.5)), 3), "⟦to|a⟧", round(float(np.percentile(ratio_final, 97.5)), 3), ", P(⟦ratio|razão⟧ < 1) =", round(float((ratio_final < 1).mean()), 3))
''')

C["s7"] = R('''
# 1. ⟦Split R-hat and effective sample size of each parameter, by run (4 chains each)|R-hat dividido e tamanho amostral efetivo de cada parâmetro, por rodada (4 cadeias cada)⟧
names = ["mu usual", "log sigma usual", "mu early", "log sigma early"]
for run_name in ["short", "final", "small step"]:
    print("⟦Run:|Rodada:⟧", RUN_LABEL[run_name])
    for j in range(4):
        x = chains[run_name][:, :, j]
        # 2. ⟦Split each chain in two halves and compare the variance between chains with the variance within chains|Divida cada cadeia em duas metades e compare a variância entre cadeias com a variância dentro das cadeias⟧
        half = x.shape[1] // 2
        halves = np.concatenate([x[:, :half], x[:, half:2 * half]], axis=0)
        m, length = halves.shape
        chain_means = halves.mean(axis=1)
        within = halves.var(axis=1, ddof=1).mean()
        between_over_n = chain_means.var(ddof=1)
        var_plus = (length - 1) / length * within + between_over_n
        rhat = np.sqrt(var_plus / within)
        # 3. ⟦Autocovariance of each chain by the fast Fourier transform; the autocorrelation uses the disagreement between chains|Autocovariância de cada cadeia pela transformada rápida de Fourier; a autocorrelação usa a discordância entre cadeias⟧
        acov = np.zeros((m, length))
        for k in range(m):
            z = halves[k] - chain_means[k]
            f = np.fft.rfft(z, 2 * length)
            acov[k] = np.fft.irfft(f * np.conj(f))[:length] / length
        rho = 1 - (within - acov.mean(axis=0)) / var_plus
        rho[0] = 1.0
        # 4. ⟦Add the autocorrelations in pairs while the pair sum is positive; the effective sample size is m x length / tau|Some as autocorrelações em pares enquanto a soma do par for positiva; o tamanho amostral efetivo é m x comprimento / tau⟧
        pair_sums = []
        for t in range(0, length - 1, 2):
            pair = rho[t] + rho[t + 1]
            if pair < 0:
                break
            pair_sums.append(pair)
        pair_sums = np.minimum.accumulate(np.array(pair_sums))
        tau = max(-1 + 2 * pair_sums.sum(), 1 / np.log10(m * length))
        print("   ", names[j], ": R-hat", round(rhat, 3), ", ESS", round(m * length / tau, 1))
''')

C["s9"] = R('''
# 1. ⟦Replicate datasets of 60 patients from the usual-care posterior (final run), under the log model|Conjuntos replicados de 60 pacientes da posteriori do cuidado usual (rodada final), sob o modelo logarítmico⟧
rng = np.random.default_rng(3)
n = len(usual_days)
post = final[:, :, :2].reshape(-1, 2)
index = rng.choice(len(post), 4000, replace=False)
sim_log = np.zeros((4000, n))
for r in range(4000):
    sim_log[r] = np.exp(rng.normal(post[index[r], 0], np.exp(post[index[r], 1]), n))

# 2. ⟦Replicates under a normal model on the raw days, with the reference prior|Réplicas sob um modelo normal nos dias brutos, com a priori de referência⟧
variance_draws = (n - 1) * usual_days.var(ddof=1) / stats.chi2.rvs(n - 1, size=4000, random_state=rng)
mean_draws = rng.normal(usual_days.mean(), np.sqrt(variance_draws / n))
sim_raw = rng.normal(mean_draws[:, None], np.sqrt(variance_draws)[:, None], (4000, n))

# 3. ⟦Compare the largest time and the skewness of the replicates with the observed values|Compare o maior tempo e a assimetria das réplicas com os valores observados⟧
observed_max = usual_days.max()
observed_skew = stats.skew(usual_days)
for label, sim in [("⟦normal model on days|modelo normal nos dias⟧", sim_raw), ("⟦normal model on log days|modelo normal nos logaritmos dos dias⟧", sim_log)]:
    print(label)
    print("   ⟦median of the largest time:|mediana do maior tempo:⟧", round(float(np.median(sim.max(axis=1))), 1), "; P(⟦largest >= observed|maior >= observado⟧", observed_max, ") =", round(float((sim.max(axis=1) >= observed_max).mean()), 3))
    print("   P(⟦skewness >= observed|assimetria >= observada⟧", round(observed_skew, 2), ") =", round(float((stats.skew(sim, axis=1) >= observed_skew).mean()), 3), "; ⟦share of datasets with a time of zero or less:|fração de conjuntos com tempo de zero ou menos:⟧", round(float((sim.min(axis=1) <= 0).mean()), 3))
''')

C["s10"] = R('''
# 1. ⟦Region of practical equivalence 0.90 to 1.10: probabilities below, inside and above, on the grids|Região de equivalência prática 0,90 a 1,10: probabilidades abaixo, dentro e acima, nas grades⟧
probs = []
for c in [0.9, 1.1]:
    prob = 0
    for i in range(len(mus)):
        prob = prob + p_usual[i] * np.interp(mus[i] + np.log(c), mus, cdf_early, left=0, right=1)
    probs.append(prob)
print("P(⟦ratio|razão⟧ < 0.90) =", round(probs[0], 3), "; P(0.90 ⟦to|a⟧ 1.10) =", round(probs[1] - probs[0], 3), "; P(⟦ratio|razão⟧ > 1.10) =", round(1 - probs[1], 4))

# 2. ⟦The same probability from the final run of the sampler, with its Monte Carlo error by batch means|A mesma probabilidade da rodada final do amostrador, com seu erro de Monte Carlo por médias de lotes⟧
indicator = (ratio_final < 0.9).astype(float)
batch_means = indicator.reshape(4, 20, 1000).mean(axis=2).ravel()
print("⟦Sampler:|Amostrador:⟧", round(float(indicator.mean()), 4), "; ⟦Monte Carlo error:|erro de Monte Carlo:⟧", round(float(batch_means.std(ddof=1) / np.sqrt(len(batch_means))), 4))

# 3. ⟦Expected loss in days of the typical time: adopting loses where the ratio is above 1, keeping loses where it is below 1|Perda esperada em dias do tempo típico: adotar perde onde a razão é maior que 1, manter perde onde é menor que 1⟧
geometric_usual = np.exp(draws["usual"])
loss_adopt = (geometric_usual * np.maximum(ratio - 1, 0)).mean()
loss_keep = (geometric_usual * np.maximum(1 - ratio, 0)).mean()
print("⟦Expected loss of adopting:|Perda esperada de adotar:⟧", round(loss_adopt, 3), "⟦days; of keeping usual care:|dias; de manter o cuidado usual:⟧", round(loss_keep, 3), "⟦days|dias⟧")
mean_time = {name: (grids[name] * np.exp(mus[:, None] + sigmas[None, :] ** 2 / 2)).sum() for name in ["usual", "early"]}
print("⟦Difference of the arithmetic mean times, from the model:|Diferença dos tempos médios aritméticos, pelo modelo:⟧", round(mean_time["usual"] - mean_time["early"], 2), "⟦days|dias⟧")

# 4. ⟦Influence of the patient with 40 days: same model and priors without that patient|Influência do paciente de 40 dias: o mesmo modelo e prioris sem esse paciente⟧
without = np.log(usual_days[usual_days < 40])
n = len(without)
s1 = without.sum()
s2 = (without ** 2).sum()
mu_grid = mus[:, None]
sigma_grid = sigmas[None, :]
log_post = -n * np.log(sigma_grid) - (s2 - 2 * mu_grid * s1 + n * mu_grid ** 2) / (2 * sigma_grid ** 2) - 0.5 * (mu_grid - 2) ** 2 - 0.5 * sigma_grid ** 2
post = np.exp(log_post - log_post.max())
p_usual_without = (post / post.sum()).sum(axis=1)
prob = 0
for i in range(len(mus)):
    prob = prob + p_usual_without[i] * np.interp(mus[i] + np.log(0.9), mus, cdf_early, left=0, right=1)
print("⟦Without the 40-day patient (n =|Sem o paciente de 40 dias (n =⟧", n, "): P(⟦ratio|razão⟧ < 0.90) =", round(prob, 3), "; ⟦skewness of the remaining days:|assimetria dos dias restantes:⟧", round(stats.skew(usual_days[usual_days < 40]), 2))
def below_without(c):
    total = 0
    for i in range(len(mus)):
        total = total + p_usual_without[i] * np.interp(mus[i] + np.log(c), mus, cdf_early, left=0, right=1)
    return total

median_without = brentq(lambda c: below_without(c) - 0.5, 0.3, 1.5)
print("⟦Without the 40-day patient: median ratio|Sem o paciente de 40 dias: razão mediana⟧", round(median_without, 2))
''')

C["s12"] = R('''
# 1. ⟦What the report states about the computation: chains, starting values, step, warm-up and draws kept|O que o relatório declara sobre o cálculo: cadeias, valores iniciais, passo, aquecimento e sorteios retidos⟧
print("⟦Chains: 4; starting values:|Cadeias: 4; valores iniciais:⟧", starts)
print("⟦Step 0.12; warm-up 1,000 iterations; draws kept per chain:|Passo 0,12; aquecimento de 1.000 iterações; sorteios retidos por cadeia:⟧", chains["final"].shape[1])
print("⟦Region of practical equivalence: ratio 0.90 to 1.10, set before the posterior was seen; rule: adopt if P(ratio < 0.90) > 0.80|Região de equivalência prática: razão de 0,90 a 1,10, fixada antes de ver a posteriori; regra: adotar se P(razão < 0,90) > 0,80⟧")
''')

SECTIONS = [
    ("2.1", "Introduction", "Introdução", "The committee asks nine questions; the data are read below.", "O comitê faz nove perguntas; os dados são lidos abaixo.", "load"),
    ("2.2", "A model with one unknown: the normal-normal update", "Um modelo com uma incógnita: a atualização normal-normal", "What does the prior do to the typical time, if the spread were known?", "O que a priori faz com o tempo típico, se a dispersão fosse conhecida?", "s2"),
    ("2.3", "A model with two unknowns", "Um modelo com duas incógnitas", "What is the typical time to walking under usual care, and how uncertain is it, when the spread is unknown too?", "Qual é o tempo típico até caminhar no cuidado usual, e quão incerto ele é, quando a dispersão também é desconhecida?", "s3"),
    ("2.4", "Grid approximation", "Aproximação em grade", "How uncertain is the typical time under usual care?", "Quão incerto é o tempo típico no cuidado usual?", ["s4", "s4b"]),
    ("2.5", "The difference between the groups", "A diferença entre os grupos", "By how much does early mobilization shorten the time to walking?", "Em quanto a mobilização precoce encurta o tempo até caminhar?", "s5"),
    ("2.6", "When the grid fails: Markov chain Monte Carlo", "Quando a grade falha: Cadeia de Markov Monte Carlo", "How can the posterior be obtained when a grid is too large?", "Como obter a posteriori quando uma grade é grande demais?", "s6"),
    ("2.7", "Checking the chains", "Conferindo as cadeias", "Can the committee trust the draws of a sampler?", "O comitê pode confiar nos sorteios de um amostrador?", "s7"),
    ("2.8", "Modern samplers and software", "Amostradores modernos e programas", "Does the committee have to write its own sampler?", "O comitê precisa escrever o próprio amostrador?", None),
    ("2.9", "Does the model fit the data?", "O modelo se ajusta aos dados?", "Does the model describe the data?", "O modelo descreve os dados?", "s9"),
    ("2.10", "Is the difference large enough?", "A diferença é grande o bastante?", "Is the difference large enough to adopt early mobilization?", "A diferença é grande o bastante para adotar a mobilização precoce?", "s10"),
    ("2.11", "Bayes factors", "Fatores de Bayes", "Would a Bayes factor answer differently?", "Um fator de Bayes responderia de outro modo?", None),
    ("2.12", "What the report must state", "O que o relatório deve declarar", "What must the report state now that the posterior comes from a sampler?", "O que o relatório deve declarar agora que a posteriori vem de um amostrador?", "s12"),
    ("2.13", "What the committee can conclude", "O que o comitê pode concluir", "What can the committee conclude?", "O que o comitê pode concluir?", None),
]

NOTE_ONLY = {
    "2.8": R("⟦No calculation in this section. The book describes Hamiltonian Monte Carlo, the No-U-Turn sampler, and the software that implements them (Stan and PyMC). The Metropolis sampler written in Section 2.6 is the one used in this notebook, and the diagnostics of Section 2.7 apply to any sampler.|Sem cálculo nesta seção. O livro descreve o Monte Carlo hamiltoniano, o amostrador No-U-Turn e os programas que os implementam (Stan e PyMC). O amostrador de Metropolis escrito na Seção 2.6 é o usado neste caderno, e os diagnósticos da Seção 2.7 valem para qualquer amostrador.⟧"),
    "2.11": R("⟦No calculation in this section. The book explains why a Bayes factor is not used beyond that section: it compares exact equality with a difference, which is not the committee's question, and the posterior probabilities of Section 2.10 answer how large the difference is.|Sem cálculo nesta seção. O livro explica por que o fator de Bayes não é usado além daquela seção: ele compara a igualdade exata com uma diferença, que não é a pergunta do comitê, e as probabilidades a posteriori da Seção 2.10 respondem quão grande é a diferença.⟧"),
    "2.13": R("⟦No calculation in this section. The book gathers the answers in a table and states the conclusion with its limits, using the numbers printed in Sections 2.2 to 2.10 of this notebook.|Sem cálculo nesta seção. O livro reúne as respostas em uma tabela e declara a conclusão com seus limites, usando os números impressos nas Seções 2.2 a 2.10 deste caderno.⟧"),
}
EX = {}
EX[1] = ("Descriptives", "Descritivas", R('''
# 1. ⟦Mean, standard deviation and skewness of the days and of the log of the days, by group|Média, desvio padrão e assimetria dos dias e do logaritmo dos dias, por grupo⟧
for name, days in [("usual", usual_days), ("early", early_days)]:
    logs = np.log(days)
    print(name, ": ⟦days|dias⟧", round(days.mean(), 2), round(days.std(ddof=1), 2), round(stats.skew(days), 2), "| ⟦log|log⟧", round(logs.mean(), 3), round(logs.std(ddof=1), 3), round(stats.skew(logs), 2))
'''))
EX[2] = ("Reference prior for early mobilization", "Priori de referência para a mobilização precoce", R('''
# 1. ⟦With the reference prior the marginal posterior of mu is t with n - 1 degrees of freedom|Com a priori de referência a posteriori marginal de mu é t com n - 1 graus de liberdade⟧
t_dist = stats.t(len(early_log) - 1, early_log.mean(), early_log.std(ddof=1) / np.sqrt(len(early_log)))
print("⟦Scale:|Escala:⟧", round(early_log.std(ddof=1) / np.sqrt(len(early_log)), 3), "; ⟦95% interval for mu:|intervalo de 95% para mu:⟧", np.round(t_dist.interval(0.95), 3))
print("⟦Geometric mean:|Média geométrica:⟧", round(np.exp(early_log.mean()), 2), "; 95%:", np.round(np.exp(t_dist.interval(0.95)), 2))
'''))
EX[3] = ("The standard deviation on the grid", "O desvio padrão na grade", R('''
# 1. ⟦Marginal posterior of sigma for usual care from the grid of Section 2.4|Posteriori marginal de sigma no cuidado usual a partir da grade da Seção 2.4⟧
p_sigma = grids["usual"].sum(axis=0)
cdf_sigma = np.cumsum(p_sigma) - p_sigma / 2
print("⟦Mean:|Média:⟧", round((sigmas * p_sigma).sum(), 3), "; 95%:", round(np.interp(0.025, cdf_sigma, sigmas), 3), "⟦to|a⟧", round(np.interp(0.975, cdf_sigma, sigmas), 3))
'''))
EX[4] = ("A strongly informative prior", "Uma priori fortemente informativa", R('''
# 1. ⟦Prior mu ~ Normal(mean 2, sd 0.1) for usual care|Priori mu ~ Normal(média 2, dp 0,1) para o cuidado usual⟧
n = len(usual_log)
s1 = usual_log.sum()
s2 = (usual_log ** 2).sum()
mu_grid = mus[:, None]
sigma_grid = sigmas[None, :]
log_post = -n * np.log(sigma_grid) - (s2 - 2 * mu_grid * s1 + n * mu_grid ** 2) / (2 * sigma_grid ** 2) - 0.5 * ((mu_grid - 2) / 0.1) ** 2 - 0.5 * sigma_grid ** 2
post = np.exp(log_post - log_post.max())
p_mu = (post / post.sum()).sum(axis=1)
cdf = np.cumsum(p_mu) - p_mu / 2
print("⟦Posterior mean of mu:|Média a posteriori de mu:⟧", round((mus * p_mu).sum(), 3), "(⟦chapter prior: 2.194|priori do capítulo: 2,194⟧)")
print("⟦Geometric mean:|Média geométrica:⟧", round(np.exp((mus * p_mu).sum()), 2), "; 95%:", round(np.exp(np.interp(0.025, cdf, mus)), 2), "⟦to|a⟧", round(np.exp(np.interp(0.975, cdf, mus)), 2))
print("⟦Weight of the prior:|Peso da priori:⟧", round(100 / (100 + n / usual_log.var(ddof=1)), 3))
'''))
EX[5] = ("Probabilities of interest", "Probabilidades de interesse", R('''
# 1. ⟦P(geometric mean under early mobilization < 8 days) and P(ratio < 0.80), on the grids|P(média geométrica na mobilização precoce < 8 dias) e P(razão < 0,80), nas grades⟧
cdf_early_mu = np.cumsum(p_early) - p_early / 2
print("P(⟦geometric mean, early|média geométrica, precoce⟧ < 8) =", round(float(np.interp(np.log(8), mus, cdf_early_mu)), 3))
prob = 0
for i in range(len(mus)):
    prob = prob + p_usual[i] * np.interp(mus[i] + np.log(0.8), mus, cdf_early, left=0, right=1)
print("P(⟦ratio|razão⟧ < 0.80) =", round(prob, 3))
'''))
EX[6] = ("Metropolis for usual care", "Metropolis para o cuidado usual", R('''
# 1. ⟦Four chains of 3,000 iterations (1,000 of warm-up) for (mu, l) of usual care, with three steps|Quatro cadeias de 3.000 iterações (1.000 de aquecimento) para (mu, l) do cuidado usual, com três passos⟧
n = len(usual_log)
s1 = usual_log.sum()
s2 = (usual_log ** 2).sum()
starts2 = [[1.0, -1.5], [3.2, 0.5], [1.0, 0.5], [3.2, -1.5]]
for step in [0.005, 0.12, 2.0]:
    kept = []
    acceptance = []
    for c in range(4):
        rng = np.random.default_rng(70 + c)
        theta = np.array(starts2[c], float)
        sigma = np.exp(theta[1])
        current = -n * theta[1] - (s2 - 2 * theta[0] * s1 + n * theta[0] ** 2) / (2 * sigma ** 2) - 0.5 * (theta[0] - 2) ** 2 - 0.5 * sigma ** 2 + theta[1]
        path = np.empty((3000, 2))
        accepted = 0
        for iteration in range(3000):
            proposal = theta + rng.normal(0, step, 2)
            sigma = np.exp(proposal[1])
            new = -n * proposal[1] - (s2 - 2 * proposal[0] * s1 + n * proposal[0] ** 2) / (2 * sigma ** 2) - 0.5 * (proposal[0] - 2) ** 2 - 0.5 * sigma ** 2 + proposal[1]
            if np.log(rng.uniform()) < new - current:
                theta = proposal
                current = new
                accepted = accepted + 1
            path[iteration] = theta
        kept.append(path[1000:])
        acceptance.append(accepted / 3000)
    kept = np.array(kept)
    # 2. ⟦R-hat and effective sample size of mu and l|R-hat e tamanho amostral efetivo de mu e l⟧
    results = []
    for j in range(2):
        x = kept[:, :, j]
        half = x.shape[1] // 2
        halves = np.concatenate([x[:, :half], x[:, half:2 * half]], axis=0)
        m, length = halves.shape
        chain_means = halves.mean(axis=1)
        within = halves.var(axis=1, ddof=1).mean()
        var_plus = (length - 1) / length * within + chain_means.var(ddof=1)
        rhat = np.sqrt(var_plus / within)
        acov = np.zeros((m, length))
        for k in range(m):
            z = halves[k] - chain_means[k]
            f = np.fft.rfft(z, 2 * length)
            acov[k] = np.fft.irfft(f * np.conj(f))[:length] / length
        rho = 1 - (within - acov.mean(axis=0)) / var_plus
        rho[0] = 1.0
        pair_sums = []
        for t in range(0, length - 1, 2):
            pair = rho[t] + rho[t + 1]
            if pair < 0:
                break
            pair_sums.append(pair)
        pair_sums = np.minimum.accumulate(np.array(pair_sums))
        tau = max(-1 + 2 * pair_sums.sum(), 1 / np.log10(m * length))
        results.append((round(float(rhat), 3), round(float(m * length / tau), 1)))
    print("⟦step|passo⟧", step, ": ⟦acceptance rate|taxa de aceitação⟧", round(float(np.mean(acceptance)), 3), ", (R-hat, ESS) ⟦of mu and l:|de mu e l:⟧", results)
'''))
EX[8] = ("Multiplying by a constant", "Multiplicando por uma constante", R('''
# 1. ⟦The Metropolis ratio at two points, with and without a constant factor of 10 on the prior times the likelihood|A razão de Metropolis em dois pontos, com e sem um fator constante de 10 na priori vezes a verossimilhança⟧
point_a = np.array([2.2, np.log(0.48)])
point_b = np.array([2.0, np.log(0.50)])
n = len(usual_log)
s1 = usual_log.sum()
s2 = (usual_log ** 2).sum()
log_values = []
for point in [point_a, point_b]:
    sigma = np.exp(point[1])
    log_values.append(-n * point[1] - (s2 - 2 * point[0] * s1 + n * point[0] ** 2) / (2 * sigma ** 2) - 0.5 * (point[0] - 2) ** 2 - 0.5 * sigma ** 2 + point[1])
ratio_plain = np.exp(log_values[1] - log_values[0])
ratio_scaled = (10 * np.exp(log_values[1])) / (10 * np.exp(log_values[0]))
print("⟦Ratio without the constant:|Razão sem a constante:⟧", ratio_plain, "; ⟦with the constant:|com a constante:⟧", ratio_scaled)
'''))
EX[9] = ("Replicates for early mobilization", "Réplicas para a mobilização precoce", R('''
# 1. ⟦Replicate datasets of the 60 times under early mobilization from the two models (1,000 replicates each)|Conjuntos replicados dos 60 tempos na mobilização precoce dos dois modelos (1.000 réplicas cada)⟧
rng = np.random.default_rng(5)
n = len(early_days)
post = chains["short"][:, :, 2:].reshape(-1, 2)
index = rng.choice(len(post), 1000, replace=False)
sim_log = np.zeros((1000, n))
for r in range(1000):
    sim_log[r] = np.exp(rng.normal(post[index[r], 0], np.exp(post[index[r], 1]), n))
variance_draws = (n - 1) * early_days.var(ddof=1) / stats.chi2.rvs(n - 1, size=1000, random_state=rng)
mean_draws = rng.normal(early_days.mean(), np.sqrt(variance_draws / n))
sim_raw = rng.normal(mean_draws[:, None], np.sqrt(variance_draws)[:, None], (1000, n))
print("⟦Observed minimum and maximum:|Mínimo e máximo observados:⟧", early_days.min(), early_days.max())
for label, sim in [("⟦normal on days|normal nos dias⟧", sim_raw), ("⟦normal on log days|normal nos logaritmos dos dias⟧", sim_log)]:
    print(label, ": P(⟦min <= observed|mín <= observado⟧) =", round(float((sim.min(axis=1) <= early_days.min()).mean()), 3), ", P(⟦max >= observed|máx >= observado⟧) =", round(float((sim.max(axis=1) >= early_days.max()).mean()), 3), ", P(⟦a time <= 0|um tempo <= 0⟧) =", round(float((sim.min(axis=1) <= 0).mean()), 3))
    print("    ⟦median minimum and maximum:|mediana do mínimo e do máximo:⟧", round(float(np.median(sim.min(axis=1))), 1), round(float(np.median(sim.max(axis=1))), 1))
'''))
EX[10] = ("A narrower region", "Uma região mais estreita", R('''
# 1. ⟦Probabilities that the ratio is below 0.95, inside 0.95 to 1.05 and above 1.05, on the grids|Probabilidades de a razão estar abaixo de 0,95, dentro de 0,95 a 1,05 e acima de 1,05, nas grades⟧
probs = []
for c in [0.95, 1.05]:
    prob = 0
    for i in range(len(mus)):
        prob = prob + p_usual[i] * np.interp(mus[i] + np.log(c), mus, cdf_early, left=0, right=1)
    probs.append(prob)
print("⟦below|abaixo⟧", round(probs[0], 3), "; ⟦inside|dentro⟧", round(probs[1] - probs[0], 3), "; ⟦above|acima⟧", round(1 - probs[1], 3))
'''))
EX[11] = ("Only the first 20 patients", "Só os primeiros 20 pacientes", R('''
# 1. ⟦Posterior from the first 20 patients of each group (by patient_id) and the expected losses|Posteriori dos primeiros 20 pacientes de cada grupo (por patient_id) e as perdas esperadas⟧
first20 = df.sort_values("patient_id").groupby("group").head(20)
marginals20 = {}
rng = np.random.default_rng(3)
draws20 = {}
for name in ["usual", "early"]:
    y = np.log(first20[first20["group"] == name]["days"].to_numpy())
    n = len(y)
    s1 = y.sum()
    s2 = (y ** 2).sum()
    mu_grid = mus[:, None]
    sigma_grid = sigmas[None, :]
    log_post = -n * np.log(sigma_grid) - (s2 - 2 * mu_grid * s1 + n * mu_grid ** 2) / (2 * sigma_grid ** 2) - 0.5 * (mu_grid - 2) ** 2 - 0.5 * sigma_grid ** 2
    post = np.exp(log_post - log_post.max())
    post = post / post.sum()
    marginals20[name] = post.sum(axis=1)
    flat = post.ravel()
    index = rng.choice(flat.size, 200000, p=flat)
    row, column = np.unravel_index(index, post.shape)
    draws20[name] = mus[row] + rng.uniform(-1, 1, 200000) * (mus[1] - mus[0]) / 2
ratio20 = np.exp(draws20["early"] - draws20["usual"])
geometric20 = np.exp(draws20["usual"])
cdf20 = np.cumsum(marginals20["early"]) - marginals20["early"] / 2
prob = 0
for i in range(len(mus)):
    prob = prob + marginals20["usual"][i] * np.interp(mus[i] + np.log(0.9), mus, cdf20, left=0, right=1)
print("⟦Ratio: median|Razão: mediana⟧", round(float(np.median(ratio20)), 3), "; P(⟦ratio|razão⟧ < 1) =", round(float((ratio20 < 1).mean()), 3), "; P(⟦ratio|razão⟧ < 0.90) =", round(prob, 3))
print("⟦Expected loss of adopting:|Perda esperada de adotar:⟧", round(float((geometric20 * np.maximum(ratio20 - 1, 0)).mean()), 3), "; ⟦of keeping:|de manter:⟧", round(float((geometric20 * np.maximum(1 - ratio20, 0)).mean()), 3))
'''))
EX[12] = ("A weak report", "Um relatório fraco", None)
# exercise 7 is answered by the same cell as exercise 6 (the three steps); no separate code cell
EX[7] = ("Steps of the sampler (the cell of Exercise 6 runs the three steps)", "Passos do amostrador (a célula do Exercício 6 roda os três passos)", None)


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch02" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        if key is None:
            part_a.append(("md", NOTE_ONLY[num]))
            continue
        for k in (key if isinstance(key, list) else [key]):
            part_a.append(("code", C[k]))
    exs = []
    for k in range(1, 13):
        t_en, t_pt, code = EX[k]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((k, title, code, tex_to_md(items[k - 1], LANG)))
    return part_a, exs
