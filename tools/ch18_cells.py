"""All code cells of the Chapter 18 notebook (Part A by book section, and Part B): one cell each, reasoning as numbered comments, output as plain sentences.
Beginner-friendly Python: print with commas, round(), no f-strings; two helpers only (the design matrix of the seasonal regression and the negative binomial fit), because every section reuses them.
The case: weekly ED visits for influenza-like illness, 416 weeks (training weeks 1-364, test weeks 365-416); truth known by construction."""
from pathlib import Path
from common import R, LANG, tex_to_md, solutions

HEAD = R("""
# Chapter 18 · Time Series, Surveillance, and Forecasting: companion notebook
*Data Science and Artificial Intelligence in Health, Volume 2*

> **This notebook accompanies the book chapter; it does not reproduce it.** Definitions, derivations, and explanations are in the book. Here you run the calculations on the case and check the numbers. All data are **synthetic**.

**Part A** follows the chapter's case, weekly ED visits for influenza-like illness, through the network's questions. **Part B** gives the written solution and the code of each exercise.

## Part A. The case

**Data.** `data/ili_weekly.csv` has `week`, `week_start`, `week_of_year`, `visits`, and `holiday_week`. `data/ili_truth.csv` has the expected value of each week (`mu`) and the factors of the outbreak and of the level shift: it exists **by construction**; a real analyst never has it.

**Methods.** Decomposition (STL), autocorrelation, the negative binomial regression with seasonal terms, Holt-Winters, seasonal ARIMA, forecast evaluation (benchmarks, MASE, rolling origin, interval coverage), the interrupted time series, and surveillance (threshold, CUSUM, EWMA) are computed with `pandas`, `numpy`, `scipy`, and `statsmodels`. Run the cells in order.
""") if LANG == "en" else R("""
# Capítulo 18 · Séries Temporais, Vigilância e Previsão: caderno complementar
*Ciência de Dados e Inteligência Artificial em Saúde, Volume 2*

> **Este caderno acompanha o capítulo do livro; não o reproduz.** Definições, deduções e explicações estão no livro. Aqui você executa os cálculos do caso e confere os números. Todos os dados são **sintéticos**.

A **Parte A** percorre o caso do capítulo, visitas semanais ao PS por síndrome gripal, pelas perguntas da rede. A **Parte B** traz a solução escrita e o código de cada exercício.

## Parte A. O caso

**Dados.** `data/ili_weekly.csv` tem `week`, `week_start`, `week_of_year`, `visits` e `holiday_week`. `data/ili_truth.csv` tem o valor esperado de cada semana (`mu`) e os fatores do surto e da mudança de nível: existe **por construção**; um analista real nunca o tem.

**Métodos.** Decomposição (STL), autocorrelação, a regressão binomial negativa com termos sazonais, Holt-Winters, ARIMA sazonal, avaliação de previsões (referências simples, MASE, origem móvel, cobertura dos intervalos), a série temporal interrompida e a vigilância (limiar, CUSUM, EWMA) são calculados com `pandas`, `numpy`, `scipy` e `statsmodels`. Execute as células em ordem.
""")
FOOT = R("---\n*⟦Synthetic data (seed 19, `generate_data.py`). Teaching values only; nothing here describes a real surveillance system.|Dados sintéticos (semente 19, `generate_data.py`). Valores de ensino; nada aqui descreve um sistema real de vigilância.⟧*")

C = {}
C["load"] = R('''
# 1. ⟦Read the data and define the two helpers: the seasonal design matrix and the negative binomial fit|Leia os dados e defina os dois auxiliares: a matriz de desenho sazonal e o ajuste binomial negativo⟧
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.simplefilter("ignore")

d = pd.read_csv("data/ili_weekly.csv")
truth = pd.read_csv("data/ili_truth.csv")
n = len(d)
TRAIN_END = 364
train = d[d["week"] <= TRAIN_END]
test = d[d["week"] > TRAIN_END]
y_train = train["visits"].to_numpy(float)
y_test = test["visits"].to_numpy(float)
H = len(test)

def design(data, harmonics=2, shift=True):
    # constant, trend (years), annual sine and cosine terms, holiday weeks, week after the holiday, level shift from week 313
    X = pd.DataFrame({"const": 1.0, "t": data["week"].to_numpy() / 52.0}, index=data.index)
    for k in range(1, harmonics + 1):
        X["s" + str(k)] = np.sin(2 * np.pi * k * data["week"].to_numpy() / 52.18)
        X["c" + str(k)] = np.cos(2 * np.pi * k * data["week"].to_numpy() / 52.18)
    X["hol"] = data["holiday_week"].to_numpy()
    X["post"] = (data["week_of_year"].to_numpy() == 2).astype(float)
    if shift:
        X["shift"] = (data["week"].to_numpy() >= 313).astype(float)
    return X

def fit_nb(data, X):
    # dispersion from a Poisson fit (Pearson moment estimate), then the negative binomial regression
    pois = sm.GLM(data["visits"], X, family=sm.families.Poisson()).fit()
    alpha = max(((data["visits"] - pois.mu) ** 2 - pois.mu).sum() / (pois.mu ** 2).sum(), 1e-6)
    return sm.GLM(data["visits"], X, family=sm.families.NegativeBinomial(alpha=alpha)).fit(), alpha

def nb_upper(mu, alpha, level):
    # upper limit of a central interval of the negative binomial with mean mu and dispersion alpha
    size = 1 / alpha
    return stats.nbinom.ppf(1 - (1 - level) / 2, size, size / (size + mu))

def nb_lower(mu, alpha, level):
    size = 1 / alpha
    return stats.nbinom.ppf((1 - level) / 2, size, size / (size + mu))

# 2. ⟦Describe the series|Descreva a série⟧
print("⟦weeks, first and last start date:|semanas, primeira e última data de início:⟧", n, d["week_start"].iloc[0], d["week_start"].iloc[-1], "; ⟦mean, sd, min, max:|média, dp, mín, máx:⟧", round(d["visits"].mean(), 1), round(d["visits"].std(), 1), d["visits"].min(), d["visits"].max(), "; ⟦training, test weeks:|semanas de treino, teste:⟧", len(train), H)
''')
C["s2"] = R('''
# 1. ⟦Totals of the 52-week blocks, means by quarter of the year|Totais dos blocos de 52 semanas, médias por trimestre do ano⟧
blocks = d.groupby((d["week"] - 1) // 52)["visits"].sum()
print("⟦52-week block totals:|totais dos blocos de 52 semanas:⟧", blocks.tolist(), "; ⟦percent change:|variação percentual:⟧", np.round(blocks.pct_change().dropna().to_numpy() * 100, 1).tolist())
print("⟦mean visits by quarter of the year:|visitas médias por trimestre do ano:⟧", d.groupby(pd.cut(d["week_of_year"], [0, 13, 26, 39, 52]))["visits"].mean().round(1).tolist(), "; ⟦weeks 1-8, weeks 24-36:|semanas 1-8, semanas 24-36:⟧", round(d["visits"][d["week_of_year"] <= 8].mean(), 1), round(d["visits"][(d["week_of_year"] >= 24) & (d["week_of_year"] <= 36)].mean(), 1))

# 2. ⟦STL decomposition of the log of the training series, period 52, robust|Decomposição STL do log da série de treino, período 52, robusta⟧
stl = STL(np.log(y_train), period=52, robust=True).fit()
seasonal_by_week = np.array([stl.seasonal[i::52].mean() for i in range(52)])
log_var = np.log(y_train).var()
print("⟦seasonal range by week of the year, peak to trough ratio, peak week:|faixa sazonal por semana do ano, razão pico/vale, semana do pico:⟧", round(seasonal_by_week.max() - seasonal_by_week.min(), 3), round(np.exp(seasonal_by_week.max() - seasonal_by_week.min()), 2), int(np.argmax(seasonal_by_week) + 1))
print("⟦remainder sd; variance shares (seasonal, trend, remainder):|dp do resto; parcelas da variância (sazonal, tendência, resto):⟧", round(stl.resid.std(), 3), round(stl.seasonal.var() / log_var, 2), round(stl.trend.var() / log_var, 2), round(stl.resid.var() / log_var, 2))
slope = np.polyfit(np.arange(len(y_train)) / 52, stl.trend, 1)[0]
print("⟦log trend slope per year, in percent; mean log trend before and after the shift:|inclinação da tendência logarítmica por ano, em porcentagem; tendência logarítmica média antes e depois da mudança:⟧", round(slope, 4), round(100 * (np.exp(slope) - 1), 1), round(stl.trend[290:310].mean(), 3), round(stl.trend[330:360].mean(), 3))
''')
C["s3"] = R('''
# 1. ⟦Autocorrelations of the training series and of its seasonal difference|Autocorrelações da série de treino e de sua diferença sazonal⟧
a1 = acf(y_train, nlags=60)
p1 = pacf(y_train, nlags=5)
seasonal_diff = y_train[52:] - y_train[:-52]
a2 = acf(seasonal_diff, nlags=53)
print("⟦ACF lags 1, 2, 26, 52:|FAC defasagens 1, 2, 26, 52:⟧", round(a1[1], 3), round(a1[2], 3), round(a1[26], 3), round(a1[52], 3), "; ⟦PACF lags 1, 2:|FACP defasagens 1, 2:⟧", round(p1[1], 3), round(p1[2], 3), "; ⟦seasonal difference ACF lags 1, 52:|FAC da diferença sazonal defasagens 1, 52:⟧", round(a2[1], 3), round(a2[52], 3))

# 2. ⟦Augmented Dickey-Fuller tests|Testes de Dickey-Fuller aumentados⟧
for label, series in [("⟦series|série⟧", y_train), ("⟦first difference|primeira diferença⟧", np.diff(y_train)), ("⟦seasonal difference|diferença sazonal⟧", seasonal_diff), ("⟦seasonal and first|sazonal e primeira⟧", np.diff(seasonal_diff))]:
    res = adfuller(series, autolag="AIC")
    print(label, ": ⟦statistic, p value|estatística, valor p⟧", round(res[0], 2), round(res[1], 4))
''')
C["s4"] = R('''
# 1. ⟦Poisson and negative binomial regression on the training weeks|Regressão de Poisson e binomial negativa nas semanas de treino⟧
X_train = design(train)
poisson = sm.GLM(train["visits"], X_train, family=sm.families.Poisson()).fit()
nb, alpha = fit_nb(train, X_train)
print("⟦Poisson: shift rate ratio, Pearson chi2/df; se of the shift (Poisson, NB):|Poisson: razão de taxas da mudança, qui-quadrado de Pearson/gl; ep da mudança (Poisson, BN):⟧", round(np.exp(poisson.params["shift"]), 3), round(poisson.pearson_chi2 / poisson.df_resid, 2), round(poisson.bse["shift"], 4), round(nb.bse["shift"], 4))
print("⟦dispersion (true 1/60 = 0.0167); trend per year, in percent:|dispersão (verdadeira 1/60 = 0,0167); tendência por ano, em porcentagem:⟧", round(alpha, 4), round(nb.params["t"], 4), round(100 * (np.exp(nb.params["t"]) - 1), 1))
ci = np.exp(nb.conf_int().loc["shift"])
print("⟦shift rate ratio, interval (true 0.88); holiday, week after (true 0.90, 1.05):|razão de taxas da mudança, intervalo (verdadeira 0,88); fim de ano, semana seguinte (verdadeiro 0,90, 1,05):⟧", round(np.exp(nb.params["shift"]), 3), round(ci[0], 3), round(ci[1], 3), round(np.exp(nb.params["hol"]), 3), round(np.exp(nb.params["post"]), 3))
print("⟦harmonic coefficients:|coeficientes dos harmônicos:⟧", nb.params[["s1", "c1", "s2", "c2"]].round(3).to_dict())

# 2. ⟦Residual checks|Checagem dos resíduos⟧
resid = nb.resid_pearson
print("⟦Pearson residuals: mean, sd, ACF lags 1, 2; Ljung-Box p (10 lags):|resíduos de Pearson: média, dp, FAC defasagens 1, 2; Ljung-Box p (10 defasagens):⟧", round(resid.mean(), 3), round(resid.std(), 3), round(acf(resid, nlags=3)[1], 3), round(acf(resid, nlags=3)[2], 3), round(sm.stats.acorr_ljungbox(resid, lags=[10])["lb_pvalue"].iloc[0], 3))

# 3. ⟦Without the shift term; and standard errors that allow for autocorrelation|Sem o termo da mudança; e erros padrão que admitem autocorrelação⟧
nb_no, a_no = fit_nb(train, design(train, shift=False))
print("⟦AIC without and with the shift; trend without the shift (%/year):|AIC sem e com a mudança; tendência sem a mudança (%/ano):⟧", round(nb_no.aic, 1), round(nb.aic, 1), round(100 * (np.exp(nb_no.params["t"]) - 1), 1))
hac = sm.GLM(train["visits"], X_train, family=sm.families.NegativeBinomial(alpha=alpha)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
print("⟦shift with HAC standard errors: rate ratio, interval:|mudança com erros padrão HAC: razão de taxas, intervalo:⟧", round(np.exp(hac.params["shift"]), 3), np.round(np.exp(hac.conf_int().loc["shift"]).to_numpy(), 3))
''')
C["s5"] = R('''
# 1. ⟦Holt-Winters (damped additive trend, multiplicative seasonal, 52 weeks)|Holt-Winters (tendência aditiva amortecida, sazonal multiplicativo, 52 semanas)⟧
hw = ExponentialSmoothing(y_train, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=52, initialization_method="estimated").fit()
print("⟦smoothing constants level, trend, seasonal; damping:|constantes de suavização nível, tendência, sazonal; amortecimento:⟧", round(hw.params["smoothing_level"], 3), round(hw.params["smoothing_trend"], 3), round(hw.params["smoothing_seasonal"], 3), round(hw.params["damping_trend"], 3))

# 2. ⟦Seasonal ARIMA (1,0,1)(0,1,1) with period 52, on the log|ARIMA sazonal (1,0,1)(0,1,1) com período 52, no log⟧
sar = SARIMAX(np.log(y_train), order=(1, 0, 1), seasonal_order=(0, 1, 1, 52), trend="n").fit(disp=False, maxiter=100)
print("⟦autoregressive, moving average, seasonal moving average, variance:|autorregressivo, média móvel, média móvel sazonal, variância:⟧", np.round(sar.params, 3).tolist())
''')
C["s6"] = R('''
# 1. ⟦Forecasts of the 52 test weeks by each method|Previsões das 52 semanas de teste por cada método⟧
forecasts = {}
forecasts["naive"] = np.repeat(y_train[-1], H)
forecasts["seasonal naive"] = y_train[-52:]
forecasts["seasonal naive + drift"] = y_train[-52:] * (y_train[-52:].sum() / y_train[-104:-52].sum())
forecasts["Holt-Winters"] = hw.forecast(H)
forecasts["ARIMA"] = np.exp(sar.get_forecast(H).predicted_mean)
nb_forecast = nb.predict(design(test)).to_numpy()
forecasts["NB regression"] = nb_forecast
scale = np.mean(np.abs(y_train[52:] - y_train[:-52]))
no_outbreak = ~test["week"].between(395, 400).to_numpy()
for name, f in forecasts.items():
    f = np.asarray(f, float)
    print(name, ": MASE", round(np.mean(np.abs(y_test - f)) / scale, 3), ", MAE", round(np.mean(np.abs(y_test - f)), 1), ", RMSE", round(np.sqrt(np.mean((y_test - f) ** 2)), 1), ", ⟦without the outbreak: MASE, MAE|sem o surto: MASE, MAE⟧", round(np.mean(np.abs(y_test - f)[no_outbreak]) / scale, 3), round(np.mean(np.abs(y_test - f)[no_outbreak]), 1))
mu_test = truth["mu"][truth["week"] > TRAIN_END].to_numpy()
print("⟦mean of the 52 weeks: NB forecast, truth, observed, seasonal naive:|média das 52 semanas: previsão BN, verdade, observada, ingênua sazonal:⟧", round(nb_forecast.mean(), 1), round(mu_test.mean(), 1), round(y_test.mean(), 1), round(forecasts["seasonal naive"].mean(), 1))

# 2. ⟦Prediction intervals and their coverage|Intervalos de predição e sua cobertura⟧
for level in [0.80, 0.95]:
    lo = nb_lower(nb_forecast, alpha, level)
    hi = nb_upper(nb_forecast, alpha, level)
    inside = (y_test >= lo) & (y_test <= hi)
    print("⟦NB interval|intervalo BN⟧", level, ": ⟦coverage all weeks, without the outbreak, mean width:|cobertura todas as semanas, sem o surto, largura média:⟧", round(inside.mean(), 3), round(inside[no_outbreak].mean(), 3), round((hi - lo).mean(), 1))
ci_sar = np.exp(sar.get_forecast(H).conf_int(alpha=0.05))
in_sar = (y_test >= ci_sar[:, 0]) & (y_test <= ci_sar[:, 1])
sd_hw = (y_train - hw.fittedvalues).std()
in_hw = np.abs(y_test - np.asarray(forecasts["Holt-Winters"], float)) <= 1.96 * sd_hw
print("⟦ARIMA 95%: coverage, without the outbreak, mean width; Holt-Winters Gaussian 95%: coverage, without the outbreak:|ARIMA 95%: cobertura, sem o surto, largura média; Holt-Winters gaussiano 95%: cobertura, sem o surto:⟧", round(in_sar.mean(), 3), round(in_sar[no_outbreak].mean(), 3), round((ci_sar[:, 1] - ci_sar[:, 0]).mean(), 1), round(in_hw.mean(), 3), round(in_hw[no_outbreak].mean(), 3))

# 3. ⟦Rolling origin: refit the regression at each origin 364 to 398; absolute error at 1, 4, 12 weeks|Origem móvel: reajuste a regressão em cada origem de 364 a 398; erro absoluto em 1, 4, 12 semanas⟧
errors = {1: [[], []], 4: [[], []], 12: [[], []]}
for origin in range(364, 399):
    data_o = d[d["week"] <= origin]
    model_o, alpha_o = fit_nb(data_o, design(data_o))
    for h in [1, 4, 12]:
        row = d[d["week"] == origin + h]
        pred = model_o.predict(design(row)).to_numpy()[0]
        errors[h][0].append(abs(row["visits"].iloc[0] - pred))
        errors[h][1].append(abs(row["visits"].iloc[0] - d[d["week"] == origin + h - 52]["visits"].iloc[0]))
for h in [1, 4, 12]:
    print("⟦horizon|horizonte⟧", h, ": n", len(errors[h][0]), ", MAE ⟦regression, seasonal naive, ratio:|regressão, ingênua sazonal, razão:⟧", round(np.mean(errors[h][0]), 1), round(np.mean(errors[h][1]), 1), round(np.mean(errors[h][0]) / np.mean(errors[h][1]), 2))
''')
C["s7"] = R('''
# 1. ⟦Interrupted time series: the shift with weeks 1-394, with all weeks, and with the training weeks|Série temporal interrompida: a mudança com as semanas 1-394, com todas as semanas e com as semanas de treino⟧
for label, data_ in [("⟦weeks 1-394|semanas 1-394⟧", d[d["week"] <= 394]), ("⟦all 416 weeks, no outbreak term|todas as 416 semanas, sem termo do surto⟧", d), ("⟦training weeks 1-364|semanas de treino 1-364⟧", train)]:
    model_, alpha_ = fit_nb(data_, design(data_))
    ci_ = np.exp(model_.conf_int().loc["shift"])
    print(label, ": ⟦rate ratio, interval (true 0.88):|razão de taxas, intervalo (verdadeira 0,88):⟧", round(np.exp(model_.params["shift"]), 3), round(ci_[0], 3), round(ci_[1], 3))

# 2. ⟦The counterfactual without the clinic, weeks 313-394|O contrafactual sem a clínica, semanas 313-394⟧
d394 = d[d["week"] <= 394]
m394, a394 = fit_nb(d394, design(d394))
X_cf = design(d394)
X_cf["shift"] = 0.0
observed = d394["visits"][d394["week"] >= 313].sum()
expected_without = m394.predict(X_cf)[d394["week"] >= 313].sum()
print("⟦weeks 313-394: observed visits, expected without the clinic, difference in percent:|semanas 313-394: visitas observadas, esperadas sem a clínica, diferença em porcentagem:⟧", int(observed), round(expected_without), round(100 * (observed / expected_without - 1), 1))
''')
C["s8"] = R('''
# 1. ⟦Weekly threshold: baseline fitted to the weeks up to 9 weeks earlier; alarm if the count exceeds the 97.5th percentile|Limiar semanal: linha de base ajustada às semanas até 9 semanas antes; alarme se a contagem excede o percentil 97,5⟧
expected = []
threshold = []
alphas = []
for week in range(365, 417):
    data_w = d[d["week"] <= week - 9]
    model_w, alpha_w = fit_nb(data_w, design(data_w))
    row = d[d["week"] == week]
    mu_w = model_w.predict(design(row)).to_numpy()[0]
    expected.append(mu_w)
    alphas.append(alpha_w)
    threshold.append(nb_upper(np.array([mu_w]), alpha_w, 0.95)[0])
expected = np.array(expected)
threshold = np.array(threshold)
alarm = y_test > threshold
weeks_test = test["week"].to_numpy()
outbreak = (weeks_test >= 395) & (weeks_test <= 400)
print("⟦alarms: total, in the outbreak weeks, weeks; outside the outbreak, false alarm rate:|alarmes: total, nas semanas do surto, semanas; fora do surto, taxa de falsos alarmes:⟧", int(alarm.sum()), int(alarm[outbreak].sum()), weeks_test[alarm & outbreak].tolist(), int(alarm[~outbreak].sum()), round(alarm[~outbreak].mean(), 3), "; ⟦false alarm weeks:|semanas de falso alarme:⟧", weeks_test[alarm & ~outbreak].tolist())
print("⟦observed over expected in the outbreak weeks:|observado sobre esperado nas semanas do surto:⟧", np.round(y_test[outbreak] / expected[outbreak], 2).tolist())

# 2. ⟦False alarm rate over weeks 209-364 (no outbreak)|Taxa de falsos alarmes nas semanas 209-364 (sem surto)⟧
false_alarms = []
for week in range(209, 365):
    data_w = d[d["week"] <= week - 9]
    model_w, alpha_w = fit_nb(data_w, design(data_w))
    row = d[d["week"] == week]
    mu_w = model_w.predict(design(row)).to_numpy()[0]
    false_alarms.append(row["visits"].iloc[0] > nb_upper(np.array([mu_w]), alpha_w, 0.95)[0])
print("⟦false alarm rate, weeks 209-364 (nominal 0.025):|taxa de falsos alarmes, semanas 209-364 (nominal 0,025):⟧", round(np.mean(false_alarms), 3), sum(false_alarms), "⟦of|de⟧", len(false_alarms))

# 3. ⟦Standardized residuals, CUSUM (k = 0.5, h = 4) with and without reset, EWMA (lambda = 0.2, limit 3 sd)|Resíduos padronizados, CUSUM (k = 0,5, h = 4) com e sem reinício, EWMA (lambda = 0,2, limite 3 dp)⟧
alpha_last = alpha
z = (y_test - expected) / np.sqrt(expected + alpha_last * expected ** 2)
print("⟦z outside the outbreak: mean, sd; in the outbreak:|z fora do surto: média, dp; no surto:⟧", round(z[~outbreak].mean(), 3), round(z[~outbreak].std(), 3), np.round(z[outbreak], 2).tolist())
S = 0.0
signals = []
for value in z:
    S = max(0.0, S + value - 0.5)
    signals.append(S > 4)
    if S > 4:
        S = 0.0
signals = np.array(signals)
S = 0.0
no_reset = 0
for value in z:
    S = max(0.0, S + value - 0.5)
    if S > 4:
        no_reset = no_reset + 1
print("⟦CUSUM with reset: signal weeks; outside the outbreak; without reset: number of signal weeks:|CUSUM com reinício: semanas de sinal; fora do surto; sem reinício: número de semanas de sinal:⟧", weeks_test[signals].tolist(), weeks_test[signals & ~outbreak].tolist(), no_reset)
E = 0.0
ewma = []
for value in z:
    E = 0.2 * value + 0.8 * E
    ewma.append(E)
ewma = np.array(ewma)
limit = 3 * np.sqrt(0.2 / 1.8)
print("⟦EWMA limit; signal weeks; outside the outbreak:|limite do EWMA; semanas de sinal; fora do surto:⟧", round(limit, 3), weeks_test[ewma > limit].tolist(), weeks_test[(ewma > limit) & ~outbreak].tolist())

# 4. ⟦Average run length of the CUSUM under independent standard normal residuals|Comprimento médio de corrida do CUSUM sob resíduos normais padrão independentes⟧
rng = np.random.default_rng(1)
runs = []
for r in range(2000):
    S = 0.0
    t = 0
    while S <= 4.0 and t < 5000:
        t = t + 1
        S = max(0.0, S + rng.normal() - 0.5)
    runs.append(t)
print("⟦average run length (weeks):|comprimento médio de corrida (semanas):⟧", round(np.mean(runs)))
''')
C["s9"] = R('''
# 1. ⟦Forecast of weeks 417-428 with the baseline fitted to weeks 1-394|Previsão das semanas 417-428 com a linha de base ajustada às semanas 1-394⟧
d_base = d[d["week"] <= 394]
m_base, a_base = fit_nb(d_base, design(d_base))
future = pd.DataFrame({"week": np.arange(417, 429)})
future["week_start"] = (pd.Timestamp("2018-01-01") + pd.to_timedelta((future["week"] - 1) * 7, unit="D")).dt.strftime("%Y-%m-%d")
future["week_of_year"] = np.minimum((pd.to_datetime(future["week_start"]).dt.dayofyear.to_numpy() - 1) // 7 + 1, 52)
future["holiday_week"] = ((future["week_of_year"] == 52) | (future["week_of_year"] == 1)).astype(int)
mu_future = m_base.predict(design(future)).to_numpy()
upper95 = nb_upper(mu_future, a_base, 0.95)
print("⟦expected visits, weeks 417-428:|visitas esperadas, semanas 417-428:⟧", np.round(mu_future).astype(int).tolist(), "\\n⟦95% upper limits:|limites superiores de 95%:⟧", upper95.astype(int).tolist(), "\\n⟦weeks above 300 expected:|semanas com mais de 300 esperadas:⟧", int((mu_future > 300).sum()))

# 2. ⟦Probability of exceeding 400 visits|Probabilidade de exceder 400 visitas⟧
size = 1 / a_base
p_exceed = 1 - stats.nbinom.cdf(400, size, size / (size + mu_future))
print("⟦probability of more than 400, by week:|probabilidade de mais de 400, por semana:⟧", np.round(p_exceed, 3).tolist(), "\\n⟦expected number of weeks over 400; probability of at least one:|número esperado de semanas acima de 400; probabilidade de pelo menos uma:⟧", round(p_exceed.sum(), 2), round(1 - np.prod(1 - p_exceed), 2))
''')
C["s10"] = R('''
# 1. ⟦The summary of the report|O resumo do relatório⟧
print("⟦clinic effect (rate ratio, 95% interval); true 0.88:|efeito da clínica (razão de taxas, intervalo de 95%); verdadeiro 0,88:⟧", round(np.exp(nb.params["shift"]), 3), round(ci[0], 3), round(ci[1], 3))
print("⟦MASE of the NB regression, Holt-Winters, ARIMA, seasonal naive:|MASE da regressão BN, Holt-Winters, ARIMA, ingênua sazonal:⟧", [round(float(np.mean(np.abs(y_test - np.asarray(forecasts[k], float))) / scale), 2) for k in ["NB regression", "Holt-Winters", "ARIMA", "seasonal naive"]])
print("⟦alarms in the 6 outbreak weeks; false alarms in 46 weeks; planning: mean of weeks 421-428, mean upper limit:|alarmes nas 6 semanas do surto; falsos alarmes em 46 semanas; planejamento: média das semanas 421-428, limite superior médio:⟧", int(alarm[outbreak].sum()), int(alarm[~outbreak].sum()), round(mu_future[4:].mean()), round(upper95[4:].mean()))

# 2. ⟦Quantities quoted in the chapter that are not printed above (Sections 18.2, 18.4, 18.5, 18.6, 18.7)|Quantidades citadas no capítulo que não foram impressas acima (Seções 18.2, 18.4, 18.5, 18.6, 18.7)⟧
from scipy.stats import norm
res_t, a_t = fit_nb(train, design(train))
ci_t = res_t.conf_int()
for nm_ in ["t", "hol", "post", "shift"]:
    print("⟦coefficient; rate ratio; 95% interval:|coeficiente; razão de taxas; intervalo de 95%:⟧", nm_, round(res_t.params[nm_], 4), round(np.exp(res_t.params[nm_]), 3), round(np.exp(ci_t.loc[nm_, 0]), 3), round(np.exp(ci_t.loc[nm_, 1]), 3))
winter = train["visits"][train["week_of_year"] <= 8].mean()
summer = train["visits"][(train["week_of_year"] >= 24) & (train["week_of_year"] <= 36)].mean()
print("⟦training weeks: winter mean; summer mean; ratio:|semanas de treino: média do inverno; média do verão; razão:⟧", round(winter), round(summer), round(winter / summer, 2))
for lab_, Xj in [("with clinic term", design(train)), ("without clinic term", design(train, shift=False))]:
    print("⟦joint maximum-likelihood AIC:|AIC por máxima verossimilhança conjunta:⟧", lab_, round(sm.NegativeBinomial(train["visits"], Xj).fit(disp=0, maxiter=500).aic, 1))
def mase_(f):
    return np.mean(np.abs(y_test - f)) / np.mean(np.abs(y_train[52:] - y_train[:-52]))
f_sn = d["visits"].shift(52).to_numpy()[TRAIN_END:]
f_reg = res_t.predict(design(test)).to_numpy()
f_nosh = fit_nb(train, design(train, shift=False))[0].predict(design(test, shift=False)).to_numpy()
print("⟦MASE: seasonal naive; regression; without the clinic term; share of the improvement due to the clinic term (%):|MASE: ingênua sazonal; regressão; sem o termo da clínica; parcela da melhora devida ao termo da clínica (%):⟧", round(mase_(f_sn), 3), round(mase_(f_reg), 3), round(mase_(f_nosh), 3), round(100 * (mase_(f_nosh) - mase_(f_reg)) / (mase_(f_sn) - mase_(f_reg)), 1))
out_ = test["week"].between(395, 400).to_numpy()
mu_true = truth["mu"].to_numpy()[TRAIN_END:]
print("⟦test weeks without the outbreak: mean forecast; true mean by construction:|semanas de teste sem o surto: previsão média; média verdadeira por construção:⟧", round(f_reg[~out_].mean(), 1), round(mu_true[~out_].mean(), 1))
dd_ = d[~d["week"].between(395, 400)]
rr_, _ = fit_nb(dd_, design(dd_))
cc_ = rr_.conf_int()
print("⟦clinic rate ratio without the six outbreak weeks; interval:|razão de taxas da clínica sem as seis semanas do surto; intervalo:⟧", round(np.exp(rr_.params["shift"]), 3), round(np.exp(cc_.loc["shift", 0]), 3), round(np.exp(cc_.loc["shift", 1]), 3))
stl_ = STL(np.log(y_train), period=52, robust=True).fit()
wk_ = np.arange(1, len(stl_.trend) + 1)
print("⟦STL trend: peak week; average growth over the 364 training weeks (% a year):|tendência STL: semana do pico; crescimento médio nas 364 semanas de treino (% ao ano):⟧", int(wk_[np.argmax(stl_.trend)]), round(100 * (np.exp(np.polyfit(wk_, stl_.trend, 1)[0] * 52) - 1), 2))
def cusum_arl(k=0.5, h=4.0, m=400):
    w = h / (m - 0.5)
    x = np.arange(m) * w
    R_ = np.zeros((m, m))
    for i_, xi in enumerate(x):
        R_[i_, 0] = norm.cdf(0.5 * w - xi + k)
        for j_ in range(1, m):
            R_[i_, j_] = norm.cdf((j_ + 0.5) * w - xi + k) - norm.cdf((j_ - 0.5) * w - xi + k)
    return np.linalg.solve(np.eye(m) - R_, np.ones(m))[0]
print("⟦CUSUM (k=0.5, h=4) average run length for N(0,1) residuals, Markov chain approximation (weeks):|CUSUM (k=0,5, h=4): comprimento médio de corrida para resíduos N(0,1), aproximação por cadeia de Markov (semanas):⟧", round(cusum_arl(), 1))
''')

EX = {}
def ex(k_, en, pt, code): EX[k_] = (en, pt, R(code))
ex(1, "Describing the series", "Descrevendo a série", '''
# 1. ⟦Weeks, mean, sd, range, block totals (cells of Sections 18.1 and 18.2)|Semanas, média, dp, faixa, totais dos blocos (células das Seções 18.1 e 18.2)⟧
print(n, round(d["visits"].mean(), 1), round(d["visits"].std(), 1), d["visits"].min(), d["visits"].max(), blocks.tolist())
''')
ex(2, "STL decomposition", "Decomposição STL", '''
# 1. ⟦Seasonal range, shares of the variance, peak week, trend|Faixa sazonal, parcelas da variância, semana do pico, tendência⟧
print(round(seasonal_by_week.max() - seasonal_by_week.min(), 3), round(stl.seasonal.var() / log_var, 2), round(stl.trend.var() / log_var, 2), round(stl.resid.var() / log_var, 2), int(np.argmax(seasonal_by_week) + 1), round(stl.trend[290:310].mean(), 3), round(stl.trend[330:360].mean(), 3))
''')
ex(3, "Autocorrelations", "Autocorrelações", '''
# 1. ⟦ACF, PACF, and the seasonal difference|FAC, FACP e a diferença sazonal⟧
print(round(a1[1], 3), round(a1[2], 3), round(a1[26], 3), round(a1[52], 3), round(p1[1], 3), round(p1[2], 3), round(a2[1], 3), round(a2[52], 3))
''')
ex(4, "Dickey-Fuller tests", "Testes de Dickey-Fuller", '''
# 1. ⟦Statistics and p values of the four versions|Estatísticas e valores p das quatro versões⟧
for series in [y_train, np.diff(y_train), seasonal_diff, np.diff(seasonal_diff)]:
    res = adfuller(series, autolag="AIC")
    print(round(res[0], 2), round(res[1], 4))
''')
ex(5, "Poisson regression and overdispersion", "Regressão de Poisson e superdispersão", '''
# 1. ⟦Poisson shift, Pearson statistic over the degrees of freedom, standard errors|Mudança de Poisson, estatística de Pearson sobre os graus de liberdade, erros padrão⟧
print(round(np.exp(poisson.params["shift"]), 3), round(poisson.pearson_chi2 / poisson.df_resid, 2), round(poisson.bse["shift"], 4), round(nb.bse["shift"], 4))
''')
ex(6, "Negative binomial regression", "Regressão binomial negativa", '''
# 1. ⟦Dispersion, trend, shift, holiday terms|Dispersão, tendência, mudança, termos de fim de ano⟧
print(round(alpha, 4), round(nb.params["t"], 4), round(np.exp(nb.params["shift"]), 3), round(ci[0], 3), round(ci[1], 3), round(np.exp(nb.params["hol"]), 3), round(np.exp(nb.params["post"]), 3), nb.params[["s1", "c1", "s2", "c2"]].round(3).to_dict())
''')
ex(7, "Residual checks", "Checagem dos resíduos", '''
# 1. ⟦Mean, sd, autocorrelation, Ljung-Box|Média, dp, autocorrelação, Ljung-Box⟧
print(round(resid.mean(), 3), round(resid.std(), 3), round(acf(resid, nlags=3)[1], 3), round(acf(resid, nlags=3)[2], 3), round(sm.stats.acorr_ljungbox(resid, lags=[10])["lb_pvalue"].iloc[0], 3))
''')
ex(8, "Without the shift; robust standard errors", "Sem a mudança; erros padrão robustos", '''
# 1. ⟦AIC, trend without the shift, interval with HAC standard errors|AIC, tendência sem a mudança, intervalo com erros padrão HAC⟧
print(round(nb_no.aic, 1), round(nb.aic, 1), round(100 * (np.exp(nb_no.params["t"]) - 1), 1), np.round(np.exp(hac.conf_int().loc["shift"]).to_numpy(), 3))
''')
ex(9, "Benchmark forecasts", "Previsões de referência", '''
# 1. ⟦MASE, MAE, RMSE of the three benchmarks|MASE, MAE, RMSE das três referências⟧
for name in ["naive", "seasonal naive", "seasonal naive + drift"]:
    f = np.asarray(forecasts[name], float)
    print(name, round(np.mean(np.abs(y_test - f)) / scale, 3), round(np.mean(np.abs(y_test - f)), 1), round(np.sqrt(np.mean((y_test - f) ** 2)), 1))
''')
ex(10, "Holt-Winters and ARIMA", "Holt-Winters e ARIMA", '''
# 1. ⟦Constants, parameters, and errors|Constantes, parâmetros e erros⟧
print(round(hw.params["smoothing_level"], 3), round(hw.params["damping_trend"], 3), np.round(sar.params, 3).tolist())
for name in ["Holt-Winters", "ARIMA"]:
    f = np.asarray(forecasts[name], float)
    print(name, round(np.mean(np.abs(y_test - f)) / scale, 3), round(np.mean(np.abs(y_test - f)), 1), round(np.sqrt(np.mean((y_test - f) ** 2)), 1))
''')
ex(11, "Regression forecast", "Previsão da regressão", '''
# 1. ⟦Errors with and without the outbreak, means against the truth|Erros com e sem o surto, médias contra a verdade⟧
f = forecasts["NB regression"]
print(round(np.mean(np.abs(y_test - f)) / scale, 3), round(np.mean(np.abs(y_test - f)[no_outbreak]) / scale, 3), round(f.mean(), 1), round(mu_test.mean(), 1), round(y_test.mean(), 1))
''')
ex(12, "Coverage of the prediction intervals", "Cobertura dos intervalos de predição", '''
# 1. ⟦Coverage of the NB, ARIMA and Holt-Winters intervals|Cobertura dos intervalos BN, ARIMA e Holt-Winters⟧
for level in [0.80, 0.95]:
    inside = (y_test >= nb_lower(nb_forecast, alpha, level)) & (y_test <= nb_upper(nb_forecast, alpha, level))
    print(level, round(inside.mean(), 3), round(inside[no_outbreak].mean(), 3))
print(round(in_sar.mean(), 3), round(in_sar[no_outbreak].mean(), 3), round(in_hw.mean(), 3), round(in_hw[no_outbreak].mean(), 3))
''')
ex(13, "Rolling origin", "Origem móvel", '''
# 1. ⟦MAE by horizon (cell of Section 18.6)|MAE por horizonte (célula da Seção 18.6)⟧
for h in [1, 4, 12]:
    print(h, len(errors[h][0]), round(np.mean(errors[h][0]), 1), round(np.mean(errors[h][1]), 1), round(np.mean(errors[h][0]) / np.mean(errors[h][1]), 2))
''')
ex(14, "The shift and the counterfactual", "A mudança e o contrafactual", '''
# 1. ⟦Observed and expected visits in weeks 313-394 (cell of Section 18.7)|Visitas observadas e esperadas nas semanas 313-394 (célula da Seção 18.7)⟧
print(int(observed), round(expected_without), round(100 * (observed / expected_without - 1), 1), round(np.exp(m394.params["shift"]), 3))
''')
ex(15, "Threshold alarms", "Alarmes por limiar", '''
# 1. ⟦Alarms, false alarm rates, observed over expected (cell of Section 18.8)|Alarmes, taxas de falsos alarmes, observado sobre esperado (célula da Seção 18.8)⟧
print(int(alarm.sum()), weeks_test[alarm].tolist(), round(alarm[~outbreak].mean(), 3), round(np.mean(false_alarms), 3), np.round(y_test[outbreak] / expected[outbreak], 2).tolist())
''')
ex(16, "CUSUM and EWMA", "CUSUM e EWMA", '''
# 1. ⟦CUSUM and EWMA signal weeks|Semanas de sinal do CUSUM e do EWMA⟧
print(weeks_test[signals].tolist(), no_reset, round(limit, 3), weeks_test[ewma > limit].tolist())
''')
ex(17, "Average run length", "Comprimento médio de corrida", '''
# 1. ⟦Average run length of the CUSUM|Comprimento médio de corrida do CUSUM⟧
print(round(np.mean(runs)), round(np.median(runs)))
''')
ex(18, "Planning forecast", "Previsão para o planejamento", '''
# 1. ⟦Forecast, upper limits, probabilities of exceeding 400|Previsão, limites superiores, probabilidades de exceder 400⟧
print(np.round(mu_future).astype(int).tolist(), upper95.astype(int).tolist(), np.round(p_exceed, 3).tolist(), round(p_exceed.sum(), 2), round(1 - np.prod(1 - p_exceed), 2))
''')

SECTIONS = [
    ("18.1", "Introduction", "Introdução", "The network asks the following questions; the data are read below.", "A rede faz as seguintes perguntas; os dados são lidos abaixo.", "load"),
    ("18.2", "Trend, seasonality, and noise", "Tendência, sazonalidade e ruído", "What does the series consist of?", "De que se compõe a série?", "s2"),
    ("18.3", "Autocorrelation and stationarity", "Autocorrelação e estacionariedade", "How correlated are the weeks?", "Quão correlacionadas são as semanas?", "s3"),
    ("18.4", "A regression for counts", "Uma regressão para contagens", "Can a regression for counts describe the series?", "Uma regressão para contagens pode descrever a série?", "s4"),
    ("18.5", "Exponential smoothing and ARIMA", "Suavização exponencial e ARIMA", "Which forecasting method is best?", "Qual método de previsão é o melhor?", "s5"),
    ("18.6", "Evaluating forecasts", "Avaliar previsões", "How should forecasts be evaluated?", "Como as previsões devem ser avaliadas?", "s6"),
    ("18.7", "Did the clinic reduce the visits?", "A clínica reduziu as visitas?", "What is the effect of the clinic?", "Qual é o efeito da clínica?", "s7"),
    ("18.8", "Surveillance: detecting an outbreak", "Vigilância: detectar um surto", "How should the count be monitored?", "Como a contagem deve ser monitorada?", "s8"),
    ("18.9", "Planning the next three months", "Planejar os próximos três meses", "What should be planned?", "O que planejar?", "s9"),
    ("18.10", "Reporting", "Relato", "What must the report state?", "O que o relatório deve informar?", "s10"),
]


def cells(lang_unused=None):
    here = Path(__file__).resolve().parents[1]
    sol_file = here / "chapters" / "ch18" / ("solutions.tex" if LANG == "en" else "solutions_pt.tex")
    items = solutions(sol_file)
    part_a = []
    for num, t_en, t_pt, q_en, q_pt, key in SECTIONS:
        part_a.append(("md", R("### %s ⟦%s|%s⟧\n\n*⟦%s|%s⟧*" % (num, t_en, t_pt, q_en, q_pt))))
        part_a.append(("code", C[key]))
    exs = []
    for n_ in range(1, 19):
        t_en, t_pt, code = EX[n_]
        title = t_en if LANG == "en" else (t_pt or t_en)
        exs.append((n_, title, code, tex_to_md(items[n_ - 1], LANG)))
    return part_a, exs
