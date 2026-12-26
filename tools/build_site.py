"""Execute every chapter notebook of this repository and export it to docs/<chapter>.html, then rebuild docs/index.html.

Run from the repository root:  python tools/build_site.py
"""
from pathlib import Path
import html
import re
import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LANG = (Path(__file__).resolve().parent / "LANG").read_text().strip()

ALL = [
    ("ch01_en", "en", "Chapter 1", "Bayesian Inference: Prior, Likelihood, and Posterior",
     "Case: a hospital committee decides whether to keep a reduced-dose anticoagulant protocol for adults 75 or older, from 80 patients and the register of another hospital on the same protocol, 400 patients.", "chapters/ch01/ch01_bayesian_inference_en.ipynb"),
    ("ch02_en", "en", "Chapter 2", "Bayesian Models and Computation",
     "Case: a rehabilitation unit compares early mobilization with usual care after hip fracture surgery in 120 patients, with a grid and a Metropolis sampler.", "chapters/ch02/ch02_bayesian_models_computation_en.ipynb"),
    ("ch03_en", "en", "Chapter 3", "Simple and Multiple Linear Regression",
     "Case: a bone health clinic describes lumbar spine bone density in 360 postmenopausal women by age, body mass index, smoking, and activity, with least squares, intervals, nested models, and collinearity.", "chapters/ch03/ch03_linear_regression_en.ipynb"),
    ("ch04_en", "en", "Chapter 4", "Regression Diagnostics, Interaction, and Variable Selection",
     "Case: a lipid clinic models serum triglycerides in 421 adults, with residual diagnostics, influence, the log scale, a squared term, an interaction, robust standard errors, and variable selection.", "chapters/ch04/ch04_regression_diagnostics_en.ipynb"),
    ("ch05_en", "en", "Chapter 5", "Logistic Regression",
     "Case: a hospital follows 30-day readmission after a COPD exacerbation in 1,400 patients, with maximum likelihood, odds ratios, non-collapsibility, calibration in a new year of patients, separation, and case-control sampling.", "chapters/ch05/ch05_logistic_regression_en.ipynb"),
    ("ch06_en", "en", "Chapter 6", "Ordinal, Multinomial, and Count Regression",
     "Case: a stroke rehabilitation unit models the Rankin score at discharge, the discharge destination, and falls during the stay in 900 patients, with proportional-odds, multinomial, Poisson, and negative binomial models.", "chapters/ch06/ch06_ordinal_count_regression_en.ipynb"),
    ("ch07_en", "en", "Chapter 7", "Survival Analysis: Kaplan-Meier and the Log-Rank Test",
     "Case: a pediatric nephrology unit compares 8 and 12 weeks of prednisolone by the time to first relapse in 260 children, with censoring, Kaplan-Meier curves, Greenwood intervals, restricted mean survival time, and the log-rank test.", "chapters/ch07/ch07_survival_km_logrank_en.ipynb"),
    ("ch08_en", "en", "Chapter 8", "The Cox Proportional-Hazards Model",
     "Case: a pediatric hospital models the time to the first catheter-related bloodstream infection in 600 central venous catheters, with the Cox model, Schoenfeld residuals, a Weibull model, competing risks, and immortal time bias.", "chapters/ch08/ch08_cox_proportional_hazards_en.ipynb"),
    ("ch10_en", "en", "Chapter 10", "Multilevel and Clustered Data",
     "Case: a primary care network of 30 clinics, 15 of which start a nurse-led diabetes program, with the intraclass correlation, the design effect, cluster-robust errors, random-intercept and random-slope models, shrinkage, GEE, a cluster-randomized trial, and the ecological fallacy.", "chapters/ch10/ch10_multilevel_clustered_data_en.ipynb"),
    ("ch12_en", "en", "Chapter 12", "Systematic Reviews and Meta-Analysis",
     "Case: 24 randomized trials of probiotics against antibiotic-associated diarrhea in children, with inverse-variance and random-effects pooling, heterogeneity, prediction intervals, meta-regression, publication bias, sensitivity analyses, and rare outcomes.", "chapters/ch12/ch12_systematic_reviews_meta_analysis_en.ipynb"),
    ("ch13_en", "en", "Chapter 13", "Missing Data Done Right",
     "Case: annual eGFR change against the log urinary albumin-to-creatinine ratio in 1,500 adults with chronic kidney disease, with 35% of the ratios missing: mechanisms, complete cases, single and multiple imputation, Rubin's rules, chained equations, and sensitivity analysis.", "chapters/ch13/ch13_missing_data_en.ipynb"),
    ("ch14_en", "en", "Chapter 14", "Complex Surveys and Weighting",
     "Case: coverage of full vaccination for age (children aged 12 to 23 months) in a stratified two-stage survey of 218,020 children (1,800 sampled in 120 census areas): design and nonresponse weights, calibration, Taylor linearization, replicate weights, design effects, domains, weighted regression, and repeated sampling.", "chapters/ch14/ch14_complex_surveys_weighting_en.ipynb"),
    ("ch15_en", "en", "Chapter 15", "Confounding and Causal Diagrams",
     "Case: early corticosteroid and death by 30 days in 6,000 adults hospitalized with pneumonia, with the true effect known by construction: counterfactual outcomes, causal diagrams, stratification, standardization (g-formula), mediators and colliders, effect modification, and the E-value.", "chapters/ch15/ch15_confounding_causal_diagrams_en.ipynb"),
    ("ch16_en", "en", "Chapter 16", "Propensity Scores and Difference-in-Differences",
     "Case: a group prenatal care program in 40 primary care clinics and birth weight, with the true effects known by construction: propensity score, matching, weighting, doubly robust estimation, overlap, and difference-in-differences with event study and placebo.", "chapters/ch16/ch16_propensity_scores_did_en.ipynb"),
    ("ch18_en", "en", "Chapter 18", "Time Series, Surveillance, and Forecasting",
     "Case: 416 weeks of emergency department visits for influenza-like illness with a seasonal cycle, a level shift, and an outbreak: decomposition, autocorrelation, negative binomial regression, forecasting and its evaluation, interrupted time series, and surveillance with thresholds, CUSUM, and EWMA.", "chapters/ch18/ch18_time_series_surveillance_forecasting_en.ipynb"),
    ("ch01_pt", "pt", "Capítulo 1", "Inferência Bayesiana: Priori, Verossimilhança e Posteriori",
     "Caso: uma comissão hospitalar decide se mantém um protocolo de anticoagulante em dose reduzida para adultos de 75 anos ou mais, com seus 80 pacientes e o registro de outro hospital no mesmo protocolo, 400 pacientes.", "chapters/ch01/ch01_inferencia_bayesiana_pt.ipynb"),
    ("ch02_pt", "pt", "Capítulo 2", "Modelos Bayesianos e Cálculo",
     "Caso: uma unidade de reabilitação compara a mobilização precoce com o cuidado usual após cirurgia de fratura de quadril em 120 pacientes, com grade e amostrador de Metropolis.", "chapters/ch02/ch02_modelos_bayesianos_calculo_pt.ipynb"),
    ("ch03_pt", "pt", "Capítulo 3", "Regressão Linear Simples e Múltipla",
     "Caso: um ambulatório de saúde óssea descreve a densidade óssea da coluna lombar de 360 mulheres na pós-menopausa por idade, índice de massa corporal, tabagismo e atividade, com mínimos quadrados, intervalos, modelos aninhados e colinearidade.", "chapters/ch03/ch03_regressao_linear_pt.ipynb"),
    ("ch04_pt", "pt", "Capítulo 4", "Diagnóstico de Regressão, Interação e Seleção de Variáveis",
     "Caso: um ambulatório de lípides modela os triglicerídeos séricos de 421 adultos, com diagnóstico de resíduos, influência, escala log, termo quadrático, interação, erros padrão robustos e seleção de variáveis.", "chapters/ch04/ch04_diagnostico_regressao_pt.ipynb"),
    ("ch05_pt", "pt", "Capítulo 5", "Regressão Logística",
     "Caso: um hospital acompanha a readmissão em 30 dias após exacerbação de DPOC em 1.400 pacientes, com máxima verossimilhança, razões de chances, não colapsibilidade, calibração em um novo ano de pacientes, separação e amostragem de caso-controle.", "chapters/ch05/ch05_regressao_logistica_pt.ipynb"),
    ("ch06_pt", "pt", "Capítulo 6", "Regressão Ordinal, Multinomial e de Contagem",
     "Caso: uma unidade de reabilitação de AVC modela o escore de Rankin na alta, o destino da alta e as quedas durante a internação em 900 pacientes, com modelos de chances proporcionais, multinomial, de Poisson e binomial negativo.", "chapters/ch06/ch06_regressao_ordinal_contagem_pt.ipynb"),
    ("ch07_pt", "pt", "Capítulo 7", "Análise de Sobrevida: Kaplan-Meier e o Teste de Log-Rank",
     "Caso: uma unidade de nefrologia pediátrica compara 8 e 12 semanas de prednisolona pelo tempo até a primeira recidiva em 260 crianças, com censura, curvas de Kaplan-Meier, intervalos de Greenwood, tempo médio de sobrevida restrito e teste de log-rank.", "chapters/ch07/ch07_sobrevida_km_logrank_pt.ipynb"),
    ("ch08_pt", "pt", "Capítulo 8", "O Modelo de Riscos Proporcionais de Cox",
     "Caso: um hospital pediátrico modela o tempo até a primeira infecção de corrente sanguínea relacionada ao cateter em 600 cateteres venosos centrais, com o modelo de Cox, resíduos de Schoenfeld, modelo de Weibull, riscos competitivos e viés do tempo imortal.", "chapters/ch08/ch08_cox_riscos_proporcionais_pt.ipynb"),
    ("ch10_pt", "pt", "Capítulo 10", "Dados Multinível e Agrupados",
     "Caso: uma rede de atenção primária com 30 clínicas, 15 delas com um programa de diabetes conduzido por enfermagem, com correlação intraclasse, efeito do delineamento, erros robustos por conglomerado, modelos de intercepto e inclinação aleatórios, encolhimento, GEE, ensaio por conglomerados e falácia ecológica.", "chapters/ch10/ch10_dados_multinivel_agrupados_pt.ipynb"),
    ("ch12_pt", "pt", "Capítulo 12", "Revisões Sistemáticas e Metanálise",
     "Caso: 24 ensaios aleatorizados de probióticos contra a diarreia associada a antibióticos em crianças, com combinação por variância inversa e de efeitos aleatórios, heterogeneidade, intervalos de predição, metarregressão, viés de publicação, análises de sensibilidade e desfechos raros.", "chapters/ch12/ch12_revisoes_sistematicas_metanalise_pt.ipynb"),
    ("ch13_pt", "pt", "Capítulo 13", "Dados Ausentes do Jeito Certo",
     "Caso: mudança anual da eGFR contra o log da razão albumina/creatinina urinária em 1.500 adultos com doença renal crônica, com 35% das razões ausentes: mecanismos, casos completos, imputação simples e múltipla, regras de Rubin, equações encadeadas e análise de sensibilidade.", "chapters/ch13/ch13_dados_ausentes_pt.ipynb"),
    ("ch14_pt", "pt", "Capítulo 14", "Inquéritos Complexos e Ponderação",
     "Caso: cobertura de vacinação completa para a idade (crianças de 12 a 23 meses) em um inquérito estratificado em dois estágios de 218.020 crianças (1.800 amostradas em 120 setores censitários): pesos de desenho e de não resposta, calibração, linearização de Taylor, pesos replicados, efeitos de desenho, domínios, regressão ponderada e amostragem repetida.", "chapters/ch14/ch14_inqueritos_complexos_ponderacao_pt.ipynb"),
    ("ch15_pt", "pt", "Capítulo 15", "Confusão e Diagramas Causais",
     "Caso: corticoide precoce e óbito em 30 dias em 6.000 adultos hospitalizados com pneumonia, com o efeito verdadeiro conhecido por construção: desfechos contrafactuais, diagramas causais, estratificação, padronização (fórmula g), mediadores e colisores, modificação do efeito e E-value.", "chapters/ch15/ch15_confusao_diagramas_causais_pt.ipynb"),
    ("ch16_pt", "pt", "Capítulo 16", "Escores de Propensão e Diferença em Diferenças",
     "Caso: um programa de pré-natal em grupo em 40 clínicas de atenção primária e o peso ao nascer, com os efeitos verdadeiros conhecidos por construção: escore de propensão, pareamento, ponderação, estimação duplamente robusta, sobreposição e diferença em diferenças com estudo de eventos e placebo.", "chapters/ch16/ch16_escores_propensao_did_pt.ipynb"),
    ("ch18_pt", "pt", "Capítulo 18", "Séries Temporais, Vigilância e Previsão",
     "Caso: 416 semanas de visitas ao pronto-socorro por síndrome gripal com ciclo sazonal, mudança de nível e um surto: decomposição, autocorrelação, regressão binomial negativa, previsão e sua avaliação, série temporal interrompida e vigilância com limiares, CUSUM e EWMA.", "chapters/ch18/ch18_series_temporais_vigilancia_previsao_pt.ipynb"),
    ('ch09_pt', 'pt', 'Capítulo 9', 'Eventos Recorrentes, Fragilidade e Tempo Médio de Sobrevida Restrito',
     'Caso: 800 pacientes ambulatoriais com insuficiência cardíaca randomizados para telemonitoramento ou cuidado habitual, com internações recorrentes e óbito como evento terminal: função média cumulativa, modelos de Andersen-Gill e condicionais, variância robusta, fragilidade gama e tempo médio de sobrevida restrito.', 'chapters/ch09/ch09_eventos_recorrentes_fragilidade_rmst_pt.ipynb'),
    ('ch11_pt', 'pt', 'Capítulo 11', 'Dados Longitudinais: Medidas Repetidas, Modelos Mistos e Perda de Seguimento',
     'Caso: 420 crianças com asma randomizadas para um programa escolar ou cuidado habitual, VEF1 em nove visitas e perda de seguimento: estruturas de covariância, modelo misto para medidas repetidas, curvas de crescimento, GEE, sensibilidade à perda e covariável que varia no tempo.', 'chapters/ch11/ch11_dados_longitudinais_modelos_mistos_pt.ipynb'),
    ('ch17_pt', 'pt', 'Capítulo 17', 'Variáveis Instrumentais, Mediação e Tratamento que Varia no Tempo',
     'Caso: 2.400 adultos com hipertensão não controlada, um lembrete randomizado, comparecimento ao programa, adesão e intensificação do tratamento: variáveis instrumentais, instrumentos fracos, mediação, modelos estruturais marginais e fórmula g paramétrica.', 'chapters/ch17/ch17_iv_mediacao_metodos_g_pt.ipynb'),
]
CHAPTERS = sorted([c for c in ALL if c[1] == LANG and (ROOT / c[5]).exists()], key=lambda c: int(re.search(r'\d+', c[2]).group()))
PARTS = {"en": ("Part A. The case", "Part B. Exercise solutions", "#Part-A.-The-case", "#Part-B.-Exercise-solutions"),
         "pt": ("Parte A. O caso", "Parte B. Soluções dos exercícios", "#Parte-A.-O-caso", "#Parte-B.-Solu%C3%A7%C3%B5es-dos-exerc%C3%ADcios")}
NAV_CSS = """
<style>
.vol-bar{position:sticky;top:0;z-index:50;background:#1f2933;color:#fff;font:14px/1.4 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;
 padding:10px 24px;display:flex;gap:22px;align-items:center;flex-wrap:wrap}
.vol-bar a{color:#cfe3ff;text-decoration:none}.vol-bar a:hover{text-decoration:underline}
.vol-bar .grow{flex:1}
.jp-Notebook{max-width:980px;margin:0 auto}
</style>"""


def bar(title, lang):
    a, b, ha, hb = PARTS[lang]
    return (f'<div class="vol-bar"><a href="index.html"><b>Volume 2</b></a><span>{html.escape(title)}</span><span class="grow"></span>'
            f'<a href="{ha}">{a}</a><a href="{hb}">{b}</a></div>')


def build(ch, lang, label, title, blurb, rel):
    nb_path = ROOT / rel
    nb = nbformat.read(nb_path, as_version=4)
    ep = ExecutePreprocessor(timeout=1800, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
    for cell in nb.cells:                              # join consecutive stdout chunks so a line is not split into separate blocks
        if cell.cell_type != "code":
            continue
        merged = []
        for o in cell.get("outputs", []):
            if merged and o.output_type == "stream" and merged[-1].output_type == "stream" and merged[-1].name == o.name:
                merged[-1].text += o.text
            else:
                merged.append(o)
        cell.outputs = merged
    nbformat.write(nb, nb_path)                       # keep outputs in the committed notebook
    body, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
    body = body.replace("</head>", NAV_CSS + "</head>", 1)
    body = body.replace('<html lang="en"', f'<html lang="{lang}"', 1)
    body = re.sub(r"<title>.*?</title>", f"<title>{html.escape(label)}. {html.escape(title)}</title>", body, count=1, flags=re.S)
    i = body.find(">", body.find("<body")) + 1
    body = body[:i] + bar(f"{label}. {title}", lang) + body[i:]
    (DOCS / f"{ch}.html").write_text(body, encoding="utf-8")
    print("built", ch)


def index():
    items = "".join(
        f'<li><a href="{ch}.html"><b>{html.escape(label)}. {html.escape(title)}</b></a><br><span>{html.escape(blurb)}</span></li>'
        for ch, lang, label, title, blurb, rel in CHAPTERS)
    if LANG == "pt":
        head = "Modelagem Estatística e Inferência Causal em Saúde"
        sub = "Métodos Bayesianos, Regressão, Sobrevivência, Metanálise, Dados Ausentes e Causalidade · Volume 2 · cadernos complementares"
        blurb = "Cadernos complementares ao livro (não o reproduzem): a Parte A percorre o caso do capítulo; a Parte B traz o código e a solução escrita de cada exercício. Todos os dados são sintéticos."
        foot = "Novos capítulos serão acrescentados à medida que ficarem prontos. Cada capítulo é autônomo: lê apenas os próprios dados."
        doc_lang, doc_title = "pt", "Modelagem Estatística e Inferência Causal em Saúde, Volume 2: cadernos complementares"
    else:
        head = "Statistical Modeling and Causal Inference in Health"
        sub = "Bayesian Methods, Regression, Survival, Meta-Analysis, Missing Data, and Causation · Volume 2 · companion notebooks"
        blurb = "Companion notebooks to the book (they do not reproduce it): Part A follows the chapter's case, Part B gives the code and the written solution of each exercise. All data are synthetic."
        foot = "More chapters will be added as they are finished. Each chapter is self-contained: it reads only its own data."
        doc_lang, doc_title = "en", "Statistical Modeling and Causal Inference in Health, Volume 2: companion notebooks"
    page = f"""<!DOCTYPE html><html lang="{doc_lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{doc_title}</title>
<style>body{{font:16px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#1f2933}}
h1{{font-size:26px;margin-bottom:4px}}li{{margin:16px 0}}a{{color:#0b5cad}}p.s{{color:#52606d}}</style></head><body>
<h1>{head}</h1><p class="s">{sub}</p>
<p class="s">{blurb}</p>
<ul>{items}</ul>
<p class="s">{foot}</p></body></html>"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    (DOCS / ".nojekyll").write_text("")
    for c in CHAPTERS:
        build(*c)
    index()
