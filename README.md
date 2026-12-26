# Modelagem Estatística e Inferência Causal em Saúde, Volume 2: cadernos complementares (português)

*Métodos Bayesianos, Regressão, Sobrevivência, Metanálise, Dados Ausentes e Causalidade.* Parte da obra **Ciência de Dados e Inteligência Artificial em Saúde**.

Cadernos complementares ao livro, um por capítulo. Eles **não reproduzem o livro**: definições, deduções e explicações ficam no livro. Cada caderno roda da primeira à última célula e tem duas partes:

- **Parte A. O caso**: o caso único do capítulo, com os cálculos e, em alguns capítulos, as figuras; as figuras do livro estão no livro.
- **Parte B. Soluções dos exercícios**: o código e a solução escrita de cada exercício (os enunciados estão no livro).

Todos os dados são **sintéticos**; nenhum paciente real aparece. Cada capítulo é autônomo e lê apenas os próprios dados.

## Capítulos

| Capítulo | Caso | Caderno | Página |
|---|---|---|---|
| 1. Inferência Bayesiana: Priori, Verossimilhança e Posteriori | Comissão de farmácia e terapêutica: um protocolo de anticoagulante em dose reduzida para adultos de 75 anos ou mais, 80 pacientes e o registro de outro hospital no mesmo protocolo, 400 pacientes | `chapters/ch01/ch01_inferencia_bayesiana_pt.ipynb` | `docs/ch01_pt.html` |
| 2. Modelos Bayesianos e Cálculo | Unidade de reabilitação: mobilização precoce contra cuidado usual após cirurgia de fratura de quadril, 120 pacientes, uma grade e um amostrador de Metropolis | `chapters/ch02/ch02_modelos_bayesianos_calculo_pt.ipynb` | `docs/ch02_pt.html` |
| 3. Regressão Linear Simples e Múltipla | Ambulatório de saúde óssea: DMO da coluna lombar em 360 mulheres na pós-menopausa por idade, índice de massa corporal, tabagismo e atividade | `chapters/ch03/ch03_regressao_linear_pt.ipynb` | `docs/ch03_pt.html` |
| 4. Diagnóstico de Regressão, Interação e Seleção de Variáveis | Ambulatório de lípides: triglicerídeos séricos de 421 adultos, diagnóstico de resíduos, escala log, termo quadrático, interação, erros padrão robustos e seleção de variáveis | `chapters/ch04/ch04_diagnostico_regressao_pt.ipynb` | `docs/ch04_pt.html` |
| 5. Regressão Logística | Hospital: readmissão em 30 dias após exacerbação de DPOC em 1.400 pacientes, máxima verossimilhança, razões de chances, não colapsibilidade, calibração em um novo ano, separação e amostragem de caso-controle | `chapters/ch05/ch05_regressao_logistica_pt.ipynb` | `docs/ch05_pt.html` |
| 6. Regressão Ordinal, Multinomial e de Contagem | Unidade de reabilitação de AVC: escore de Rankin, destino da alta e quedas em 900 pacientes, modelos de chances proporcionais, multinomial, de Poisson e binomial negativo | `chapters/ch06/ch06_regressao_ordinal_contagem_pt.ipynb` | `docs/ch06_pt.html` |
| 7. Análise de Sobrevida: Kaplan-Meier e o Teste de Log-Rank | Síndrome nefrótica: tempo até a primeira recidiva em 260 crianças, 8 contra 12 semanas de prednisolona, censura, Kaplan-Meier, tempo médio restrito, log-rank | `chapters/ch07/ch07_sobrevida_km_logrank_pt.ipynb` | `docs/ch07_pt.html` |
| 8. O Modelo de Riscos Proporcionais de Cox | Cateteres venosos centrais em crianças: tempo até a primeira infecção em 600 cateteres, Cox, resíduos de Schoenfeld, Weibull, riscos competitivos, viés do tempo imortal | `chapters/ch08/ch08_cox_riscos_proporcionais_pt.ipynb` | `docs/ch08_pt.html` |
| 9. Eventos Recorrentes, Fragilidade e Tempo Médio de Sobrevida Restrito | Pacientes com insuficiência cardíaca, telemonitoramento contra cuidado habitual: função média cumulativa, Andersen-Gill, PWP e WLW, fragilidade, tempo médio de sobrevida restrito | `chapters/ch09/ch09_eventos_recorrentes_fragilidade_rmst_pt.ipynb` | `docs/ch09_pt.html` |
| 10. Dados Multinível e Agrupados | Programa de diabetes em 30 clínicas de atenção primária: correlação intraclasse, efeito do delineamento, modelos de intercepto e inclinação aleatórios, GEE, ensaio por conglomerados | `chapters/ch10/ch10_dados_multinivel_agrupados_pt.ipynb` | `docs/ch10_pt.html` |
| 11. Dados Longitudinais: Medidas Repetidas, Modelos Mistos e Perda de Seguimento | Crianças com asma, VEF1 em nove visitas: estruturas de covariância, MMRM, curvas de crescimento, GEE, sensibilidade à perda | `chapters/ch11/ch11_dados_longitudinais_modelos_mistos_pt.ipynb` | `docs/ch11_pt.html` |
| 12. Revisões Sistemáticas e Metanálise | 24 ensaios aleatorizados de probióticos contra diarreia associada a antibióticos: combinação, heterogeneidade, intervalo de predição, metarregressão, viés de publicação, desfechos raros | `chapters/ch12/ch12_revisoes_sistematicas_metanalise_pt.ipynb` | `docs/ch12_pt.html` |
| 13. Dados Ausentes do Jeito Certo | Coorte de DRC com 35% de ACR ausente: mecanismos, casos completos, imputação simples e múltipla, regras de Rubin, equações encadeadas, análise de sensibilidade | `chapters/ch13/ch13_dados_ausentes_pt.ipynb` | `docs/ch13_pt.html` |
| 14. Inquéritos Complexos e Ponderação | Inquérito de vacinação infantil: pesos de desenho e de não resposta, calibração, linearização, pesos replicados, efeitos de desenho, domínios, regressão ponderada, amostragem repetida | `chapters/ch14/ch14_inqueritos_complexos_ponderacao_pt.ipynb` | `docs/ch14_pt.html` |
| 15. Confusão e Diagramas Causais | Coorte de pneumonia com verdade conhecida: desfechos contrafactuais, diagramas causais, estratificação, fórmula g, mediadores e colisores, modificação do efeito, E-value | `chapters/ch15/ch15_confusao_diagramas_causais_pt.ipynb` | `docs/ch15_pt.html` |
| 16. Escores de Propensão e Diferença em Diferenças | Programa de pré-natal em grupo e peso ao nascer com verdade conhecida: escore de propensão, pareamento, ponderação, duplamente robusto, sobreposição, diferença em diferenças com estudo de eventos | `chapters/ch16/ch16_escores_propensao_did_pt.ipynb` | `docs/ch16_pt.html` |
| 17. Variáveis Instrumentais, Mediação e Tratamento que Varia no Tempo | Ensaio de lembrete em hipertensão: instrumentos, instrumentos fracos, mediação, modelos estruturais marginais, fórmula g | `chapters/ch17/ch17_iv_mediacao_metodos_g_pt.ipynb` | `docs/ch17_pt.html` |
| 18. Séries Temporais, Vigilância e Previsão | Visitas semanais ao PS por SG: decomposição, regressão binomial negativa, previsão e avaliação, série temporal interrompida, vigilância por limiar, CUSUM e EWMA | `chapters/ch18/ch18_series_temporais_vigilancia_previsao_pt.ipynb` | `docs/ch18_pt.html` |

Mais capítulos serão listados aqui à medida que forem fechados.

## Estrutura

```
chapters/chNN/   caderno, data/, generate_data.py, soluções em .tex (tudo o que o capítulo precisa)
docs/            páginas HTML (index.html + uma página por capítulo), prontas para o GitHub Pages
tools/           construtores dos cadernos e do site
tests/           conferência dos números citados no texto contra os dados
```
