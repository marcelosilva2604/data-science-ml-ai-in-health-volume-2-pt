# Modelagem Estatística e Inferência Causal em Saúde, Volume 2: cadernos complementares (português)

*Métodos Bayesianos, Regressão, Sobrevivência, Metanálise, Dados Faltantes e Causalidade.* Parte da obra **Ciência de Dados e Inteligência Artificial em Saúde**.

Cadernos complementares ao livro, um por capítulo. Eles **não reproduzem o livro**: definições, deduções e explicações ficam no livro. Cada caderno roda da primeira à última célula e tem duas partes:

- **Parte A. O caso**: o caso único do capítulo, com os cálculos e as figuras.
- **Parte B. Soluções dos exercícios**: o código e o resultado numérico de cada exercício (os enunciados estão no livro).

Todos os dados são **sintéticos**; nenhum paciente real aparece. Cada capítulo é autônomo e lê apenas os próprios dados.

## Capítulos

Os capítulos serão listados aqui à medida que forem fechados.

## Estrutura

```
chapters/chNN/   caderno, data/, generate_data.py (tudo o que o capítulo precisa)
docs/            páginas HTML (index.html + uma página por capítulo), prontas para o GitHub Pages
tools/           construtores dos cadernos e do site
tests/           conferência dos números citados no texto contra os dados
```
