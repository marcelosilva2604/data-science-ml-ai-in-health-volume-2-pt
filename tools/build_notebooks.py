"""Build the companion notebooks of Volume 2 (one language per repository, see tools/LANG).

Companion, not the book: code and numeric results only. One code cell per book section that has a calculation, headed by the
book's own number and title, then one cell per exercise with its written solution.
Run from the repository root:  python tools/build_notebooks.py [01 02 ...]
"""
from pathlib import Path
import importlib
import sys
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LANG, R

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = {
    "01": ("ch01_bayesian_inference_en.ipynb", "ch01_inferencia_bayesiana_pt.ipynb", "1.13"),
    "02": ("ch02_bayesian_models_computation_en.ipynb", "ch02_modelos_bayesianos_calculo_pt.ipynb", "2.14"),
    "03": ("ch03_linear_regression_en.ipynb", "ch03_regressao_linear_pt.ipynb", "3.14"),
    "04": ("ch04_regression_diagnostics_en.ipynb", "ch04_diagnostico_regressao_pt.ipynb", "4.12"),
    "05": ("ch05_logistic_regression_en.ipynb", "ch05_regressao_logistica_pt.ipynb", "5.13"),
    "06": ("ch06_ordinal_count_regression_en.ipynb", "ch06_regressao_ordinal_contagem_pt.ipynb", "6.10"),
    "07": ("ch07_survival_km_logrank_en.ipynb", "ch07_sobrevida_km_logrank_pt.ipynb", "7.10"),
    "08": ("ch08_cox_proportional_hazards_en.ipynb", "ch08_cox_riscos_proporcionais_pt.ipynb", "8.12"),
    "09": ("ch09_multilevel_clustered_data_en.ipynb", "ch09_dados_multinivel_agrupados_pt.ipynb", "10.14"),
    "10": ("ch10_systematic_reviews_meta_analysis_en.ipynb", "ch10_revisoes_sistematicas_metanalise_pt.ipynb", "12.15"),
    "11": ("ch11_missing_data_en.ipynb", "ch11_dados_ausentes_pt.ipynb", "13.13"),
    "12": ("ch12_complex_surveys_weighting_en.ipynb", "ch12_inqueritos_complexos_ponderacao_pt.ipynb", "14.12"),
    "13": ("ch13_confounding_causal_diagrams_en.ipynb", "ch13_confusao_diagramas_causais_pt.ipynb", "15.10"),
    "14": ("ch14_propensity_scores_did_en.ipynb", "ch14_escores_propensao_did_pt.ipynb", "16.10"),
    "15": ("ch15_time_series_surveillance_forecasting_en.ipynb", "ch15_series_temporais_vigilancia_previsao_pt.ipynb", "18.11"),
    "16": ("ch16_recurrent_events_frailty_rmst_en.ipynb", "ch16_eventos_recorrentes_fragilidade_rmst_pt.ipynb", "9.10"),
    "17": ("ch17_longitudinal_data_mixed_models_en.ipynb", "ch17_dados_longitudinais_modelos_mistos_pt.ipynb", "11.12"),
    "18": ("ch18_iv_mediation_g_methods_en.ipynb", "ch18_iv_mediacao_metodos_g_pt.ipynb", "17.10"),
}


def build(num):
    mod = importlib.import_module("ch%s_cells" % num)
    en_name, pt_name, ex_num = CHAPTERS[num]
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))
    md(mod.HEAD)
    part_a, exs = mod.cells()
    for kind, text in part_a:
        (md if kind == "md" else code)(text)
    md("## Part B. Exercise solutions" if LANG == "en" else "## Parte B. Soluções dos exercícios")
    for k, title, block, sol in exs:
        md("### %s %s %d. %s" % (ex_num, "Exercise" if LANG == "en" else "Exercício", k, title))
        md(sol)
        if block:
            code(block)
    md(mod.FOOT)
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    out = ROOT / "chapters" / ("ch" + num) / (en_name if LANG == "en" else pt_name)
    nbf.write(nb, out)
    print("wrote", out.name, len(cells), "cells")


if __name__ == "__main__":
    for num in (sys.argv[1:] or sorted(CHAPTERS)):
        build(num)
