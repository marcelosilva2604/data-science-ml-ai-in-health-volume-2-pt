"""Shared helpers of the Volume 2 notebook builders.

Every text of a cell is written once with inline bilingual markers  ⟦English|Português⟧  and resolved for the language of the
repository (tools/LANG). Code is beginner-style Python: print with commas, round(), no f-strings, no helper functions.
"""
import re
from pathlib import Path

LANG = (Path(__file__).resolve().parent / "LANG").read_text().strip()
_MARK = re.compile(r"⟦(.*?)\|(.*?)⟧", re.S)


def R(text, lang=None):
    lang = lang or LANG
    return _MARK.sub(lambda m: m.group(1) if lang == "en" else m.group(2), text).strip("\n")


def tex_to_md(s, lang):
    """Convert a LaTeX solution item of the book (solutions.tex) to Markdown for the notebook."""
    s = re.sub(r"\s*Code and output: companion notebook, Part B, Exercise \d+\.", "", s)
    s = re.sub(r"\s*Código e resultado: caderno complementar, Parte B, Exercício \d+\.", "", s)
    s = re.sub(r"\s*Exercise \d+\.\s*$", "", s)
    s = re.sub(r"\s*Exercício \d+\.\s*$", "", s)
    s = re.sub(r"\s*(Exercise|Exercício) \d+\.(?=\s*$)", "", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"*\1*", s)
    for old, new in [("da Tabela~\\ref{tab:v2c1.sensitivity}", "da tabela de pesos (Seção 1.6)"),
                     ("da Proposição~\\ref{prop:v2c3.ls}", "da proposição da Seção 3.3"),
                     ("da Proposição~\\ref{prop:v2c2.ratio}", "da proposição da Seção 2.6"),
                     ("da Proposição~\\ref{prop:v2c1.predictive}", "da proposição da Seção 1.10"),
                     ("Table~\\ref{tab:v2c1.sensitivity}", "the table of weights (Section 1.6)" if lang == "en" else "a tabela de pesos (Seção 1.6)"),
                     ("Tabela~\\ref{tab:v2c1.sensitivity}", "a tabela de pesos (Seção 1.6)"),
                     ("Section~\\ref{sec:v2c2.mcmc}", "Section 2.6" if lang == "en" else "Seção 2.6"),
                     ("Proposition~\\ref{prop:v2c2.ratio}", "the proposition of Section 2.6" if lang == "en" else "a proposição da Seção 2.6"),
                     ("Seção~\\ref{sec:v2c2.mcmc}", "Seção 2.6"),
                     ("Proposição~\\ref{prop:v2c2.ratio}", "a proposição da Seção 2.6"),
                     ("Proposition~\\ref{prop:v2c1.predictive}", "the proposition of Section 1.10" if lang == "en" else "a proposição da Seção 1.10"),
                     ("Proposição~\\ref{prop:v2c1.predictive}", "a proposição da Seção 1.10"),
                     ("Proposition~\\ref{prop:v2c3.ls}", "the proposition of Section 3.3" if lang == "en" else "a proposição da Seção 3.3"),
                     ("Proposição~\\ref{prop:v2c3.ls}", "a proposição da Seção 3.3")]:
        s = s.replace(old, new)
    # Outside $...$ the LaTeX escapes become plain text; inside math they stay (a bare % would start a TeX comment in MathJax)
    parts = re.split(r"(\$[^$]*\$)", s)
    for i in range(0, len(parts), 2):
        parts[i] = parts[i].replace("\\%", "%").replace("~", " ").replace("\\,", " ")
        parts[i] = re.sub(r"\\text\{([^}]*)\}", r"\1", parts[i])
        parts[i] = re.sub(r"\\texttt\{([^}]*)\}", lambda m_: "`" + m_.group(1).replace("\\_", "_") + "`", parts[i])
    s = "".join(parts)
    return s.strip()


def solutions(path):
    """Items of the enumerate environment of a solutions.tex file."""
    t = Path(path).read_text(encoding="utf-8")
    body = t.split("\\begin{enumerate}", 1)[1].rsplit("\\end{enumerate}", 1)[0]
    items = [x.strip() for x in re.split(r"\n\s*\\item ", "\n" + body) if x.strip()]
    return items
