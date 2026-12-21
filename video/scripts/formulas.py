"""Typeset all video equations with LaTeX. Store portable, font-free SVG paths."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parents[1]
gain = json.loads((HERE / "assets/curves.json").read_text())["gain"]
# The paper uses calligraphic L for a learning loss, lowercase l for the gain
# objective and uppercase L for the length of the rod.
formulas = {
    "motion": r"M(q)\dot v+C(q,v)v+G(q)+K(q)+D(q)v=A(q)u",
    "configuration": r"q",
    "state": r"q,\,v",
    "tip": r"g(q,L)",
    "terms": r"M,\,C v,\,G",
    "inputs": r"\theta,\,u,\,y_0",
    "dynamics": r"M\dot v=\tau",
    "trajectory": r"y_1,\ldots,y_T",
    "loss": r"\mathcal{L}",
    "gradients": r"\nabla_{\theta}\mathcal{L},\quad\nabla_{u}\mathcal{L},\quad\nabla_{y_0}\mathcal{L}",
    "analytical": r"M\,\delta\dot v=\delta\tau-(\delta M)\dot v",
    "forces": r"\tau=A(q)u-C(q,v)v-G(q)-K(q)-D(q)v",
    "residual": r"\nabla_{\tau_{\mathrm{ext},i}}\mathcal{L}_i",
    "network": r"u\mapsto\tau_{\mathrm{ext,NN}}(u)",
    "material": r"\theta=\left[E,\,\nu,\,\rho\right]",
    "control": r"M(q),\quad C(q,v),\quad G(q),\quad K(q)",
    "gains": r"\phi^{(\mathrm{j}+1)}=\phi^{(\mathrm{j})}-\alpha_{\mathrm{opt}}^{(\mathrm{j})}\nabla_{\phi}\,l^{(\mathrm{j})}",
    "barrier": r"b(y)=F_{\max}+k_{\mathrm{c}}\min_{i,j}d_{ij}(q)\geq 0",
    "curvature": r"\kappa_{\mathrm{y}}\;\left(\mathrm{m}^{-1}\right)",
    "scale": r"(\times\,10^{-3})",
    "logloss": r"\log_{10}l",
}
for step in gain["steps"]:
    formulas[f"gain{step}"] = rf"l^{{({step})}}={gain['loss'][step]:.3g}"


def main():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        tex = r"""\documentclass[10pt]{article}
\usepackage{amsmath,amssymb}
\pagestyle{empty}
\begin{document}
"""
        tex += "\n".join(
            r"\noindent$\displaystyle " + f + r"$\newpage" for f in formulas.values()
        )
        (path / "formula.tex").write_text(tex + r"\end{document}")
        subprocess.run(
            ["latex", "-halt-on-error", "-interaction=nonstopmode", "formula.tex"],
            check=True,
            cwd=path,
        )
        subprocess.run(
            [
                "dvisvgm",
                "--page=1-",
                "--no-fonts",
                "--exact",
                "--bbox=min",
                "--output=eq-%p.svg",
                "formula.dvi",
            ],
            check=True,
            cwd=path,
        )
        files = sorted(path.glob("eq-*.svg"), key=lambda f: int(f.stem[3:]))
        data = {}
        for name, file in zip(formulas, files, strict=True):
            svg = file.read_text()
            data[name] = svg[svg.index("<svg") :]
        (HERE / "assets/formulas.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
