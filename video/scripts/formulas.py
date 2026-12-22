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
    "pid": r"\mathrm{PID}_{q}",
    "eq": r"e_q",
    "qd": r"q^\mathrm{d}",
    "qv": r"q,\dot q",
    "u": r"u",
    "pc": r"G(q^\mathrm{d})+K(q^\mathrm{d})",
    "ctGain": r"M(q)\,M(0)^{-1}\,\mathrm{PID}_{q}",
    "ctTracking": r"M(q)\big(\ddot q^\mathrm{d}+M(0)^{-1}\mathrm{PID}_{q}\big)",
    "trackingError": r"\kappa_\mathrm{y}^\mathrm{d}-\kappa_\mathrm{y}\; (\mathrm{rad}/\mathrm{m})",
    "curvatureY": r"\kappa_\mathrm{y}\; (\mathrm{rad}/\mathrm{m})",
    "ctBias": r"C(q,\dot q)\dot q+G(q)+K(q)+D\dot q",
    "feedback": r"K_\mathrm{x}e_\mathrm{x}+D_\mathrm{x}\dot e_\mathrm{x}",
    "taskErrors": r"p,\ R,\ J\dot q\ \longrightarrow\ e_\mathrm{x},\ \dot e_\mathrm{x}",
    "comp": r"\Lambda\ddot x^\mathrm{d}+(J_\mathrm{M}^+)^\top(K(q)+D\dot q)+C_\mathrm{x}N_\mathrm{x}\dot q",
    "command": r"u=J^\top F_\mathrm{x}^\mathrm{d}+G(q)",
    "wrench": r"F_\mathrm{x}^\mathrm{d}",
    "ctl": r"u=P_{\mathrm{M,A}}J^\top\mathrm{PID}_\mathrm{x}",
    "dyn": r"\dot v=f(q,v,u)",
    "kin": r"x=\operatorname{FK}(q)",
    "err": r"e=x^\mathrm{d}-x",
    "cost": r"l=\sum_{k=0}^{N}\ell_k,\qquad \ell_k=\frac{w_k}{T}\,e_k^\top\hat W e_k",
    "closedStep": r"z_{k+1}=F_k(z_k,\phi),\qquad z_k=(q_k,v_k,\eta_k)",
    "localLoss": r"\nabla_{q_k}\ell_k=J(q_k)^\top\nabla_{x_k}\ell_k=-\frac{2w_k}{T}\,J(q_k)^\top\hat W e_k",
    "reverseStep": r"\lambda_k=\nabla_{z_k}\ell_k+\left(\frac{\partial F_k}{\partial z_k}\right)^\top\lambda_{k+1},\qquad \lambda_N=\nabla_{z_N}\ell_N",
    "gainSum": r"\nabla_\phi l = \sum_{k=0}^{N-1}\left(\frac{\partial F_k}{\partial\phi}\right)^\top \lambda_{k+1}",
    "stepLeft": r"F_{k-1}",
    "stepRight": r"F_k",
    "previous": r"z_{k-1}",
    "current": r"z_k",
    "next": r"z_{k+1}",
    "lambdaLeft": r"\lambda_{k-1}",
    "lambdaCenter": r"\lambda_k",
    "lambdaRight": r"\lambda_{k+1}",
    "lossInput": r"\nabla_{z_k}\ell_k",
    "stateFlow": r"(\partial_{z_k} F_k)^\top",
    "priorFlow": r"(\partial_{z_{k-1}} F_{k-1})^\top",
    "phi": r"\phi=[k_\mathrm{p}^{\top}, k_\mathrm{i}^{\top}, k_\mathrm{d}^{\top}]^{\top}",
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
