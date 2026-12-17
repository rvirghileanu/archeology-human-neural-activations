"""
Tabele si figuri pentru raport, din rezultatele evaluarii (Roberta, punctul 4 din docs/PLAN_ECHIPA.md).

DE ACTUALIZAT: contractul s-a extins cu coloanele `recipe` (schrimpf | ours) si `split`
(sentence | passage), iar modelele se numesc ca in neural-nlp (gpt2, bert-base-uncased,
gpt2-untrained, glove, control, sentence-length). Vezi docs/PLAN_ECHIPA.md, sectiunea 6.

Contractul initial (Roberta scrie fisierul, acest script il citeste):
  results/scores.csv, un rand per masuratoare, coloanele:
    participant  id-ul participantului (ex. "M02")
    model        control | glove | bert | gpt2 | gpt2_untrained
    regressor    ols | ridge
    layer        numarul stratului (gol pentru control si glove)
    roi          zona retelei de limbaj (ex. "IFG") sau "all" pentru tot setul
    metric       brain_score | median_r | n_sig_voxels
    value        valoarea numerica

Iesiri:
  results/tables/main_table.tex   modele x metrici, media +- abaterea pe participanti, pe regresor
  results/tables/wilcoxon.tex     fiecare model vs. control (test Wilcoxon pereche pe participanti)
  results/figures/layers.pdf      brain score pe straturi, GPT-2 si BERT
  results/figures/roi.pdf         brain score pe zonele retelei de limbaj

Rulare:
  python src/results.py                  # pe results/scores.csv
  python src/results.py --demo           # pe date INVENTATE, doar ca sa vezi formatul
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["control", "glove", "bert", "gpt2", "gpt2_untrained"]
LABELS = {"control": "Control", "glove": "GloVe", "bert": "BERT-base",
          "gpt2": "GPT-2", "gpt2_untrained": "GPT-2 untrained"}
METRICS = {"brain_score": "Brain score", "n_sig_voxels": "Sig. voxels"}
LAYERED = ["bert", "gpt2", "gpt2_untrained"]


def best_layer(df):
    """Pentru modelele pe straturi, pastreaza stratul cu brain score maxim (mediat pe participanti)."""
    keep = []
    for (m, reg), g in df.groupby(["model", "regressor"]):
        if m in LAYERED and g["layer"].notna().any():
            bs = g[(g.metric == "brain_score") & (g.roi == "all")].groupby("layer")["value"].mean()
            keep.append(g[g.layer == bs.idxmax()])
        else:
            keep.append(g)
    return pd.concat(keep)


def main_table(df, out):
    d = best_layer(df[df.roi == "all"])
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * (2 * len(METRICS)) + "}", r"\toprule",
             r" & \multicolumn{%d}{c}{\textbf{OLS}} & \multicolumn{%d}{c}{\textbf{Ridge}} \\" % (len(METRICS), len(METRICS)),
             r"\textbf{Model} & " + " & ".join(list(METRICS.values()) * 2) + r" \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for reg in ["ols", "ridge"]:
            for met in METRICS:
                v = d[(d.model == m) & (d.regressor == reg) & (d.metric == met)]["value"]
                if v.empty:
                    cells.append("--")
                elif met == "n_sig_voxels":
                    cells.append(f"{v.mean():.0f} $\\pm$ {v.std():.0f}")
                else:
                    cells.append(f"{v.mean():.2f} $\\pm$ {v.std():.2f}")
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Mean $\pm$ standard deviation across participants. For layered models, the best layer by brain score.}",
              r"\label{tab:results}", r"\end{table*}"]
    out.write_text("\n".join(lines) + "\n")


def wilcoxon_table(df, out, reg="ridge"):
    d = best_layer(df[(df.roi == "all") & (df.metric == "brain_score") & (df.regressor == reg)])
    base = d[d.model == "control"].set_index("participant")["value"]
    rows = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lcc}", r"\toprule",
            r"\textbf{Model vs. control} & \textbf{Median diff.} & \textbf{$p$} \\", r"\midrule"]
    for m in MODELS[1:]:
        x = d[d.model == m].set_index("participant")["value"]
        common = base.index.intersection(x.index)
        if len(common) < 5:
            rows.append(f"{LABELS[m]} & -- & -- \\\\")
            continue
        diff = x[common] - base[common]
        p = wilcoxon(x[common], base[common]).pvalue
        rows.append(f"{LABELS[m]} & {diff.median():.3f} & {p:.3g} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}",
             rf"\caption{{Paired Wilcoxon tests across participants on the brain score ({reg}).}}",
             r"\label{tab:wilcoxon}", r"\end{table}"]
    out.write_text("\n".join(rows) + "\n")


def layer_figure(df, out, reg="ridge"):
    d = df[(df.roi == "all") & (df.metric == "brain_score") & (df.regressor == reg) & df.model.isin(LAYERED)]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for m, style in zip(LAYERED, ["-", "-", "--"]):
        g = d[d.model == m].groupby("layer")["value"]
        if g.ngroups == 0:
            continue
        mu, se = g.mean(), g.sem()
        ax.plot(mu.index, mu.values, style, label=LABELS[m], lw=1.6)
        ax.fill_between(mu.index, mu - se, mu + se, alpha=.18)
    ax.set_xlabel("Layer"); ax.set_ylabel("Brain score")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def roi_figure(df, out, reg="ridge", models=("glove", "gpt2")):
    d = best_layer(df[(df.metric == "brain_score") & (df.regressor == reg)])
    d = d[(d.roi != "all") & d.model.isin(models)]
    rois = sorted(d.roi.unique())
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = d[d.model == m].groupby("roi")["value"]
        mu, se = g.mean().reindex(rois), g.sem().reindex(rois)
        ax.bar(np.arange(len(rois)) + i * w, mu, w, yerr=se, label=LABELS[m], capsize=2)
    ax.set_xticks(np.arange(len(rois)) + w * (len(models) - 1) / 2, rois, fontsize=8)
    ax.set_ylabel("Brain score")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def demo_scores(seed=0):
    """Date INVENTATE, doar pentru a verifica formatul. Nu le folositi in raport."""
    rng = np.random.default_rng(seed)
    base = {"control": .10, "glove": .30, "bert": .45, "gpt2": .55, "gpt2_untrained": .25}
    rows = []
    for p in [f"P{i:02d}" for i in range(1, 11)]:
        for m, b in base.items():
            layers = range(13) if m in LAYERED else [np.nan]
            for reg, bump in [("ols", -.05), ("ridge", 0)]:
                for L in layers:
                    shape = 1 if np.isnan(L) else np.exp(-((L - 8) / 5) ** 2)
                    for roi in ["all", "IFG", "MFG", "AntTemp", "PostTemp", "AngG"]:
                        v = b * shape + bump + rng.normal(0, .04)
                        rows.append((p, m, reg, L, roi, "brain_score", v))
                        if roi == "all":
                            rows.append((p, m, reg, L, roi, "median_r", v * .4))
                            rows.append((p, m, reg, L, roi, "n_sig_voxels", max(0, v * 900 + rng.normal(0, 40))))
    return pd.DataFrame(rows, columns=["participant", "model", "regressor", "layer", "roi", "metric", "value"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--scores", default=str(ROOT / "results" / "scores.csv"))
    args = ap.parse_args()
    df = demo_scores() if args.demo else pd.read_csv(args.scores)
    tables, figs = ROOT / "results" / "tables", ROOT / "results" / "figures"
    if args.demo:
        tables, figs = tables / "demo", figs / "demo"
    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    main_table(df, tables / "main_table.tex")
    wilcoxon_table(df, tables / "wilcoxon.tex")
    layer_figure(df, figs / "layers.pdf")
    roi_figure(df, figs / "roi.pdf")
    print("Scrise:", *sorted(p.relative_to(ROOT) for p in list(tables.glob("*.tex")) + list(figs.glob("*.pdf"))), sep="\n  ")
