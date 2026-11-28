"""Gera as tabelas LaTeX do artigo (IJCNN) a partir de results/.

    python scripts/export_latex.py                       # escreve em ../jev-fact-checking-paper/tables/
    python scripts/export_latex.py --out outra/pasta

Mesma leitura do resultados.ipynb: a última predição com saída de cada claim em
results/<modelo>/<dataset>/<split>/predictions.jsonl; execuções com --limit (<split>_n<N>) ficam de fora.
Execuções incompletas entram marcadas com \\dag e o n/N no rodapé, para o texto acompanhar os runs em andamento.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from benchmarks import REGISTRY, get_benchmark   # noqa: E402
from core.metrics import compute_metrics          # noqa: E402
from main import MODELS                           # noqa: E402

DATASET_NAMES = {"averitec": "AVeriTeC", "fever": "FEVER", "liar": "LIAR-PLUS", "scifact": "SciFact",
                 "climatefever": "Climate-FEVER"}
DATASET_INFO = {   # (domínio, evidência) para a tabela de datasets
    "averitec": ("Real-world claims", "Annotated QA pairs from the web"),
    "fever": ("Synthetic (Wikipedia)", "Gold sentences (retrieved for NEI)"),
    "liar": ("Political statements", "PolitiFact justification"),
    "scifact": ("Biomedical", "Cited abstracts"),
    "climatefever": ("Climate", "5 Wikipedia sentences"),
}
LABEL_ABBR = {
    "Supported": "Sup.", "Refuted": "Ref.", "Not Enough Evidence": "NEE",
    "Conflicting Evidence/Cherrypicking": "Conf.",
    "SUPPORTS": "Sup.", "REFUTES": "Ref.", "NOT ENOUGH INFO": "NEI", "NOINFO": "NoInfo",
    "NOT_ENOUGH_INFO": "NEI", "DISPUTED": "Disp.",
    "TRUE": "T", "MOSTLY TRUE": "MT", "HALF TRUE": "HT", "MOSTLY FALSE": "MF", "FALSE": "F",
    "PANTS ON FIRE": "PoF",
}
MODEL_NAMES = {"jev": "Jev", "laya-multilingual": "Laya (multilingual)", "laya": "Laya (English)", "lev": "Lev",
               "decider-2b": "decider-2b", "clef-flash": "Clef-Flash", "clef": "Clef-27B",
               "open-jev-9b": "Open-Jev-9B", "openjev": "OpenJev-27B", "openjev-1.1": "OpenJev 1.1",
               "llama3.1-8b": "Llama-3.1-8B", "qwen3-8b": "Qwen3-8B",
               "gemma4-e4b": "Gemma-4-E4B", "gemma3-4b": "Gemma-3-4B", "deepseek-r1-8b": "DeepSeek-R1-8B", "mistral-7b": "Mistral-7B",
               "chatgpt": "GPT-6 Luna", "chatgpt-terra": "GPT-6.1 Terra",
               "gpt-5-mini": "GPT-5-mini", "gpt-5-nano": "GPT-5-nano", "gpt-4o-mini": "GPT-4o-mini"}  # ordem das tabelas: 6, 5, 4
MODEL_ORDER = list(MODEL_NAMES)
SYSTEM_ONE = {"jev", "laya", "lev", "decider", "clef", "open-jev"}
KIND_ORDER = ["System One", "Open LLM", "Proprietary LLM"]
KIND_HEADING = {"System One": "System One models", "Open LLM": "Open LLMs (4--8B)", "Proprietary LLM": "Proprietary LLMs (API)"}
# Tabelas principais: os modelos pagos (APIs: Jev e GPT) separados dos abertos (rodam localmente).
PAID_BACKENDS = {"jev", "openai"}
MAIN_TABLES = [   # (arquivo, label, recorte, título, cabeçalho de cada grupo)
    ("results_paid.tex", "tab:paid", "paid",
     "Accuracy (Acc) and macro-F1 (F1), in \\%, of the proprietary models (paid APIs) on each dataset.",
     {"System One": "System One model", "Proprietary LLM": "LLMs"}),
    ("results_open.tex", "tab:open", "open",
     "Accuracy (Acc) and macro-F1 (F1), in \\%, of the open-weight models (run locally) on each dataset.",
     {"System One": "System One models", "Open LLM": "LLMs (4--8B)"}),
]

HEADER = "% Gerado por jev-fact-checking/scripts/export_latex.py -- não edite à mão (rode o script de novo).\n"


def read_predictions(path):
    done = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("output") is not None:
                done[r["id"]] = r
    return list(done.values())


def model_info(tag):
    base, quant = tag, None
    for q in ("-8bit", "-4bit"):
        if tag.endswith(q):
            base, quant = tag[: -len(q)], q[1:]
    backend = MODELS.get(base, {}).get("backend")
    kind = "System One" if backend in SYSTEM_ONE else ("Proprietary LLM" if backend == "openai" else "Open LLM")
    return base, quant, kind


def collect(results_dir):
    runs, totals = [], {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "*", "*", "predictions.jsonl"))):
        tag, dataset, run = path.split(os.sep)[-4:-1]
        if dataset not in REGISTRY or "_n" in run or tag.startswith("mock"):
            continue
        bench = get_benchmark(dataset)
        if (dataset, run) not in totals:
            totals[dataset, run] = len(bench.load(run))
        preds = read_predictions(path)
        if not preds:
            continue
        m = compute_metrics([r["gold"] for r in preds], [r["pred"] for r in preds], bench.label_names)
        base, quant, kind = model_info(tag)
        runs.append(dict(tag=tag, base=base, quant=quant, kind=kind, dataset=dataset, split=run,
                         n=len(preds), total=totals[dataset, run], m=m))
    return runs


def model_label(r):
    return MODEL_NAMES.get(r["base"], r["base"])   # a quantização (8-bit) é dita no texto, não na tabela


def sort_key(tag_base):
    return MODEL_ORDER.index(tag_base) if tag_base in MODEL_ORDER else len(MODEL_ORDER)


def fmt(x, bold=False, partial=False):
    s = f"{100 * x:.1f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    return s + (r"$^\dag$" if partial else "")


def best(values):
    """Maior valor entre execuções completas (as parciais não disputam o negrito)."""
    full = [v for v, partial in values if not partial]
    return max(full) if full else None


def notes(runs, legend=""):
    parts = [legend] if legend else []
    if any(r["n"] < r["total"] for r in runs):
        parts.append(r"$^\dag$Partial run (still in progress): "
                     + "; ".join(f"{model_label(r)} on {DATASET_NAMES[r['dataset']]} {r['n']}/{r['total']}"
                                 for r in runs if r["n"] < r["total"]) + ".")
    return " ".join(parts)


def access(tag):
    """'paid' (API paga: Jev, GPT) ou 'open' (pesos abertos, roda localmente). Um backend de API apontando para um
    servidor próprio (base_url, ex.: o OpenJev servido com vLLM) é aberto."""
    cfg = MODELS.get(model_info(tag)[0], {})
    return "paid" if cfg.get("backend") in PAID_BACKENDS and not cfg.get("base_url") else "open"


def main_table(runs, caption=r"Accuracy (Acc) and macro-F1 (F1), in \%, on each dataset.", label="tab:main",
               headings=None):
    """Acc e F1 macro, modelos x datasets. O negrito é o melhor de cada coluna DENTRO desta tabela."""
    headings = headings or KIND_HEADING
    datasets = [d for d in REGISTRY if any(r["dataset"] == d for r in runs)]
    by = {(r["tag"], r["dataset"]): r for r in runs}
    tags = sorted({r["tag"] for r in runs}, key=lambda t: (KIND_ORDER.index(model_info(t)[2]),
                                                            sort_key(model_info(t)[0]), t))
    cols = "l" + "cc" * len(datasets)
    out = [HEADER, r"\begin{table*}[t]", r"\centering",
           rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
           "Model & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{DATASET_NAMES[d]}}}" for d in datasets) + r" \\",
           "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(datasets))),
           " & " + " & ".join("Acc & F1" for _ in datasets) + r" \\", r"\midrule"]
    bests = {}
    for d in datasets:
        rs = [r for r in runs if r["dataset"] == d]
        bests[d] = (best([(r["m"]["accuracy"], r["n"] < r["total"]) for r in rs]),
                    best([(r["m"]["macro_f1"], r["n"] < r["total"]) for r in rs]))
    kind_prev = None
    for tag in tags:
        kind = model_info(tag)[2]
        if kind != kind_prev:
            if kind_prev is not None:
                out.append(r"\midrule")
            out.append(rf"\multicolumn{{{1 + 2 * len(datasets)}}}{{l}}{{\textit{{{headings[kind]}}}}} \\")
            kind_prev = kind
        any_run = next(r for r in runs if r["tag"] == tag)
        cells = []
        for d in datasets:
            r = by.get((tag, d))
            if r is None:
                cells += ["--", "--"]
                continue
            partial = r["n"] < r["total"]
            acc, f1 = r["m"]["accuracy"], r["m"]["macro_f1"]
            cells += [fmt(acc, not partial and acc == bests[d][0], partial),
                      fmt(f1, not partial and f1 == bests[d][1], partial)]
        out.append(model_label(any_run) + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    n = notes(runs, "Best complete result per column in this table in bold.")
    if n:
        out.append(rf"\par\smallskip\parbox{{\textwidth}}{{\footnotesize {n}}}")
    out.append(r"\end{table*}")
    return "\n".join(out) + "\n"


def per_class_table(runs, dataset):
    rs = sorted([r for r in runs if r["dataset"] == dataset],
                key=lambda r: (KIND_ORDER.index(r["kind"]), sort_key(r["base"]), r["tag"]))
    labels = get_benchmark(dataset).label_names
    name = DATASET_NAMES[dataset]
    abbr = [LABEL_ABBR.get(l, l) for l in labels]
    legend = ", ".join(f"{a} = {l.replace('_', ' ').title() if l.isupper() else l}"
                       for a, l in zip(abbr, labels) if a.lower() != l.lower())
    best_f1 = {l: best([(r["m"]["per_class"][l]["f1"], r["n"] < r["total"]) for r in rs]) for l in labels}
    best_macro = best([(r["m"]["macro_f1"], r["n"] < r["total"]) for r in rs])
    out = [HEADER, r"\begin{table}[t]", r"\centering",
           rf"\caption{{Per-class F1 (\%) on {name} ({rs[0]['split']} split).}}",
           rf"\label{{tab:perclass-{dataset}}}", r"\setlength{\tabcolsep}{4pt}", r"\footnotesize",
           r"\begin{adjustbox}{max width=\columnwidth}", rf"\begin{{tabular}}{{l{'c' * len(labels)}c}}", r"\toprule",
           "Model & " + " & ".join(abbr) + r" & Macro \\", r"\midrule"]
    for r in rs:
        partial = r["n"] < r["total"]
        cells = [fmt(r["m"]["per_class"][l]["f1"], not partial and r["m"]["per_class"][l]["f1"] == best_f1[l],
                     partial) for l in labels]
        cells.append(fmt(r["m"]["macro_f1"], not partial and r["m"]["macro_f1"] == best_macro, partial))
        out.append(model_label(r) + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    n = notes(rs, legend + ".")
    if n:
        out.append(rf"\par\smallskip\parbox{{\columnwidth}}{{\footnotesize {n}}}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def datasets_table():
    out = [HEADER, r"\begin{table}[t]", r"\centering",
           r"\caption{Datasets, with the split we evaluate and the original evidence given to the models.}",
           r"\label{tab:datasets}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize", r"\begin{adjustbox}{max width=\columnwidth}",
           r"\begin{tabular}{llrcl}", r"\toprule",
           r"Dataset & Domain & Claims & Labels & Evidence \\", r"\midrule"]
    for d, cls in REGISTRY.items():
        b = cls()
        if not b.is_downloaded():
            continue
        dom, ev = DATASET_INFO.get(d, ("", ""))
        n = len(b.load(b.default_split))
        out.append(rf"{DATASET_NAMES[d]} ({b.default_split}) & {dom} & {n:,} & {len(b.label_names)} & {ev} \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=os.path.join(ROOT, os.environ.get("RESULTS_DIR", "results")))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "jev-fact-checking-paper", "tables"))
    ap.add_argument("--per-class", action="store_true",
                    help="gera também as tabelas de F1 por classe (perclass_<dataset>.tex; fora do artigo por espaço)")
    ap.add_argument("--single-main", action="store_true",
                    help="gera também a tabela principal única (results_main.tex), com todos os modelos")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = collect(args.results)
    files = {"datasets.tex": datasets_table()}
    for name, label, acc, caption, headings in MAIN_TABLES:
        rs = [r for r in runs if access(r["tag"]) == acc]
        if rs:
            files[name] = main_table(rs, caption, label, headings)
    if runs and args.single_main:
        files["results_main.tex"] = main_table(runs)
    for d in REGISTRY:
        if args.per_class and any(r["dataset"] == d for r in runs):
            files[f"perclass_{d}.tex"] = per_class_table(runs, d)
    for name, text in files.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"{len(runs)} execuções; escrevi {', '.join(files)} em {args.out}")
    for r in runs:
        status = "completo" if r["n"] >= r["total"] else f"parcial {r['n']}/{r['total']}"
        print(f"  {r['tag']:22s} {r['dataset']:13s} {status:18s} acc={r['m']['accuracy']:.4f} "
              f"F1={r['m']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
