"""VitaminC — Schuster et al., NAACL 2021 (https://arxiv.org/abs/2103.08541).

Dados: https://huggingface.co/datasets/tals/vitaminc (dev.jsonl, test.jsonl; o train com 370k pares
não é baixado). Cada linha é um par claim-evidência: UMA sentença da Wikipédia (+ título da página).

Estrutura contrastiva: o mesmo claim aparece com a versão ANTES e DEPOIS de uma revisão da
Wikipédia, e o rótulo muda com a evidência. Parte das revisões é real (Wikipédia) e parte é
sintética (escrita por anotadores sobre claims do FEVER e, portanto, pode ser contrafactual). Por
isso o veredito tem que seguir a evidência dada, e não o conhecimento do modelo. O
`metrics.json` traz as métricas separadas por `revision_type` (real / synthetic).

Definições: Seção 4 do artigo — rel(c, s): a evidência s "can either support c (SUP), refute it
(REF), or not contain enough information (NEI)" — e Seção 3.2: "When an explicit contradiction was
not possible, a not enough information (NEI) relation was used." Nomes dos rótulos = os do arquivo
(os mesmos do FEVER).

Tamanho: o test tem 55.197 pares (16.487 claims-base). Use --limit para amostrar.
"""
from __future__ import annotations

import json
from typing import List, Optional

from core.benchmark import Benchmark, Example, Label
from benchmarks.fever.benchmark import detok

BASE = "https://huggingface.co/datasets/tals/vitaminc/resolve/main"


class VitaminC(Benchmark):
    name = "vitaminc"
    description = "Contrastive Wikipedia revisions (real + synthetic), 1 evidence sentence; SUPPORTS / REFUTES / NEI"
    task = ("Task: Determine whether the evidence sentence from Wikipedia supports the claim, refutes it, or "
            "does not contain enough information to verify it. The evidence may come from any revision of the "
            "article, including revisions that changed the facts: judge the claim against this evidence only, "
            "even if it disagrees with what you know.")
    labels = [
        Label("SUPPORTS", "The evidence supports the claim.",
              aliases=("SUPPORTED", "SUPPORT", "SUP")),
        Label("REFUTES", "The evidence refutes (explicitly contradicts) the claim.",
              aliases=("REFUTED", "REFUTE", "REF")),
        Label("NOT ENOUGH INFO",
              "The evidence does not contain enough information to support or refute the claim; an explicit "
              "contradiction is not possible.",
              aliases=("NOT ENOUGH INFORMATION", "NEI", "NOTENOUGHINFO", "NOT ENOUGH EVIDENCE")),
    ]
    guidelines = [
        "The verdict must be conditioned on the given evidence: the same claim can be supported by one version "
        "of a sentence and refuted by a slightly revised version (e.g. a changed number or date).",
        "Pay close attention to quantities, dates and comparisons (e.g. \"more than z\" is supported if the "
        "evidence states a value x > z and refuted otherwise).",
    ]
    splits = ("dev", "test")
    default_split = "test"
    evidence_title = "Evidence ([page title] sentence)"
    sources = ["https://huggingface.co/datasets/tals/vitaminc", "https://github.com/TalSchuster/VitaminC",
               "Schuster et al. 2021, arXiv:2103.08541, Sec. 3.2 and 4 (labels)"]

    def download(self, force: bool = False) -> None:
        for split in self.splits:
            path = self.fetch(f"{BASE}/{split}.jsonl", f"{split}.jsonl", force)
            exs = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    exs.append(Example(
                        id=r["unique_id"], claim=detok(r["claim"]), label=r["label"],
                        evidence=[{"title": r.get("page") or "", "text": r["evidence"]}],
                        meta={"case_id": r["case_id"], "revision_type": r["revision_type"],
                              "wiki_revision_id": r.get("wiki_revision_id"), "fever_id": r.get("FEVER_id")}))
            self.write_split(split, exs)

    def format_evidence(self, ex: Example) -> str:
        lines = []
        for e in ex.evidence:
            text = detok(e["text"].replace("�", " "))
            lines.append(f"[{detok(e['title'].replace('_', ' '))}] {text}" if e["title"] else text)
        return "\n".join(lines) or "(no evidence)"

    def extra_metrics(self, examples: List[Example], preds: List[Optional[str]]) -> dict:
        from core.metrics import compute_metrics
        out = {}
        for rt in ("real", "synthetic"):
            idx = [i for i, e in enumerate(examples) if e.meta.get("revision_type") == rt]
            if idx:
                m = compute_metrics([examples[i].label for i in idx], [preds[i] for i in idx], self.label_names)
                out[f"revision_{rt}"] = {k: m[k] for k in ("n", "accuracy", "macro_f1", "per_class")}
        return out
