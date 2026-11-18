"""Climate-FEVER — Diggelmann et al., 2020 (https://arxiv.org/abs/2012.00614).

Dados: https://github.com/tdiggelm/climate-fever-dataset (dataset/climate-fever.jsonl), split único
com 1.535 claims reais sobre clima, cada um com 5 sentenças-evidência da Wikipédia anotadas.

Evidência ORIGINAL: as 5 sentenças (com o título do artigo) que vêm no dataset. Elas foram
selecionadas pelo sistema de retrieval dos AUTORES e depois rotuladas por anotadores. Nós não
fazemos retrieval: usamos exatamente esse conjunto. Os rótulos por sentença (`evidence_label`)
ficam em `meta`, nunca no prompt.

Rótulos (do claim): SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED. Definições: Apêndice D do artigo,
que define o rótulo do claim a partir dos vereditos de cada sentença: "the claim-label is SUPPORTS,
if at least one micro-verdict is SUPPORTS and all others are NOT_ENOUGH_INFO; it is REFUTES, if at
least one micro-verdict is REFUTES and all others are NOT_ENOUGH_INFO; it is NOT_ENOUGH_INFO, if all
micro-verdicts are NOT_ENOUGH_INFO; otherwise the claim-label is DISPUTED." O veredito de cada
sentença (Seção 2.3) é SUPPORTS / REFUTES / NOT_ENOUGH_INFO "depending on whether the evidence is
supporting, refuting, or not giving enough information to validate the given claim".
"""
from __future__ import annotations

import json
from typing import List

from core.benchmark import Benchmark, Example, Label

URL = "https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/main/dataset/climate-fever.jsonl"


class ClimateFEVER(Benchmark):
    name = "climatefever"
    description = "Real climate claims + 5 Wikipedia sentences; SUPPORTS / REFUTES / NOT_ENOUGH_INFO / DISPUTED"
    task = ("Task: Verify a real-world claim about climate change against the evidence sentences from Wikipedia. "
            "First judge each evidence sentence on its own (does it support the claim, refute it, or not give "
            "enough information to validate it?), then combine these judgments into the claim label below.")
    labels = [
        Label("SUPPORTS",
              "At least one evidence sentence supports the claim and all the others do not give enough "
              "information (none refutes it).",
              aliases=("SUPPORTED", "SUPPORT")),
        Label("REFUTES",
              "At least one evidence sentence refutes the claim and all the others do not give enough "
              "information (none supports it).",
              aliases=("REFUTED", "REFUTE")),
        Label("NOT_ENOUGH_INFO",
              "None of the evidence sentences supports or refutes the claim: all of them do not give enough "
              "information to validate it.",
              aliases=("NOT ENOUGH INFO", "NOT ENOUGH INFORMATION", "NEI", "NOT ENOUGH EVIDENCE")),
        Label("DISPUTED",
              "There is both supporting and refuting evidence for the claim among the evidence sentences.",
              aliases=("CONFLICTING", "CONFLICTING EVIDENCE")),
    ]
    guidelines = [
        "Evidence that covers only some facets of the claim does not give enough information to validate it.",
    ]
    splits = ("test",)
    default_split = "test"
    evidence_title = "Evidence (Wikipedia sentences, [article title] sentence)"
    sources = ["https://github.com/tdiggelm/climate-fever-dataset",
               "Diggelmann et al. 2020, arXiv:2012.00614, Sec. 2.3 and Appendix D (labels)"]

    def download(self, force: bool = False) -> None:
        path = self.fetch(URL, "climate-fever.jsonl", force)
        exs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                c = json.loads(line)
                exs.append(Example(
                    id=str(c["claim_id"]), claim=c["claim"].strip(), label=c["claim_label"],
                    evidence=[{"title": e["article"], "text": e["evidence"]} for e in c["evidences"]],
                    meta={"evidence_labels": [e["evidence_label"] for e in c["evidences"]],
                          "votes": [e.get("votes") for e in c["evidences"]]}))
        self.write_split("test", exs)

    def format_evidence(self, ex: Example) -> str:
        return "\n".join(f"{i}. [{e['title'].replace('_', ' ')}] {e['text'].strip()}"
                         for i, e in enumerate(ex.evidence, 1)) or "(no evidence)"
