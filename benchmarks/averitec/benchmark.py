"""AVeriTeC — Schlichtkrull et al., NeurIPS 2023 (Datasets & Benchmarks).

Dados: https://github.com/MichSchli/AVeriTeC (data/train.json, data/dev.json).
O split de teste original não tem rótulos públicos -> avaliamos no `dev` (500 claims), como a literatura.

Evidência ORIGINAL: pares pergunta-resposta escritos pelos anotadores (com as respostas
extraídas/abstraídas de fontes web). NÃO usamos o campo `justification` (é a justificativa
do veredito escrita pelo anotador — vazaria o rótulo).

Definições dos rótulos: Apêndice J.3.4 do artigo (guia de anotação, "Labels"),
https://arxiv.org/abs/2305.13117 — texto do guia, só encurtado nos exemplos.
Os nomes dos rótulos são os do arquivo/avaliador oficial (eval.py).
"""
from __future__ import annotations

import json
from typing import List

from core.benchmark import Benchmark, Example, Label

BASE = "https://raw.githubusercontent.com/MichSchli/AVeriTeC/main/data"


class AVeriTeC(Benchmark):
    name = "averitec"
    description = "Real-world claims (fact-checking sites) + QA evidence; 4 labels"
    task = ("Task: Determine the veracity of a real-world claim using the question-answer evidence "
            "collected from the web. Assume that everything reported in the evidence is accurate.")
    labels = [
        Label("Supported",
              "The claim is supported by the arguments and evidence presented.",
              aliases=("SUPPORTED", "SUPPORTS", "SUPPORT")),
        Label("Refuted",
              "The claim is contradicted by the arguments and evidence presented.",
              aliases=("REFUTED", "REFUTES", "REFUTE")),
        Label("Not Enough Evidence",
              "There is not enough evidence to support or refute the claim. The evidence either directly "
              "argues that appropriate evidence cannot be found, or leaves some aspect of the claim neither "
              "supported nor refuted.",
              aliases=("NOT ENOUGH EVIDENCE", "NEI", "NOT ENOUGH INFO", "NOT ENOUGH INFORMATION")),
        Label("Conflicting Evidence/Cherrypicking",
              "The claim is misleading due to conflicting evidence/cherry-picking, but not explicitly refuted. "
              "This includes cherry-picking, true-but-misleading claims (e.g. the claim \"Alice has never lost "
              "an election\" with evidence showing Alice has only ever run unopposed), as well as cases where "
              "conflicting or internally contradictory evidence can be found. Conflicting evidence may also be "
              "relevant if a situation has recently changed, and the claim fails to mention this.",
              aliases=("Conflicting Evidence/Cherry-picking", "Conflicting Evidence", "Cherrypicking",
                       "Cherry-picking", "CONFLICTING EVIDENCE CHERRYPICKING")),
    ]
    guidelines = [
        "Many fact-checking agencies mark claims as refuted (or similar) if supporting evidence does not "
        "exist, without giving any refuting evidence. Use Not Enough Evidence for this case.",
        "In situations where evidence can be found that the claim is unlikely, even if the evidence is not "
        "conclusive, Refuted may be used; use your own judgment.",
    ]
    splits = ("train", "dev")
    default_split = "dev"
    evidence_title = "Evidence (question-answer pairs)"
    sources = ["https://github.com/MichSchli/AVeriTeC",
               "Schlichtkrull et al. 2023, arXiv:2305.13117, Appendix J.3.4 (labels)"]

    def download(self, force: bool = False) -> None:
        for split in self.splits:
            raw = json.load(open(self.fetch(f"{BASE}/{split}.json", f"{split}.json", force), encoding="utf-8"))
            exs = []
            for i, c in enumerate(raw):
                qa = []
                for q in c.get("questions") or []:
                    answers = [{"answer": a.get("answer", ""),
                                "answer_type": a.get("answer_type", ""),
                                "boolean_explanation": a.get("boolean_explanation", "")}
                               for a in q.get("answers") or []]
                    qa.append({"question": q.get("question", ""), "answers": answers})
                exs.append(Example(
                    id=f"{split}-{i}", claim=c["claim"], label=c["label"], evidence=qa,
                    meta={"speaker": c.get("speaker"), "claim_date": c.get("claim_date"),
                          "reporting_source": c.get("reporting_source"),
                          "claim_types": c.get("claim_types"),
                          "justification": c.get("justification")}))  # só para análise, nunca vai ao prompt
            self.write_split(split, exs)

    def claim_metadata(self, ex: Example) -> List[tuple]:
        return [("Speaker", ex.meta.get("speaker")), ("Claim date", ex.meta.get("claim_date"))]

    def format_evidence(self, ex: Example) -> str:
        if not ex.evidence:
            return "(no evidence)"
        lines = []
        for i, q in enumerate(ex.evidence, 1):
            lines.append(f"Q{i}: {q['question']}")
            answers = q["answers"] or [{"answer": "No answer could be found.", "answer_type": "Unanswerable"}]
            for j, a in enumerate(answers):
                tag = f"A{i}" if len(answers) == 1 else f"A{i}.{j + 1}"
                text = a.get("answer") or ""
                if a.get("answer_type") == "Unanswerable" and not text.strip():
                    text = "No answer could be found."
                if a.get("boolean_explanation"):
                    text = f"{text}. {a['boolean_explanation']}"
                lines.append(f"{tag}: {text}")
        return "\n".join(lines)
