"""SciFact — Wadden et al., EMNLP 2020 (https://arxiv.org/abs/2004.14974).

Dados: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
O teste não tem rótulos públicos -> avaliamos no `dev` (300 claims).

Evidência ORIGINAL: os abstracts CITADOS pelo claim (`cited_doc_ids`), que são exatamente os
abstracts que os anotadores leram para rotular. Claims NOINFO também têm abstracts citados
(sem evidência) — então todo claim recebe o mesmo tipo de entrada, sem retrieval e sem vazar o
rótulo pela quantidade/forma da evidência (por isso NÃO usamos só as frases-rationale).

Rótulos: o artigo usa SUPPORTS / REFUTES / NOINFO (no arquivo: SUPPORT / CONTRADICT / evidência
vazia). Cada claim tem um único rótulo (o artigo afirma que nunca há suporte e contradição juntos).
Definições: guia de anotação de evidência do SciFact, Seções 3.2 (direção) e 3.3 (força):
https://scifact.s3-us-west-2.amazonaws.com/doc/evidence-annotation-instructions.pdf
"""
from __future__ import annotations

import json
import os
import tarfile
from typing import List

from core.benchmark import Benchmark, Example, Label

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
RAW2LABEL = {"SUPPORT": "SUPPORTS", "CONTRADICT": "REFUTES"}


class SciFact(Benchmark):
    name = "scifact"
    description = "Expert-written biomedical claims vs cited abstracts; SUPPORTS / REFUTES / NOINFO"
    task = ("Task: Verify a scientific claim against the abstract(s) of the scientific article(s) cited for "
            "it. Decide whether the abstracts support the claim, refute (contradict) it, or provide no "
            "relevant evidence.")
    labels = [
        Label("SUPPORTS",
              "You have more reason to believe the claim is true after reading the abstract(s): some set of "
              "sentences, taken together in the context of the abstract, provides reasonable support that the "
              "claim is true.",
              aliases=("SUPPORT", "SUPPORTED")),
        Label("REFUTES",
              "You have more reason to believe the claim is false after reading the abstract(s): some set of "
              "sentences, taken together in the context of the abstract, contradicts the claim.",
              aliases=("REFUTE", "REFUTED", "CONTRADICTS", "CONTRADICT", "CONTRADICTED")),
        Label("NOINFO",
              "The abstract(s) do not provide any relevant evidence to support or contradict the claim.",
              aliases=("NO INFO", "NOT ENOUGH INFO", "NEI", "NO EVIDENCE", "NOT ENOUGH EVIDENCE")),
    ]
    guidelines = [
        "If the evidence supports a special case of the claim (or the exact claim), this counts as support "
        "(\"smoking causes lung cancer in men\" supports \"smoking causes cancer\").",
        "If the evidence only supports a generalization of the claim or leaves conditions stated in the claim "
        "unsatisfied, ask: if the minimally re-written claim were true, would that make me more confident in "
        "the original claim? If not, choose NOINFO.",
        "Withhold scientific skepticism: whether the methodology seems flawed should not affect your "
        "conclusion. Take the authors' words at face value.",
        "Evidence may report new findings from the study or findings from previous work; both count.",
        "Watch out for double and triple negatives (e.g. \"We failed to conclude that aspirin cures "
        "headaches\"). Acronyms and synonyms (e.g. HIV for human immunodeficiency virus) count as matches.",
    ]
    splits = ("train", "dev")
    default_split = "dev"
    evidence_title = "Evidence (cited abstracts)"
    sources = ["https://github.com/allenai/scifact",
               "Wadden et al. 2020, arXiv:2004.14974; SciFact evidence annotation guide Sec. 3.2-3.3"]

    def download(self, force: bool = False) -> None:
        tar = self.fetch(URL, "data.tar.gz", force)
        out = os.path.join(self.raw_dir, "extracted")
        if force or not os.path.exists(os.path.join(out, "data", "corpus.jsonl")):
            with tarfile.open(tar) as t:
                t.extractall(out, filter="data")
        d = os.path.join(out, "data")
        corpus = {}
        with open(os.path.join(d, "corpus.jsonl"), encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                corpus[doc["doc_id"]] = doc
        for split in self.splits:
            exs = []
            with open(os.path.join(d, f"claims_{split}.jsonl"), encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    labels = {RAW2LABEL[e["label"]] for evs in c["evidence"].values() for e in evs}
                    if len(labels) > 1:
                        raise ValueError(f"claim {c['id']} com rótulos conflitantes: {labels}")
                    label = labels.pop() if labels else "NOINFO"
                    ev_ids = {int(k) for k in c["evidence"]}
                    docs = [{"doc_id": i, "title": corpus[i]["title"], "sentences": corpus[i]["abstract"],
                             "has_gold_evidence": i in ev_ids}
                            for i in c["cited_doc_ids"]]
                    rationales = {k: [e["sentences"] for e in v] for k, v in c["evidence"].items()}
                    exs.append(Example(id=str(c["id"]), claim=c["claim"], label=label, evidence=docs,
                                       meta={"rationales": rationales}))
            self.write_split(split, exs)

    def format_evidence(self, ex: Example) -> str:
        if not ex.evidence:
            return "(no evidence)"
        blocks = []
        for i, doc in enumerate(ex.evidence, 1):
            blocks.append(f"[Abstract {i}] Title: {doc['title']}\n" + " ".join(s.strip() for s in doc["sentences"]))
        return "\n\n".join(blocks)
