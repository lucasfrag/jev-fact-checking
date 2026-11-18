"""FEVER — Thorne et al., NAACL 2018 (https://arxiv.org/abs/1803.05355).

O FEVER original só traz IDs de sentenças da Wikipédia (jun/2017). Usamos a versão com o TEXTO
das sentenças gold já resolvido: `copenlu/fever_gold_evidence` (Atanasova et al., 2020), splits
`valid` (= paper_dev) e `test` (= paper_test, com rótulos). Uma linha por conjunto de evidência ->
agrupamos por claim (`original_id`) e unimos as sentenças.

ATENÇÃO (NOT ENOUGH INFO): por construção o FEVER não tem evidência gold para NEI. Nessa versão,
as sentenças dos claims NEI foram obtidas por retrieval pelos autores do copenlu (é o que a
literatura usa para treinar/avaliar verificação 3-classes com evidência). Não fazemos retrieval
aqui — usamos a evidência que vem no dataset — mas use `meta.evidence_source` para separar.

Definições: artigo, Seção 3.2 e Apêndice A.7 (guia da Tarefa 2 — "What does it mean to Support or
Refute a claim"). Os nomes dos rótulos são os do dataset.
"""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from typing import List

from core.benchmark import Benchmark, Example, Label

BASE = "https://huggingface.co/datasets/copenlu/fever_gold_evidence/resolve/main"
FILES = {"dev": "valid.jsonl", "test": "test.jsonl"}

_TOK = [("-LRB-", "("), ("-RRB-", ")"), ("-LSB-", "["), ("-RSB-", "]"), ("-LCB-", "{"), ("-RCB-", "}"),
        ("-COLON-", ":"), ("``", '"'), ("''", '"')]


def detok(s: str) -> str:
    """Desfaz a tokenização PTB do dump da Wikipédia do FEVER (-LRB-, ' ,' etc.)."""
    for a, b in _TOK:
        s = s.replace(a, b)
    s = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+'s\b", "'s", s)
    s = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', s)
    return re.sub(r"\s+", " ", s).strip()


def page_title(t: str) -> str:
    return detok(t.replace("_", " "))


class FEVER(Benchmark):
    name = "fever"
    description = "Synthetic claims vs Wikipedia sentences; SUPPORTS / REFUTES / NOT ENOUGH INFO"
    task = ("Task: Classify whether the claim is supported or refuted by the evidence sentences extracted "
            "from Wikipedia, or whether there is not enough information to make a decision.")
    labels = [
        Label("SUPPORTS",
              "The evidence directly states information that supports the claim, or information that is "
              "synonymous with information in the claim (possibly in conjunction with other evidence sentences).",
              aliases=("SUPPORTED", "SUPPORT")),
        Label("REFUTES",
              "The evidence directly states information that refutes the claim: information that is antonymous "
              "with the claim, that refutes it through negation or quantification, or that is about a different "
              "entity where only one is permitted (e.g. place of birth can only be one place); possibly in "
              "conjunction with other evidence sentences.",
              aliases=("REFUTED", "REFUTE")),
        Label("NOT ENOUGH INFO",
              "The claim cannot be supported or refuted by the information given (e.g. because it is too general, "
              "or too specific).",
              aliases=("NOT ENOUGH INFORMATION", "NEI", "NOTENOUGHINFO", "NOT ENOUGH EVIDENCE")),
    ]
    guidelines = [
        "Apply common-sense reasoning to the evidence, but avoid applying your own world knowledge: base your "
        "decision on the information presented in the evidence.",
        "Ask yourself: if I was given only these sentences, do I have stronger reason to believe the claim is "
        "true (SUPPORTS) or stronger reason to believe the claim is false (REFUTES)?",
        "Differences in verb tense that do not affect the meaning should be ignored.",
        "If a claim tags something to a time period, treat it as such (\"Neil Armstrong was an astronaut in "
        "2013\" can be refuted because he was dead at the time).",
        "A list of films someone was in or jobs a person held is not necessarily exclusive.",
    ]
    splits = ("dev", "test")
    default_split = "test"
    evidence_title = "Evidence (Wikipedia sentences, [page title] sentence)"
    sources = ["https://huggingface.co/datasets/copenlu/fever_gold_evidence",
               "Thorne et al. 2018, arXiv:1803.05355, Sec. 3.2 and Appendix A.7/A.8 (labels and guidelines)"]

    def download(self, force: bool = False) -> None:
        for split, fname in FILES.items():
            path = self.fetch(f"{BASE}/{fname}", fname, force)
            claims: "OrderedDict[int, dict]" = OrderedDict()
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    c = claims.setdefault(r["original_id"], {"claim": r["claim"], "labels": set(),
                                                             "evidence": OrderedDict()})
                    c["labels"].add(r["label"])
                    for title, sid, text in r["evidence"]:
                        c["evidence"].setdefault((title, str(sid)), text)
            exs, dropped = [], 0
            for oid, c in claims.items():
                if len(c["labels"]) != 1:      # rótulo inconsistente entre conjuntos de evidência
                    dropped += 1
                    continue
                label = next(iter(c["labels"]))
                ev = [{"title": t, "sent_id": s, "text": x} for (t, s), x in c["evidence"].items()]
                exs.append(Example(id=str(oid), claim=c["claim"], label=label, evidence=ev,
                                   meta={"evidence_source": "retrieved_by_dataset_authors"
                                         if label == "NOT ENOUGH INFO" else "gold"}))
            if dropped:
                print(f"  [fever] {split}: {dropped} claims descartados (rótulos conflitantes)")
            self.write_split(split, exs)

    def format_evidence(self, ex: Example) -> str:
        if not ex.evidence:
            return "(no evidence)"
        return "\n".join(f"[{page_title(e['title'])}] {detok(e['text'])}" for e in ex.evidence)
