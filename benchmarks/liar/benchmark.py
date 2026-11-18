"""LIAR — Wang, ACL 2017 (https://arxiv.org/abs/1705.00648), com evidência do LIAR-PLUS.

O LIAR original NÃO tem evidência (só declaração + metadados). O LIAR-PLUS (Alhindi et al., FEVER
Workshop 2018, https://github.com/Tariq60/LIAR-PLUS) acrescenta a JUSTIFICATIVA: frases extraídas
do artigo do PolitiFact (seção "Our ruling", ou as 5 últimas frases), removendo as que contêm
palavras ligadas ao veredito. É a evidência original usada na literatura para LIAR com evidência.

VERSÃO: usamos a v1 (commit 42d9791, indicada no README do repo). A v2 (arquivos atuais *2.tsv)
tem justificativas DESALINHADAS dos claims (issue #4 do repo; medimos: o sobrenome do speaker
aparece na justificativa em ~74% das linhas da v1 contra 10% no train e 42% no test da v2).
A v2 só ampliou a lista de palavras proibidas; então reaplicamos essa regra da v2
(`forbidden_words.txt`) às frases da v1: remove ~6% das frases. `FILTER_VERDICT_WORDS = False`
desliga isso. A justificativa v1 sem filtro fica em `meta.justification_v1`.

Rótulos: os 6 do Truth-O-Meter do PolitiFact. No arquivo, "barely-true" é o nome antigo de
"Mostly False". Definições VERBATIM da metodologia do PolitiFact:
https://www.politifact.com/article/2018/feb/12/principles-truth-o-meter-politifacts-methodology-i/

Colunas do TSV v1: 0 id, 1 label, 2 statement, 3 subject, 4 speaker, 5 job title, 6 state,
7 party, 8-12 contagens do histórico do speaker (NÃO usadas: vazam o rótulo), 13 context,
14 justification.
"""
from __future__ import annotations

import re
from typing import List, Optional

from core.benchmark import Benchmark, Example, Label

V1 = "42d9791cee78f275a9f865387b958f4f29049241"
BASE = f"https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/{V1}/dataset"
FORBIDDEN_URL = "https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/forbidden_words.txt"
FILES = {"train": "train.tsv", "dev": "valid.tsv", "test": "test.tsv"}
FILTER_VERDICT_WORDS = True
_NEW_ROW = re.compile(r"^[^\t]*\.json\t")
_SENT = re.compile(r'(?<=[.!?])\s*(?=[A-Z"\u201c])')


def read_liar_plus(path: str) -> List[List[str]]:
    """O TSV tem justificativas com quebras de linha: uma linha que não começa com `<id>.json\\t`
    é continuação da linha anterior."""
    rows: List[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if _NEW_ROW.match(line) or not rows:
                rows.append(line)
            else:
                rows[-1] += " " + line
    return [r.split("\t") for r in rows]


class LIAR(Benchmark):
    name = "liar"
    description = "PolitiFact statements + LIAR-PLUS justification; 6 Truth-O-Meter labels"
    task = ("Task: Rate the truthfulness of a statement made by a public figure, using PolitiFact's "
            "Truth-O-Meter, based on the evidence from the fact-checking report. The burden of proof is on "
            "the speaker.")
    labels = [
        Label("TRUE", "The statement is accurate and there's nothing significant missing.",
              raw=("true",)),
        Label("MOSTLY TRUE", "The statement is accurate but needs clarification or additional information.",
              aliases=("MOSTLY-TRUE",), raw=("mostly-true",)),
        Label("HALF TRUE", "The statement is partially accurate but leaves out important details or takes "
                           "things out of context.",
              aliases=("HALF-TRUE",), raw=("half-true",)),
        Label("MOSTLY FALSE", "The statement contains an element of truth but ignores critical facts that "
                              "would give a different impression.",
              aliases=("MOSTLY-FALSE", "BARELY TRUE", "BARELY-TRUE"), raw=("barely-true",)),
        Label("FALSE", "The statement is not accurate.", raw=("false",)),
        Label("PANTS ON FIRE", "The statement is not accurate and makes a ridiculous claim.",
              aliases=("PANTS-ON-FIRE", "PANTS FIRE", "PANTS-FIRE"), raw=("pants-fire",)),
    ]
    guidelines = []
    splits = ("train", "dev", "test")
    default_split = "test"
    evidence_title = "Evidence (excerpts from the PolitiFact report)"
    sources = ["https://github.com/Tariq60/LIAR-PLUS",
               "Wang 2017, arXiv:1705.00648 (LIAR); PolitiFact Truth-O-Meter principles (label definitions)"]

    # agrupamento usado na literatura para LIAR binário
    BINARY = {"TRUE": "true", "MOSTLY TRUE": "true", "HALF TRUE": "true",
              "MOSTLY FALSE": "false", "FALSE": "false", "PANTS ON FIRE": "false"}

    def download(self, force: bool = False) -> None:
        raw2label = {r: l.name for l in self.labels for r in l.raw}
        words = sorted({w.strip().lower() for w in
                        open(self.fetch(FORBIDDEN_URL, "forbidden_words.txt", force), encoding="utf-8")
                        if w.strip()}, key=len, reverse=True)
        forbidden = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)
        for split, fname in FILES.items():
            rows = read_liar_plus(self.fetch(f"{BASE}/{fname}", fname, force))
            exs, no_ev, bad = [], 0, 0
            for r in rows:
                if len(r) < 14 or r[1] not in raw2label:
                    bad += 1
                    continue
                justification = r[14].strip() if len(r) > 14 else ""
                sents = [x.strip() for x in _SENT.split(justification) if x.strip()]
                if FILTER_VERDICT_WORDS:
                    sents = [x for x in sents if not forbidden.search(x)]
                if not sents:                # sem evidência -> fora (queremos decisão baseada em evidência)
                    no_ev += 1
                    continue
                exs.append(Example(
                    id=r[0].replace(".json", ""), claim=r[2].strip(), label=raw2label[r[1]],
                    evidence=sents,
                    meta={"raw_label": r[1], "subject": r[3], "speaker": r[4], "job_title": r[5],
                          "state": r[6], "party": r[7], "context": r[13], "justification_v1": justification}))
            print(f"  [liar] {split}: {no_ev} sem justificativa e {bad} linhas inválidas descartadas")
            self.write_split(split, exs)

    def claim_metadata(self, ex: Example) -> List[tuple]:
        m = ex.meta
        speaker = m.get("speaker", "").replace("-", " ").strip()
        if speaker and m.get("job_title"):
            speaker += f" ({m['job_title']})"
        return [("Speaker", speaker), ("Party", m.get("party", "").replace("-", " ")),
                ("Context", m.get("context"))]

    def format_evidence(self, ex: Example) -> str:
        return " ".join(ex.evidence) if ex.evidence else "(no evidence)"

    def extra_metrics(self, examples: List[Example], preds: List[Optional[str]]) -> dict:
        from core.metrics import compute_metrics
        g = [self.BINARY[e.label] for e in examples]
        p = [self.BINARY.get(x) if x else None for x in preds]
        m = compute_metrics(g, p, ["true", "false"])
        return {"binary": {k: m[k] for k in ("accuracy", "macro_f1", "per_class")}}
