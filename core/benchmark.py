"""Classe base de um benchmark de fact-checking.

Cada dataset (pasta em `benchmarks/<nome>/`) define uma subclasse de `Benchmark` com:
  - os RÓTULOS do próprio dataset e a definição oficial de cada um (artigo / guia de anotação);
  - a descrição da tarefa e as regras de anotação que mudam a decisão;
  - `download()`: baixa os arquivos originais e grava o formato normalizado em `data/<split>.jsonl`;
  - `format_evidence()`: transforma a evidência ORIGINAL do dataset (sem retrieval) em texto.

O prompt é montado aqui com o mesmo esqueleto para todos os datasets; só mudam
tarefa, rótulos/definições, regras e evidência.
"""
from __future__ import annotations

import json
import os
import random
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


@dataclass
class Label:
    name: str                 # rótulo mostrado ao modelo, usado também nas métricas
    definition: str           # definição oficial (artigo / guia de anotação)
    aliases: tuple = ()       # outras grafias aceitas na resposta do modelo
    raw: tuple = ()           # valores do arquivo original que mapeiam para este rótulo


@dataclass
class Example:
    id: str
    claim: str
    label: str                # rótulo gold, já em `Label.name`
    evidence: list            # evidência original estruturada (formato próprio de cada dataset)
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


SYSTEM_PROMPT = (
    "You are an expert fact-checker. You assess the veracity of claims using only the evidence "
    "you are given, following the labeling guidelines exactly."
)


class Benchmark:
    name: str = ""
    description: str = ""          # 1 linha, aparece em `main.py --list`
    task: str = ""                 # primeira parte do prompt
    labels: List[Label] = []
    guidelines: List[str] = []     # regras do guia de anotação que entram no prompt
    splits: tuple = ()
    default_split: str = ""
    evidence_title: str = "Evidence"
    sources: List[str] = []        # de onde vieram dados e definições (vai para o README/metrics)

    # ------------------------------------------------------------------ caminhos
    @property
    def dir(self) -> str:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "benchmarks", self.name)

    @property
    def data_dir(self) -> str:
        return os.path.join(self.dir, "data")

    @property
    def raw_dir(self) -> str:
        return os.path.join(self.data_dir, "raw")

    def split_path(self, split: str) -> str:
        return os.path.join(self.data_dir, f"{split}.jsonl")

    def is_downloaded(self) -> bool:
        return all(os.path.exists(self.split_path(s)) for s in self.splits)

    # ------------------------------------------------------------------ dados
    def download(self, force: bool = False) -> None:
        raise NotImplementedError

    def fetch(self, url: str, filename: str, force: bool = False) -> str:
        """Baixa `url` para `data/raw/<filename>` (pula se já existir)."""
        os.makedirs(self.raw_dir, exist_ok=True)
        path = os.path.join(self.raw_dir, filename)
        if force or not os.path.exists(path):
            print(f"  [{self.name}] baixando {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "fact-checking-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(path + ".part", "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(path + ".part", path)
        return path

    def write_split(self, split: str, examples: List[Example]) -> None:
        os.makedirs(self.data_dir, exist_ok=True)
        with open(self.split_path(split), "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(ex.to_json() + "\n")
        dist: Dict[str, int] = {}
        for ex in examples:
            dist[ex.label] = dist.get(ex.label, 0) + 1
        print(f"  [{self.name}] {split}: {len(examples)} exemplos {dist}", flush=True)

    def load(self, split: Optional[str] = None, limit: Optional[int] = None, seed: int = 0) -> List[Example]:
        """Lê o split normalizado. `limit` = amostra aleatória (semente fixa) de N exemplos."""
        split = split or self.default_split
        if split not in self.splits:
            raise ValueError(f"{self.name}: split '{split}' não existe (opções: {self.splits})")
        path = self.split_path(split)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} não existe — rode `python download_data.py {self.name}`")
        with open(path, encoding="utf-8") as f:
            exs = [Example(**json.loads(l)) for l in f if l.strip()]
        if limit and limit < len(exs):
            idx = sorted(random.Random(seed).sample(range(len(exs)), limit))
            exs = [exs[i] for i in idx]
        return exs

    # ------------------------------------------------------------------ prompt
    @property
    def label_names(self) -> List[str]:
        return [l.name for l in self.labels]

    def format_claim(self, ex: Example, include_metadata: bool = True) -> str:
        """Claim + metadados originais (quem disse, quando...). Subclasses definem `claim_metadata`."""
        lines = [f"Claim: {ex.claim}"]
        if include_metadata:
            for k, v in self.claim_metadata(ex):
                if v:
                    lines.append(f"{k}: {v}")
        return "\n".join(lines)

    def claim_metadata(self, ex: Example) -> List[tuple]:
        return []

    def format_evidence(self, ex: Example) -> str:
        raise NotImplementedError

    def build_messages(self, ex: Example, output_format: str = "justification",
                       include_metadata: bool = True) -> List[dict]:
        label_block = "\n".join(f"- {l.name}: {l.definition}" for l in self.labels)
        options = " | ".join(self.label_names)
        parts = [
            self.task,
            self.format_claim(ex, include_metadata),
            f"{self.evidence_title}:\n{self.format_evidence(ex)}",
            f"Verdict labels:\n{label_block}",
        ]
        if self.guidelines:
            parts.append("Labeling guidelines:\n" + "\n".join(f"- {g}" for g in self.guidelines))
        if output_format == "label_only":
            parts.append(f"Answer with the verdict label only, written exactly as above: {options}")
        elif output_format == "justification":
            parts.append("Respond in exactly this format:\n"
                         "Justification: <a brief explanation grounded in the evidence>\n"
                         f"Verdict: <one of: {options}>")
        else:
            raise ValueError(f"output_format desconhecido: {output_format}")
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(parts)}]

    # ------------------------------------------------------------------ requisição estruturada (Jev)
    def build_structured(self, ex: Example, include_metadata: bool = True) -> dict:
        """Mesmo conteúdo do prompt, no formato de uma pergunta Choice (System One / Jev):
        `state` = claim + metadados + evidência (o mesmo texto que os LLMs veem);
        `instructions` = tarefa + regras; `criteria` = {rótulo: definição oficial}."""
        state = {"claim": ex.claim}
        if include_metadata:
            for k, v in self.claim_metadata(ex):
                if v:
                    state[k.lower().replace(" ", "_")] = v
        state["evidence"] = self.format_evidence(ex)
        task = self.task.removeprefix("Task: ")
        instructions = {
            "task": task,
            "question": "What is the verdict for `claim`, based only on `evidence`?",
            "guidelines": list(self.guidelines) + [
                "Use only the information in `evidence` (and the claim's own details), not outside knowledge."],
        }
        return {"state": state, "instructions": instructions,
                "criteria": {l.name: l.definition for l in self.labels}}

    # ------------------------------------------------------------------ métricas extras
    def extra_metrics(self, examples: List[Example], preds: List[Optional[str]]) -> dict:
        """Métricas específicas do dataset (ex.: LIAR binário)."""
        return {}
