"""Extrai o rótulo da resposta do modelo."""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from core.benchmark import Label

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_reasoning(text: str) -> str:
    """Remove blocos <think>...</think> (Qwen3, DeepSeek). Se o <think> não fechou (estourou
    max_tokens), não há resposta final -> string vazia."""
    text = _THINK.sub("", text or "")
    if "</think>" in text:                 # template que já abriu o <think> no prompt
        text = text.rsplit("</think>", 1)[1]
    elif re.search(r"<think>", text, re.I):
        return ""
    return text.strip()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def _candidates(labels: List[Label]):
    """(forma normalizada, rótulo) — mais longas primeiro, para 'MOSTLY TRUE' vencer 'TRUE'."""
    cands = {}
    for l in labels:
        for form in (l.name, *l.aliases):
            cands.setdefault(norm(form), l.name)
    return sorted(cands.items(), key=lambda kv: -len(kv[0]))


def _match_last(text: str, cands) -> Optional[str]:
    """Rótulo que aparece por ÚLTIMO no texto (palavras inteiras, sem sobreposição)."""
    t = f" {norm(text)} "
    hits = []
    for form, label in cands:
        for m in re.finditer(rf"(?<= ){re.escape(form)}(?= )", t):
            span = (m.start(), m.end())
            if not any(s < span[1] and span[0] < e for s, e, _ in hits):
                hits.append((span[0], span[1], label))
    return max(hits)[2] if hits else None


def parse_label_detail(text: str, labels: List[Label]) -> Tuple[Optional[str], str]:
    """Retorna (rótulo, regra usada):
      "verdict"  -> linha 'Verdict: X' (a última);
      "exact"    -> a resposta inteira é o rótulo;
      "fallback" -> não seguiu o formato: último rótulo citado no texto (menos confiável);
      "none"     -> nada reconhecido (conta como erro nas métricas)."""
    t = strip_reasoning(text)
    if not t:
        return None, "none"
    cands = _candidates(labels)
    exact = dict(cands)

    verdicts = re.findall(r"verdict\W{0,4}\s*[:\-]\s*(.+)", t, re.I)
    if not verdicts:   # 'Verdict' sozinho numa linha e o rótulo na seguinte
        verdicts = re.findall(r"verdict\W*\s*\n\s*(.+)", t, re.I)
    for v in reversed(verdicts):
        nv = norm(v)
        if nv in exact:
            return exact[nv], "verdict"
        hit = _match_last(v, cands)
        if hit:
            return hit, "verdict"

    nt = norm(t)
    if nt in exact:
        return exact[nt], "exact"
    hit = _match_last(t, cands)
    return (hit, "fallback") if hit else (None, "none")


def parse_label(text: str, labels: List[Label]) -> Optional[str]:
    return parse_label_detail(text, labels)[0]
