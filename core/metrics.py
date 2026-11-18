"""Métricas de classificação (sem dependências). Predição inválida (None) conta como erro."""
from __future__ import annotations

from typing import Dict, List, Optional


def compute_metrics(golds: List[str], preds: List[Optional[str]], labels: List[str]) -> Dict:
    n = len(golds)
    correct = sum(g == p for g, p in zip(golds, preds))
    per_class, f1s = {}, []
    for l in labels:
        tp = sum(g == l and p == l for g, p in zip(golds, preds))
        fp = sum(g != l and p == l for g, p in zip(golds, preds))
        fn = sum(g == l and p != l for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[l] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                        "support": tp + fn}
        f1s.append(f1)
    cols = labels + ["INVALID"]
    confusion = {g: {c: 0 for c in cols} for g in labels}
    for g, p in zip(golds, preds):
        if g in confusion:
            confusion[g][p if p in labels else "INVALID"] += 1
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "invalid": sum(p is None for p in preds),
        "per_class": per_class,
        "confusion": confusion,   # linhas = gold, colunas = predito
    }
