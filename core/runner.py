"""Loop de avaliação: carrega o dataset, monta os prompts, gera, extrai o rótulo, salva e mede.

Saída em results/<modelo>/<dataset>/<split>[_n<limit>]/:
  predictions.jsonl  uma linha por claim (id, gold, pred, saída bruta) — retomável
  metrics.json       acurácia, macro-F1, por classe, matriz de confusão (+ métricas extras do dataset)
  prompt_example.txt o 1º prompt, para conferência
e uma linha por execução em results/summary.csv.
"""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Optional

from benchmarks import get_benchmark
from core.metrics import compute_metrics
from core.parsing import parse_label_detail

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_dataset(backend, model_tag: str, model_cfg: dict, dataset: str, split: Optional[str] = None,
                limit: Optional[int] = None, seed: int = 0, output_format: str = "justification",
                include_metadata: bool = True, chunk_size: int = 256, overwrite: bool = False,
                results_dir: str = os.path.join(ROOT, "results")) -> Dict:
    bench = get_benchmark(dataset)
    split = split or bench.default_split
    exs = bench.load(split, limit=limit, seed=seed)
    run_name = split + (f"_n{limit}" if limit else "")
    out_dir = os.path.join(results_dir, model_tag, dataset, run_name)
    os.makedirs(out_dir, exist_ok=True)
    pred_path = os.path.join(out_dir, "predictions.jsonl")
    if overwrite and os.path.exists(pred_path):
        os.remove(pred_path)

    # retomada: reaproveita o que já tem saída; o que falhou (output None) é refeito
    done: Dict[str, dict] = {}
    if os.path.exists(pred_path):
        with open(pred_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("output") is not None:
                    done[r["id"]] = r
    todo = [e for e in exs if e.id not in done]
    print(f"\n== {model_tag} | {dataset}/{split}: {len(exs)} claims, {len(done)} já feitos, "
          f"{len(todo)} a fazer -> {out_dir}", flush=True)

    structured = getattr(backend, "structured", False)   # Jev: pergunta Choice, sem texto livre
    with open(os.path.join(out_dir, "prompt_example.txt"), "w", encoding="utf-8") as f:
        if structured:
            f.write(json.dumps(bench.build_structured(exs[0], include_metadata), indent=2, ensure_ascii=False))
        else:
            msgs0 = bench.build_messages(exs[0], output_format, include_metadata)
            f.write("\n\n".join(f"<<{m['role']}>>\n{m['content']}" for m in msgs0))

    usage0 = dict(getattr(backend, "usage", {}) or {})
    t0 = time.time()
    for b in range(0, len(todo), chunk_size):
        chunk = todo[b:b + chunk_size]
        if structured:
            outs = backend.generate_structured([bench.build_structured(e, include_metadata) for e in chunk])
        else:
            outs = backend.generate([bench.build_messages(e, output_format, include_metadata) for e in chunk])
        with open(pred_path, "a", encoding="utf-8") as f:
            for e, out in zip(chunk, outs):
                if structured:
                    ok = out is not None and out["choice"] in bench.label_names
                    r = {"id": e.id, "gold": e.label, "pred": out["choice"] if ok else None,
                         "parsed_by": "structured" if ok else "none",
                         "output": out["choice"] if out is not None else None,
                         "probabilities": out and out["probabilities"], "confidence": out and out["confidence"],
                         "model_version": out and out["model"]}
                    if out and out.get("extra"):
                        r.update(out["extra"])          # ex.: Laya informa se cortou a evidência
                else:
                    pred, parsed_by = (parse_label_detail(out, bench.labels) if out is not None
                                       else (None, "none"))
                    r = {"id": e.id, "gold": e.label, "pred": pred, "parsed_by": parsed_by, "output": out}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if out is not None:
                    done[e.id] = r
        print(f"   {min(b + chunk_size, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    # métricas só sobre os ids do run atual (o arquivo pode ter linhas repetidas de tentativas)
    scored = [e for e in exs if e.id in done]
    missing = len(exs) - len(scored)
    golds, preds = [done[e.id]["gold"] for e in scored], [done[e.id]["pred"] for e in scored]
    metrics = compute_metrics(golds, preds, bench.label_names)
    if hasattr(backend, "usage"):    # backends de API: tokens gastos nesta execução
        metrics["api_usage"] = {k: v - usage0.get(k, 0) for k, v in backend.usage.items()}
        print(f"   uso da API: {metrics['api_usage']}", flush=True)
    metrics["parsed_by"] = {k: sum(done[e.id].get("parsed_by") == k for e in scored)
                            for k in ("verdict", "exact", "fallback", "structured", "none")}
    metrics.update(bench.extra_metrics(scored, preds))
    metrics.update({"model": model_tag, "model_config": model_cfg, "dataset": dataset, "split": split,
                    "limit": limit, "seed": seed, "output_format": output_format,
                    "include_metadata": include_metadata, "missing": missing,
                    "timestamp": datetime.now().isoformat(timespec="seconds")})
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    if not model_tag.startswith("mock"):   # o mock é só teste do pipeline (results/mock fica fora do git)
        _append_summary(results_dir, metrics)
    print(f"   acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
          f"inválidos={metrics['invalid']} faltando={missing}", flush=True)
    return metrics


def _append_summary(results_dir: str, m: dict) -> None:
    path = os.path.join(results_dir, "summary.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "model", "dataset", "split", "limit", "output_format", "n", "accuracy",
                        "macro_f1", "invalid", "fallback_parse", "missing"])
        w.writerow([m["timestamp"], m["model"], m["dataset"], m["split"], m["limit"] or "", m["output_format"],
                    m["n"], m["accuracy"], m["macro_f1"], m["invalid"], m["parsed_by"]["fallback"], m["missing"]])


def run(model_tag: str, model_cfg: dict, datasets: List[str], splits=None, **kw) -> List[Dict]:
    """`splits`: None (split padrão de cada dataset), um nome ("dev") ou um dict {dataset: split}."""
    from core.models import load_backend

    def split_of(d):
        return splits.get(d) if isinstance(splits, dict) else splits

    for d in datasets:                # falha cedo se faltar dado, antes de carregar o modelo
        get_benchmark(d).load(split_of(d), limit=1)
    backend = load_backend(model_cfg)  # modelo carregado uma vez para todos os datasets
    return [run_dataset(backend, model_tag, model_cfg, d, split=split_of(d), **kw) for d in datasets]
