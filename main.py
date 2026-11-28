"""Fact-checking com LLMs: o modelo dá o veredito a partir da evidência ORIGINAL de cada dataset.

Edite a seção CONFIGURAÇÃO abaixo (ou passe as opções na linha de comando) e rode:

    python main.py                                   # usa MODEL / DATASETS daqui
    python main.py --model qwen3-8b --datasets liar scifact --limit 50
    python main.py --show-prompt --datasets averitec  # só imprime um prompt de exemplo
    python main.py --show-prompt --model jev           # a requisição que vai para o Jev
    python main.py --list                            # lista modelos e datasets

Rode `python download_data.py` uma vez antes. Detalhes no README.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Tudo dentro da pasta do projeto (como no scripts/env.sh): pesos do HF em hf-cache/ e caches de Triton/CUDA/vLLM em
# .cache/, a menos que já venham definidos no ambiente. Precisa vir antes de qualquer import de torch/transformers.
_ROOT = Path(__file__).resolve().parent
for _var, _sub in {"HF_HOME": "hf-cache", "XDG_CACHE_HOME": ".cache", "TRITON_HOME": ".cache",
                   "TRITON_CACHE_DIR": ".cache/triton", "CUDA_CACHE_PATH": ".cache/nv",
                   "TORCHINDUCTOR_CACHE_DIR": ".cache/torchinductor"}.items():
    os.environ.setdefault(_var, str(_ROOT / _sub))

from benchmarks import REGISTRY, get_benchmark

# ====================================================================== CONFIGURAÇÃO
# Modelos do HF de ~8B rodando direto com `transformers` (core/models.py, HFBackend):
#   bf16, device_map="auto", geração gulosa (temperature=0), max_tokens=512, batch_size=8.
#   Se faltar memória na GPU: batch_size menor e/ou quantization="8bit" | "4bit" (bitsandbytes).
# Todos sem modo raciocínio (veredito direto).
_HF = dict(backend="hf", dtype="bfloat16", batch_size=8)
# OpenJev (27B): helper local que o scripts/run_openjev_27b.sh sobe numa porta livre e passa em OPENJEV_URL
_OPENJEV_URL = os.environ.get("OPENJEV_URL", "http://127.0.0.1:3000/v1/systemone")
MODELS = {
    # Jev (TypeSafe) pela API: exporte TYPESAFE_API_KEY. Não gera texto: cada claim vira uma pergunta Choice
    # com {rótulo: definição} (core/models.py, JevBackend). Versão fixada (jev-latest muda com o tempo).
    "jev": dict(backend="jev", model="jev-1.14.0", concurrency=8),

    # Laya (Convai Innovations): alternativa open-source ao Jev, roda localmente (pacote `laya`; ver README). Mesma
    # pergunta Choice que o Jev. "laya" = checkpoint em inglês (ModernBERT-large, 512 tokens: corta evidência longa);
    # "laya-multilingual" = mmBERT-base lendo até 8.192 tokens (não corta nada nos nossos datasets).
    "laya": dict(backend="laya", checkpoint="english"),
    "laya-multilingual": dict(backend="laya", checkpoint="multilingual", max_len=8192),

    # Outros "System One" abertos (mesma pergunta Choice do Jev), rodando no próprio processo. Precisam do venv com os
    # pacotes `lev` e `decider-ai` (~/venvs/s1; ver README) e, para ser rápidos, de GPU.
    # ATENÇÃO (contaminação): o FEVER está no treino dos dois, e o LIAR2 no do decider (ver README).
    "lev": dict(backend="lev", checkpoint="interfaze-ai/lev"),
    "decider-2b": dict(backend="decider", model="Mapika/decider-2b"),
    # Clef (Cloudflare, Apache-2.0): System One aberto, API compatível com o Jev (mesma pergunta Choice). Qwen3.5 + uma
    # head que lê a resposta num único forward pass. O código (joint_schema_model.py) vem com os pesos; revisão fixada.
    #   clef-flash = 9B (Qwen3.5-9B), 19 GB em bf16 -> na GPU de 16 GB: --quantization 8bit (results/clef-flash-8bit/)
    #   clef       = 27B (Qwen3.8-27B), 55 GB em bf16 -> não cabe na GPU de 16 GB, nem em 4-bit (ver README)
    "clef-flash": dict(backend="clef", model="Cloudflare/clef-flash",
                       revision="22b75507981345858dd152fbd9a6f8c0c4068b0a"),
    "clef": dict(backend="clef", model="Cloudflare/clef", revision="171287b2571042abec9e7b99752aee58216b0ed0"),
    # Open-Jev-9B (Zefan-Cai, comunitário, Apache-2.0): LoRA + head escalar sobre o Qwen3.5-9B; cada rótulo é pontuado
    # num forward próprio (Yes/No), até 4.096 tokens por rótulo. Pacote `open-jev` com --no-deps (ver README).
    #   19 GB em bf16 -> na GPU de 16 GB: --quantization 8bit (results/open-jev-9b-8bit/)
    "open-jev-9b": dict(backend="open-jev", model="ZefanCai/Open-Jev-9B",
                        revision="47e966881e489511c0c7f5633a9e1960a676a551"),
    # OpenJev (openjev, CC BY-NC 4.0): 27B (Qwen3.8-27B), versão aberta do Jev, servida com vLLM + o helper oficial,
    # que expõe /v1/systemone no formato da API do Jev -> mesmo JevBackend, apontando para o servidor local (sem chave).
    # Só no servidor (GPU >= 48 GB): scripts/run_openjev.sh sobe o vLLM e o helper e roda tudo (ver README).
    #   openjev     = v1, checkpoint FP8 (openjev/openjev-FP8, ~29 GB)
    #   openjev-1.1 = 1.1, pesos bf16 quantizados para FP8 ao carregar (54 GB lidos; ver README)
    "openjev": dict(backend="jev", model="openjev", base_url=_OPENJEV_URL,
                    api_key_env=None, concurrency=16, timeout=600),
    "openjev-1.1": dict(backend="jev", model="openjev-1.1", base_url=_OPENJEV_URL,
                        api_key_env=None, concurrency=16, timeout=600),

    "llama3.1-8b": dict(_HF, model="meta-llama/Llama-3.1-8B-Instruct"),
    "qwen3-8b": dict(_HF, model="Qwen/Qwen3-8B",
                     chat_template_kwargs={"enable_thinking": False}),   # True = modo raciocínio
    "gemma4-e4b": dict(_HF, model="google/gemma-4-E4B-it"),              # ~8B de parâmetros totais
    "gemma3-4b": dict(_HF, model="google/gemma-3-4b-it"),
    # Não existe DeepSeek-V3.1 de ~8B (o V3.1 tem 671B). Os DeepSeek de 8B são os destilados do R1, que são
    # modelos de raciocínio: `empty_think` fecha o <think> vazio para o veredito sair direto (como o
    # Qwen3 com enable_thinking=False). DeepSeek recomenda não usar system prompt -> merge_system.
    "deepseek-r1-8b": dict(_HF, model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                           empty_think=True, merge_system=True),
    # Mistral-7B-Instruct v0.3: baseline aberto comum na literatura de fact-checking. O template dele não tem papel
    # system; o render() junta o system na mensagem do usuário quando o template recusa.
    "mistral-7b": dict(_HF, model="mistralai/Mistral-7B-Instruct-v0.3"),

    # ChatGPT pela API da OpenAI: exporte OPENAI_API_KEY antes de rodar (custa por token; use --limit para testar).
    # Para outro modelo, troque `model` ou crie outra entrada. Os modelos atuais são de raciocínio:
    #   gpt-6-luna, gpt-6.1-terra      -> aceitam reasoning_effort="none" (sem raciocínio, como os modelos locais)
    #   gpt-6.2-sol, gpt-6.2-astra     -> mínimo "low" (raciocinam); use max_tokens maior (ex.: 4096), pois
    #                                     o raciocínio consome o limite de tokens da resposta
    "chatgpt": dict(backend="openai", model="gpt-6-luna", reasoning_effort="none", concurrency=8),
    "chatgpt-terra": dict(backend="openai", model="gpt-6.1-terra", reasoning_effort="none", concurrency=8),
    # exemplo com raciocínio: dict(backend="openai", model="gpt-6.2-sol", reasoning_effort="low", max_tokens=4096)
    # Gerações anteriores, para comparar com a literatura. O gpt-4o-mini não raciocina (temperature=0).
    # A família GPT-5 sempre raciocina: "minimal" é o mínimo, e o raciocínio conta como token de saída.
    "gpt-4o-mini": dict(backend="openai", model="gpt-4o-mini", concurrency=8),
    "gpt-5-mini": dict(backend="openai", model="gpt-5-mini", reasoning_effort="minimal", max_tokens=2048,
                       concurrency=8),
    "gpt-5-nano": dict(backend="openai", model="gpt-5-nano", reasoning_effort="minimal", max_tokens=2048,
                       concurrency=8),

    # pipeline sem modelo (rótulos aleatórios), para testar
    "mock": dict(backend="mock"),
}

MODEL = "qwen3-8b"
DATASETS = ["averitec", "fever", "liar", "scifact", "climatefever"]
SPLITS = None            # None = split padrão de cada dataset; "dev"; ou {"fever": "dev"}
LIMIT = None             # None = split inteiro; N = amostra aleatória de N claims (semente SEED)
SEED = 0
OUTPUT_FORMAT = "justification"   # "justification" (Justification + Verdict) | "label_only"
INCLUDE_METADATA = True  # speaker/data/contexto do claim, quando o dataset tem
CHUNK_SIZE = 256         # claims por lote gravado em disco (retomada)
# ====================================================================================


def main():
    ap = argparse.ArgumentParser(description="Fact-checking com LLMs sobre evidência original")
    ap.add_argument("--model", default=MODEL, help=f"opções: {', '.join(MODELS)}")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, help=f"opções: {', '.join(REGISTRY)}")
    ap.add_argument("--split", default=None, help="mesmo split para todos (padrão: o de cada dataset)")
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--output-format", default=OUTPUT_FORMAT, choices=["justification", "label_only"])
    ap.add_argument("--no-metadata", action="store_true", help="não inclui speaker/data no prompt")
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--quantization", choices=["4bit", "8bit"], default=None,
                    help="só modelos locais (hf, clef, open-jev): carrega quantizado (bitsandbytes), p/ GPUs de até ~16 GB. "
                         "Os resultados vão para results/<modelo>-<quant>/, separados dos de bf16")
    ap.add_argument("--batch-size", type=int, default=None, help="só modelos locais (hf): claims por lote na GPU")
    ap.add_argument("--overwrite", action="store_true", help="ignora predições já salvas")
    ap.add_argument("--show-prompt", action="store_true", help="imprime 1 prompt por dataset e sai")
    ap.add_argument("--list", action="store_true", help="lista modelos e datasets e sai")
    args = ap.parse_args()

    splits = args.split or SPLITS
    include_metadata = INCLUDE_METADATA and not args.no_metadata

    if args.list:
        print("Modelos:")
        for k, v in MODELS.items():
            print(f"  {k:20s} {v['backend']:7s} {v.get('model') or v.get('checkpoint', '')}")
        print("Datasets:")
        for k, cls in REGISTRY.items():
            b = cls()
            status = "ok" if b.is_downloaded() else "NÃO baixado"
            print(f"  {k:13s} splits={b.splits} padrão={b.default_split} [{status}]  {b.description}")
        return

    if args.show_prompt:
        for d in args.datasets:
            b = get_benchmark(d)
            split = splits.get(d) if isinstance(splits, dict) else splits
            ex = b.load(split, limit=1, seed=args.seed)[0]
            print(f"\n{'=' * 30} {d} (gold: {ex.label}) {'=' * 30}")
            if MODELS.get(args.model, {}).get("backend") in ("jev", "laya", "lev", "decider", "clef", "open-jev"):   # pergunta Choice
                print(json.dumps(b.build_structured(ex, include_metadata), indent=2, ensure_ascii=False))
                continue
            for m in b.build_messages(ex, args.output_format, include_metadata):
                print(f"<<{m['role']}>>\n{m['content']}\n")
        return

    if args.model not in MODELS:
        ap.error(f"modelo '{args.model}' não está em MODELS ({', '.join(MODELS)})")

    model_tag, model_cfg = args.model, dict(MODELS[args.model])
    if args.quantization and model_cfg["backend"] not in ("hf", "clef", "open-jev"):
        ap.error("--quantization só vale para os backends hf, clef e open-jev")
    if args.batch_size and model_cfg["backend"] not in ("hf", "laya"):
        ap.error("--batch-size só vale para os backends hf e laya")
    if args.quantization or args.batch_size:
        if args.batch_size:
            model_cfg["batch_size"] = args.batch_size
        if args.quantization:
            model_cfg["quantization"] = args.quantization
            model_tag = f"{args.model}-{args.quantization}"   # não mistura com os resultados em bf16

    from core.runner import run
    results = run(model_tag, model_cfg, args.datasets, splits=splits, limit=args.limit,
                  seed=args.seed, output_format=args.output_format, include_metadata=include_metadata,
                  chunk_size=args.chunk_size, overwrite=args.overwrite)

    print("\nResumo")
    print(f"{'dataset':10s} {'split':8s} {'n':>6s} {'acc':>7s} {'macroF1':>8s} {'inválid':>8s}")
    for m in results:
        print(f"{m['dataset']:10s} {m['split']:8s} {m['n']:6d} {m['accuracy']:7.4f} {m['macro_f1']:8.4f} "
              f"{m['invalid']:8d}")


if __name__ == "__main__":
    main()
