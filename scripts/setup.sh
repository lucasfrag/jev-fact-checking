#!/usr/bin/env bash
# Prepara o projeto num computador novo, com TUDO dentro da pasta do projeto (nada no home): Miniconda em envs/conda,
# env envs/jev (Python 3.12), dados em benchmarks/*/data e, se pedido, o env envs/openjev com o vLLM.
# Para apagar tudo no fim, basta apagar a pasta do projeto.
#
#   bash scripts/setup.sh                      # Miniconda + env jev + dados
#   bash scripts/setup.sh openjev              # também o env openjev (vLLM 0.29.0), para o OpenJev 27B
#   TORCH_CUDA=cu128 bash scripts/setup.sh     # build do PyTorch conforme o driver (ver `nvidia-smi`, "CUDA Version"):
#                                              # cu130 se >= 13.0 (padrão), cu128 se 12.8/12.9, cu126 se 12.6/12.7
#
# Pode rodar de novo: pula o que já estiver pronto. Usa só o conda-forge (sem os termos de uso dos canais da Anaconda).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
TORCH_CUDA=${TORCH_CUDA:-cu130}
# via python -m conda: o `bin/conda` tem shebang com caminho absoluto, que falha em pastas com caminho muito longo
CONDA=("$JEV_ROOT/envs/conda/bin/python" -m conda)
say() { echo; echo "[setup $(date +%T)] $*"; }

if [ ! -x "$JEV_ROOT/envs/conda/bin/python" ]; then
  say "instalando o Miniconda em envs/conda"
  mkdir -p .cache
  curl -fsSL -o .cache/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  reg="$HOME/.conda/environments.txt"; had_reg=$([ -e "$reg" ] && echo 1 || true)
  bash .cache/miniconda.sh -b -p "$JEV_ROOT/envs/conda"   # -b: não mexe no .bashrc
  rm -f .cache/miniconda.sh
  # o instalador anota o Miniconda em ~/.conda/environments.txt: desfaz, para não deixar nada fora da pasta
  if [ -f "$reg" ]; then
    grep -vxF "$JEV_ROOT/envs/conda" "$reg" > "$reg.tmp" || true
    if [ -s "$reg.tmp" ] || [ -n "$had_reg" ]; then mv "$reg.tmp" "$reg"
    else rm -f "$reg" "$reg.tmp"; rmdir "$HOME/.conda" 2> /dev/null || true; fi
  fi
fi

new_env() {   # nome
  if [ ! -x "envs/$1/bin/python" ]; then
    say "criando o env envs/$1 (Python 3.12, com o gcc que o Triton usa)"
    "${CONDA[@]}" create -y -p "$JEV_ROOT/envs/$1" --override-channels -c conda-forge python=3.12 gcc gxx
  fi
}

new_env jev
PIP="envs/jev/bin/python -m pip install"
if ! envs/jev/bin/python -c "import torch, transformers, bitsandbytes, fla, peft, jev" 2> /dev/null; then
  say "instalando o PyTorch ($TORCH_CUDA) e as dependências no envs/jev"
  $PIP --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" "torch==2.11.0" "torchvision==0.26.0"
  $PIP "transformers==5.14.1" "accelerate==1.15.0" "bitsandbytes==0.49.2" "huggingface-hub==1.33.0" safetensors \
    "openai>=1.40" flash-linear-attention pillow "peft==0.19.1"
  # Open-Jev-9B: --no-deps de propósito (o pacote pede transformers 5.10.2; funciona com o 5.14.1)
  $PIP --no-deps "open-jev @ git+https://github.com/Zefan-Cai/Open-Jev@bd4118882f733574a3250a4b65fe4d884130c08b"
fi

if [ "${1:-}" = openjev ]; then
  new_env openjev
  if [ ! -x envs/openjev/bin/vllm ]; then
    say "instalando o vLLM no envs/openjev (versões travadas como no card do OpenJev)"
    envs/openjev/bin/python -m pip install "vllm==0.29.0" "openai==3.16.2" "httpx==0.28.1" "transformers==5.17.0" \
      "zstandard==0.25.0"
  fi
fi

say "baixando os datasets e conferindo com os da máquina local"
envs/jev/bin/python download_data.py
if md5sum -c --quiet benchmarks/data.md5; then echo "dados idênticos (md5 OK)"
else echo "ATENÇÃO: os dados diferem dos da máquina local (ver acima)"; exit 1; fi

say "conferindo o ambiente"
envs/jev/bin/python - << 'EOF'
import torch, transformers, bitsandbytes, fla, peft, jev
print("torch", torch.__version__, "| transformers", transformers.__version__, "| CUDA", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} = {p.name}, {p.total_memory / 2**30:.0f} GB, bf16={torch.cuda.is_bf16_supported()}")
EOF
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<não definida: todas as GPUs visíveis>}"
rm -rf .cache/pip   # o cache do pip só serve na instalação (~1 GB)
say "pronto"
