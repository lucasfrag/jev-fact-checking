# Caminhos do projeto: tudo o que é baixado ou gerado fica dentro da pasta do projeto (e fora do git, ver .gitignore),
# para o projeto poder rodar num servidor compartilhado e ser apagado inteiro no fim.
#   envs/conda              Miniconda do projeto (criado pelo scripts/setup.sh)
#   envs/jev, envs/openjev  envs conda (Python 3.12)
#   hf-cache/               pesos e arquivos do Hugging Face (HF_HOME; o token do `hf auth login` também fica aqui)
#   .cache/                 caches de Triton, CUDA, vLLM, flashinfer, torch.compile e pip
# O scripts/setup.sh e os scripts/run_*.sh fazem `source scripts/env.sh` logo depois do `cd` para a raiz do projeto.
# Para pôr os pesos em outro lugar: JEV_HF_HOME. Para outro Python: PY / VLLM_ENV.

JEV_ROOT=$(pwd)

export HF_HOME=${JEV_HF_HOME:-"$JEV_ROOT/hf-cache"}
export XDG_CACHE_HOME="$JEV_ROOT/.cache"            # torch hub e outros que seguem o XDG
export TRITON_HOME="$JEV_ROOT/.cache"               # Triton (.cache/.triton)
export TRITON_CACHE_DIR="$JEV_ROOT/.cache/triton"
export CUDA_CACHE_PATH="$JEV_ROOT/.cache/nv"        # cache de JIT do driver CUDA (padrão: ~/.nv)
export TORCHINDUCTOR_CACHE_DIR="$JEV_ROOT/.cache/torchinductor"
export VLLM_CACHE_ROOT="$JEV_ROOT/.cache/vllm" VLLM_CONFIG_ROOT="$JEV_ROOT/.cache/vllm-config"
export FLASHINFER_WORKSPACE_BASE="$JEV_ROOT"           # o FlashInfer acrescenta .cache/flashinfer
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1         # o vLLM não grava estatísticas de uso em ~/.config
export PIP_CACHE_DIR="$JEV_ROOT/.cache/pip"
export CONDA_REGISTER_ENVS=false                    # o conda não anota os envs em ~/.conda/environments.txt
export PYTHONNOUSERSITE=1                           # ignora pacotes em ~/.local: só o que está no env do projeto

# Pasta de um env conda do projeto (envs/<nome>). Sem ele, explica como criar e falha.
jev_env() {
  local d="$JEV_ROOT/envs/$1"
  if [ ! -x "$d/bin/python" ]; then
    echo "não achei o env $d: rode 'bash scripts/setup.sh${2:+ $2}' (ver README)" >&2
    return 1
  fi
  echo "$d"
}

# Servidor compartilhado: com mais de uma GPU, exige escolher a placa (ex.: CUDA_VISIBLE_DEVICES=4), para não ocupar a
# de outra pessoa (sem isso, o PyTorch e o vLLM usam a GPU 0).
jev_require_gpu() {
  local n
  n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
  if [ -z "${CUDA_VISIBLE_DEVICES+x}" ] && [ "${n:-0}" -gt 1 ]; then
    echo "esta máquina tem $n GPUs: escolha a sua com CUDA_VISIBLE_DEVICES (ex.: export CUDA_VISIBLE_DEVICES=4)" >&2
    return 1
  fi
}
