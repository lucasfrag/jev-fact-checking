# Caminhos do projeto: tudo o que é baixado ou gerado fica dentro da pasta do projeto (e fora do git, ver .gitignore).
#   envs/jev, envs/openjev  envs conda (Python 3.12)
#   hf-cache/               pesos e arquivos do Hugging Face (HF_HOME)
#   .cache/                 caches de Triton, CUDA, vLLM, torch.compile e pip
# Os scripts/run_*.sh fazem `source scripts/env.sh` logo depois do `cd` para a raiz do projeto.
# Para usar outro lugar: JEV_HF_HOME (cache do HF) e PY / VLLM_ENV (Python dos envs).

JEV_ROOT=$(pwd)

# Python de um env conda: envs/<nome> do projeto; se não existir, o env antigo em ~/miniconda3/envs/<nome>
jev_env() {
  if [ -x "$JEV_ROOT/envs/$1/bin/python" ]; then echo "$JEV_ROOT/envs/$1"; else echo "$HOME/miniconda3/envs/$1"; fi
}

export HF_HOME=${JEV_HF_HOME:-"$JEV_ROOT/hf-cache"}
export XDG_CACHE_HOME="$JEV_ROOT/.cache"            # vLLM, flashinfer, torch hub e outros que seguem o XDG
export TRITON_HOME="$JEV_ROOT/.cache"               # kernels compilados do Triton (.cache/.triton)
export TRITON_CACHE_DIR="$JEV_ROOT/.cache/triton"
export CUDA_CACHE_PATH="$JEV_ROOT/.cache/nv"        # cache de JIT do driver CUDA
export TORCHINDUCTOR_CACHE_DIR="$JEV_ROOT/.cache/torchinductor"
export PIP_CACHE_DIR="$JEV_ROOT/.cache/pip"
