#!/usr/bin/env bash
# Roda o main.py com o ambiente do projeto (envs/jev, hf-cache/, .cache/) e exige escolher a GPU em máquinas com mais
# de uma. Aceita as mesmas opções do main.py:
#
#   bash scripts/run.sh --model mock --datasets scifact --limit 20        # teste do pipeline, sem GPU
#   bash scripts/run.sh --model qwen3-8b --quantization 8bit             # um LLM aberto em todos os datasets
#   bash scripts/run.sh --list                                           # modelos e datasets
#
# Se cair no meio, rodar o mesmo comando retoma do último checkpoint.
set -u
cd "$(dirname "$0")/.."
source scripts/env.sh
jev_require_gpu || exit 1
if [ -z "${PY:-}" ]; then PY="$(jev_env jev)/bin/python" || exit 1; fi
export PATH="$(dirname "$PY"):$PATH"   # gcc do env para o Triton
export TOKENIZERS_PARALLELISM=false
exec "$PY" main.py "$@"
