#!/usr/bin/env bash
# Roda os System One abertos que precisam de GPU (Lev, decider-2b: kernels Triton), um modelo por vez, com retomada
# e novas tentativas. Use com a GPU livre (sem o run_local_overnight.sh rodando ao mesmo tempo).
#
#   setsid nohup bash scripts/run_system_one_gpu.sh > /dev/null 2>&1 &          # log em logs/system_one_gpu.log
#   MODELS=lev DATASETS=fever bash scripts/run_system_one_gpu.sh
#
# Variáveis: MODELS (padrão "lev"; o decider-2b também roda na CPU, com o vigia de travamento do run_laya.sh), DATASETS (padrão: os 4 menores), PY (Python com `lev` e `decider`,
#   padrão ~/venvs/s1, Python 3.12), MAX_TRIES (padrão 8, por modelo), CHUNK (padrão 64).
# - Segfault ao iniciar o CUDA (intermitente nesta máquina): relança e retoma do último checkpoint.
# - Erro sistemático (ex.: pacote faltando, sem GPU): o backend para depois de 3 erros sem nenhum acerto.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-"$HOME/venvs/s1/bin/python"}
MODELS=${MODELS:-"lev"}   # o decider-2b roda na CPU (scripts/run_laya.sh com MODEL=decider-2b)
DATASETS=${DATASETS:-"averitec scifact liar climatefever"}
MAX_TRIES=${MAX_TRIES:-8}
CHUNK=${CHUNK:-64}
if [ -n "${JEV_HF_HOME:-}" ]; then HF_HOME=$JEV_HF_HOME
elif [ -d "$HOME/hf-cache/hub" ]; then HF_HOME="$HOME/hf-cache"
else HF_HOME="/mnt/d/Projetos WSL/hf-cache"; fi
export HF_HOME HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
mkdir -p logs
LOG=logs/system_one_gpu.log
say() { echo "[$(date +%F\ %T)] $*" | tee -a "$LOG"; }

say "=== início: modelos=[$MODELS] datasets=[$DATASETS] PY=$PY HF_HOME=$HF_HOME"
for m in $MODELS; do
  ok=0
  for try in $(seq 1 "$MAX_TRIES"); do
    say "início $m [$DATASETS] (tentativa $try)"
    "$PY" main.py --model "$m" --datasets $DATASETS --chunk-size "$CHUNK" >> "logs/$m.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then say "fim $m: ok"; ok=1; break; fi
    say "falhou $m (código $rc); ver logs/$m.log"
    sleep 20
  done
  [ $ok -eq 1 ] || say "desistindo de $m depois de $MAX_TRIES tentativas"
done
say "=== fim"
