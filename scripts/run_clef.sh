#!/usr/bin/env bash
# Roda o Clef (Cloudflare, System One aberto) na GPU, em todos os datasets, com retomada e novas tentativas.
# Use com a GPU livre (sem outro job de GPU rodando ao mesmo tempo).
#
#   setsid nohup bash scripts/run_clef.sh > /dev/null 2>&1 &              # log em logs/clef.log
#   DATASETS=fever bash scripts/run_clef.sh
#   MODEL=clef QUANT= bash scripts/run_clef.sh                             # 27B em bf16: só no servidor (~55 GB)
#
# Variáveis: MODEL (padrão clef-flash = 9B), QUANT (padrão 8bit: o 9B tem 19 GB em bf16 e não cabe numa GPU de 16 GB;
#   vazio = bf16), DATASETS (padrão: os 4 menores e depois o FEVER), PY (padrão: env conda `jev`, Python 3.12),
#   MAX_TRIES (padrão 8), CHUNK (padrão 64), LIMIT (teste com amostra).
# - Python 3.12, nunca o 3.13 (segfault aleatório no interpretador nesta máquina; ver README).
# - Os pesos vêm de ~/hf-cache (ext4). Por padrão roda offline (HF_HUB_OFFLINE=1); na 1ª vez use HF_HUB_OFFLINE=0.
# - Segfault/erro ao iniciar o CUDA: relança e retoma do último checkpoint. Erro sistemático: o backend para depois de
#   3 erros sem nenhum acerto, e o script desiste depois de MAX_TRIES tentativas.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-"$HOME/miniconda3/envs/jev/bin/python"}
MODEL=${MODEL:-clef-flash}
QUANT=${QUANT-8bit}
DATASETS=${DATASETS:-"averitec scifact liar climatefever fever"}
MAX_TRIES=${MAX_TRIES:-8}
CHUNK=${CHUNK:-64}
LIMIT=${LIMIT:-}
if [ -n "${JEV_HF_HOME:-}" ]; then HF_HOME=$JEV_HF_HOME
elif [ -d "$HOME/hf-cache/hub" ]; then HF_HOME="$HOME/hf-cache"
else HF_HOME="/mnt/d/Projetos WSL/hf-cache"; fi
export HF_HOME HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
# o Triton (kernels do Qwen3.5) precisa de um compilador C: usa o gcc do próprio env conda, sem ativar o env
export PATH="$(dirname "$PY"):$PATH"
mkdir -p logs
TAG=$MODEL${QUANT:+-$QUANT}
LOG=logs/clef.log
say() { echo "[$(date +%F\ %T)] $*" | tee -a "$LOG"; }

EXTRA=(--chunk-size "$CHUNK")
[ -n "$QUANT" ] && EXTRA+=(--quantization "$QUANT")
[ -n "$LIMIT" ] && EXTRA+=(--limit "$LIMIT")
say "=== início: modelo=$TAG datasets=[$DATASETS] PY=$PY HF_HOME=$HF_HOME"
for try in $(seq 1 "$MAX_TRIES"); do
  say "tentativa $try"
  "$PY" main.py --model "$MODEL" --datasets $DATASETS "${EXTRA[@]}" >> "logs/$TAG.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then say "=== CONCLUÍDO ($TAG)"; exit 0; fi
  say "falhou (código $rc); ver logs/$TAG.log"
  sleep 20
done
say "=== desistindo de $TAG depois de $MAX_TRIES tentativas"
exit 1
