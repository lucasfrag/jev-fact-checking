#!/usr/bin/env bash
# Roda o Open-Jev-9B (comunitário: LoRA + head sobre o Qwen3.5-9B) na GPU, em todos os datasets, com retomada e novas
# tentativas. Use com a GPU livre. Não confundir com o OpenJev 27B (scripts/run_openjev_27b.sh, só no servidor).
#
#   setsid nohup bash scripts/run_open_jev_9b.sh > /dev/null 2>&1 &      # log em logs/open-jev.log
#   LIMIT=20 DATASETS=scifact bash scripts/run_open_jev_9b.sh            # teste curto
#
# Variáveis: QUANT (padrão 8bit: o Qwen3.5-9B tem 19 GB em bf16 e não cabe numa GPU de 16 GB; vazio = bf16, que é como
#   o adapter foi treinado: precisa de >= 24 GB), DATASETS, PY (padrão: env conda envs/jev do projeto, Python 3.12), MAX_TRIES (8),
#   CHUNK (64), LIMIT, JEV_HF_HOME (cache do HF), CUDA_VISIBLE_DEVICES.
# - Precisa do pacote `open-jev` (commit fixado, --no-deps) e do peft==0.19.1 no env (ver README).
# - Os pesos (adapter + Qwen3.5-9B na revisão fixada) ficam em hf-cache/ (dentro do projeto); se já estiverem lá, roda offline.
set -u
cd "$(dirname "$0")/.."
source scripts/env.sh   # tudo dentro do projeto: envs/, hf-cache/, .cache/
jev_require_gpu || exit 1
if [ -z "${PY:-}" ]; then PY="$(jev_env jev)/bin/python" || exit 1; fi
MODEL=open-jev-9b
QUANT=${QUANT-8bit}
DATASETS=${DATASETS:-"averitec scifact liar climatefever fever"}
MAX_TRIES=${MAX_TRIES:-8}
CHUNK=${CHUNK:-64}
LIMIT=${LIMIT:-}
complete() { [ -d "$1/snapshots" ] && ! ls "$1"/blobs/*.incomplete > /dev/null 2>&1; }
if [ -z "${HF_HUB_OFFLINE:-}" ]; then
  if complete "$HF_HOME/hub/models--ZefanCai--Open-Jev-9B" && complete "$HF_HOME/hub/models--Qwen--Qwen3.5-9B"; then
    HF_HUB_OFFLINE=1; else HF_HUB_OFFLINE=0; fi
fi
export HF_HOME HF_HUB_OFFLINE TOKENIZERS_PARALLELISM=false
# o Triton (kernels do Qwen3.5) precisa de um compilador C: usa o gcc do próprio env conda, sem ativar o env
export PATH="$(dirname "$PY"):$PATH"
mkdir -p logs
TAG=$MODEL${QUANT:+-$QUANT}
LOG=logs/open-jev.log
say() { echo "[$(date +%F\ %T)] $*" | tee -a "$LOG"; }

EXTRA=(--chunk-size "$CHUNK")
[ -n "$QUANT" ] && EXTRA+=(--quantization "$QUANT")
[ -n "$LIMIT" ] && EXTRA+=(--limit "$LIMIT")
say "=== início: modelo=$TAG datasets=[$DATASETS] PY=$PY HF_HOME=$HF_HOME offline=$HF_HUB_OFFLINE GPU=${CUDA_VISIBLE_DEVICES:-todas}"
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
