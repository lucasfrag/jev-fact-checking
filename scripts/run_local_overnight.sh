#!/usr/bin/env bash
# Roda os modelos locais (HF, ~8B) em sequência, um por vez, com retomada e log.
#
#   bash scripts/run_local_overnight.sh                     # PC de 16 GB: 8-bit (padrão)
#   QUANT= BATCH=16 bash scripts/run_local_overnight.sh     # servidor: bf16, sem quantização
#   CUDA_VISIBLE_DEVICES=2 QUANT= bash scripts/run_local_overnight.sh
#   nohup bash scripts/run_local_overnight.sh > /dev/null 2>&1 &   # em segundo plano (log em logs/overnight.log)
#
# Variáveis: MODELS, SMALL (fase 1), BIG (fase 2), QUANT (8bit|4bit|vazio=bf16), BATCH, LIMIT (amostra), MAX_TRIES,
#   POST_CMD (comando rodado ao terminar, mesmo se abortar; ex.: retomar outra fila que usa a GPU).
#
# Decisões (18/11/2026), para esta máquina (RTX 5060 Ti 16 GB, WSL2):
# - 8-bit por padrão: um 8B em bf16 não cabe em 16 GB. Resultados em results/<modelo>-8bit/, separados dos de bf16.
# - HF_HUB_OFFLINE=1: o cache do HF (/mnt/d) é compartilhado com o mestrado; carregar online atualiza refs/main para
#   uma revisão nova e pode quebrar os jobs de lá (aconteceu com o Gemma-4 em 17/11). No servidor, se o modelo ainda
#   não estiver baixado, rode com HF_HUB_OFFLINE=0 na primeira vez.
# - Nada de `ps`/`pgrep`: ler /proc/<pid>/cmdline de um processo alocando memória trava os dois no kernel do WSL.
# - Fase 1 = datasets menores (todos os modelos); fase 2 = FEVER (9.908 claims, o mais demorado).
# - Segfaults intermitentes: nesta máquina o driver da NVIDIA no WSL dá segfault de vez em quando dentro do
#   libcuda.so (crônico desde pelo menos 10/2026; ver scripts do mestrado), quase sempre na 1ª geração do processo.
#   Estratégia (a mesma do mestrado): checkpoint a cada CHUNK claims e relançar. Em falha, tenta de novo até
#   MAX_TRIES vezes; só desiste do script inteiro depois de MAX_SEGV segfaults seguidos sem nenhum progresso.
set -u
cd "$(dirname "$0")/.."
# Cache do HF no disco do Linux (ext4), não em /mnt/d: o transformers lê os pesos com mmap, e mmap de arquivos em /mnt/d
# (ponte 9P com o Windows) trava o processo no kernel durante o carregamento (estado D, __vma_start_write; 18/11/2026).
# Os modelos foram copiados para ~/.cache/hf-jev; sem essa pasta, cai no cache compartilhado em /mnt/d.
# JEV_HF_HOME força outro cache (o HF_HOME herdado do .bashrc aponta para /mnt/d e é ignorado de propósito).
if [ -n "${JEV_HF_HOME:-}" ]; then HF_HOME=$JEV_HF_HOME
elif [ -d "$HOME/.cache/hf-jev/hub" ]; then HF_HOME="$HOME/.cache/hf-jev"
else HF_HOME="/mnt/d/Projetos WSL/hf-cache"; fi
export HF_HOME HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
PY=${PY:-"$HOME/miniconda3/envs/fcsae/bin/python"}
MODELS=${MODELS:-"qwen3-8b llama3.1-8b gemma4-e4b deepseek-r1-8b"}
SMALL=${SMALL-"averitec scifact liar climatefever"}
BIG=${BIG-"fever"}
QUANT=${QUANT-8bit}
BATCH=${BATCH-8}
LIMIT=${LIMIT:-}
CHUNK=${CHUNK:-32}                       # claims por checkpoint (o que se perde num segfault)
MAX_TRIES=${MAX_TRIES:-25}
MAX_SEGV=${MAX_SEGV:-12}
RETRY_SLEEP=${RETRY_SLEEP:-30}
GPU_FREE_MB=${GPU_FREE_MB:-3000}          # só começa um modelo com a GPU abaixo disso (outros jobs usando?)
mkdir -p logs
LOG=logs/overnight.log

exec 9>/tmp/jev_fact_checking_overnight.lock
flock -n 9 || { echo "já existe uma execução em andamento (lock)"; exit 1; }

say() { echo "[$(date +%F\ %T)] $*" | tee -a "$LOG"; }

POST_CMD=${POST_CMD:-}
on_exit() { [ -n "$POST_CMD" ] && { say "POST_CMD: $POST_CMD"; bash -c "$POST_CMD" >> "$LOG" 2>&1; }; }
trap on_exit EXIT

gpu_used_mb() { timeout 30 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }

wait_gpu() {
  command -v nvidia-smi > /dev/null || return 0
  local used
  while true; do
    used=$(gpu_used_mb)
    if [ -n "$used" ] && [ "$used" -lt "$GPU_FREE_MB" ]; then return; fi
    say "GPU ocupada (${used:-?} MB em uso); esperando 5 min"
    sleep 300
  done
}

EXTRA=()
[ -n "$QUANT" ] && EXTRA+=(--quantization "$QUANT")
[ -n "$BATCH" ] && EXTRA+=(--batch-size "$BATCH")
[ -n "$LIMIT" ] && EXTRA+=(--limit "$LIMIT")
EXTRA+=(--chunk-size "$CHUNK")
SEGFAULTS=0

progress() { cat results/"$1"/*/*/predictions.jsonl 2>/dev/null | wc -l; }   # predições já gravadas do modelo

run_model() {   # run_model <modelo> <datasets...>
  local m=$1; shift
  local try rc tag=$m${QUANT:+-$QUANT}
  for try in $(seq 1 "$MAX_TRIES"); do
    wait_gpu
    say "início $m [$*] (tentativa $try)"
    local before after
    before=$(progress "$tag")
    "$PY" main.py --model "$m" "${EXTRA[@]}" --datasets "$@" >> "logs/$tag.log" 2>&1
    rc=$?
    after=$(progress "$tag")
    if [ "$after" -gt "$before" ]; then SEGFAULTS=0; fi      # houve progresso: zera a contagem
    if [ $rc -eq 0 ]; then say "fim $m [$*]: ok"; return 0; fi
    say "fim $m [$*]: falhou (código $rc) com $((after - before)) predições novas; ver logs/$tag.log"
    if [ $rc -eq 139 ]; then
      SEGFAULTS=$((SEGFAULTS + 1))
      if [ $SEGFAULTS -ge "$MAX_SEGV" ]; then
        say "=== ABORTADO: $SEGFAULTS segfaults seguidos. Rode de novo depois; o que já foi feito é reaproveitado."
        exit 2
      fi
    fi
    sleep "$RETRY_SLEEP"
  done
  say "desistindo de $m [$*] depois de $MAX_TRIES tentativas"
  return 1
}

say "=== início: modelos=[$MODELS] quant=${QUANT:-bf16} batch=${BATCH:-padrão} limit=${LIMIT:-todos} HF_HOME=$HF_HOME"
if [ -n "$SMALL" ]; then for m in $MODELS; do run_model "$m" $SMALL; done; fi
if [ -n "$BIG" ]; then for m in $MODELS; do run_model "$m" $BIG; done; fi
say "=== CONCLUÍDO"
