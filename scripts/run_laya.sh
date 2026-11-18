#!/usr/bin/env bash
# Roda o Laya (laya-multilingual) na CPU, em todos os datasets, com retomada e log. Pode rodar ao mesmo tempo que
# o scripts/run_local_overnight.sh (que usa a GPU): lock próprio e não espera a GPU.
#
#   nohup bash scripts/run_laya.sh > /dev/null 2>&1 &        # log em logs/laya.log
#
# Variáveis: MODEL (padrão laya-multilingual), DATASETS, LIMIT, PY (Python com o pacote `laya`), THREADS, MAX_TRIES,
#   LAYA_CUDA_VISIBLE_DEVICES (padrão vazio = CPU; ex.: 0 para usar a GPU 0), BATCH (claims por forward; padrão 8),
#   LOCK (arquivo de lock; troque se um processo travado no kernel ainda segurar o padrão).
#
# - laya-multilingual e não laya (inglês): o inglês lê só 512 tokens e corta a evidência (8 de 16 claims no SciFact
#   num teste); o multilingual lê até 8.192 tokens (max_len=8192) e não corta nada nos nossos datasets.
# - Revisão fixada dos checkpoints (LAYA_REVISION=reviewed); cache do HF em ext4 (~/hf-cache), offline.
# - THREADS: threads de CPU do PyTorch; deixa núcleos livres para o job da GPU (que também usa CPU).
# - Segfaults intermitentes ao iniciar o processo (nesta máquina): relança e retoma do último checkpoint.
set -u
cd "$(dirname "$0")/.."
# Python 3.12 (~/venvs/s1): o venv antigo (~/venvs/laya) usava o Python 3.13 do miniconda base, que dá segfault
# aleatório no próprio interpretador nesta máquina (ver scripts/run_v3.sh do mestrado: 5/250 vs 0/250 no 3.12).
PY=${PY:-"$HOME/venvs/s1/bin/python"}
MODEL=${MODEL:-laya-multilingual}
DATASETS=${DATASETS:-"averitec scifact liar climatefever fever"}
LIMIT=${LIMIT:-}
THREADS=${THREADS:-16}
MAX_TRIES=${MAX_TRIES:-30}
CHUNK=${CHUNK:-64}
if [ -n "${JEV_HF_HOME:-}" ]; then HF_HOME=$JEV_HF_HOME
elif [ -d "$HOME/hf-cache/hub" ]; then HF_HOME="$HOME/hf-cache"
else HF_HOME="/mnt/d/Projetos WSL/hf-cache"; fi
export HF_HOME HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} LAYA_REVISION=${LAYA_REVISION:-reviewed} TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export CUDA_VISIBLE_DEVICES=${LAYA_CUDA_VISIBLE_DEVICES-}   # vazio = CPU (o venv tem torch com CUDA; não disputar a GPU)
mkdir -p logs
LOG=logs/laya.log

exec 9>"${LOCK:-/tmp/jev_fact_checking_laya.lock}"
flock -n 9 || { echo "já existe uma execução do Laya em andamento (lock)"; exit 1; }
say() { echo "[$(date +%F\ %T)] $*" | tee -a "$LOG"; }

EXTRA=(--chunk-size "$CHUNK")
[ -n "$LIMIT" ] && EXTRA+=(--limit "$LIMIT")
[ -n "${BATCH:-}" ] && EXTRA+=(--batch-size "$BATCH")
say "=== início: modelo=$MODEL datasets=[$DATASETS] threads=$THREADS HF_HOME=$HF_HOME LAYA_REVISION=$LAYA_REVISION"
for try in $(seq 1 "$MAX_TRIES"); do
  say "tentativa $try"
  "$PY" main.py --model "$MODEL" --datasets $DATASETS "${EXTRA[@]}" >> "logs/$MODEL.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then say "=== CONCLUÍDO"; exit 0; fi
  say "falhou (código $rc); ver logs/$MODEL.log"
  sleep 15
done
say "=== desistindo depois de $MAX_TRIES tentativas"
exit 1
