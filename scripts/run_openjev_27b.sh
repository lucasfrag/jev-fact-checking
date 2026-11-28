#!/usr/bin/env bash
# Roda o OpenJev (27B, openjev) no servidor: sobe o vLLM e o helper oficial (que expõe /v1/systemone no formato da API
# do Jev) e roda o main.py com o JevBackend apontando para ele. Para os servidores no fim (ou se o script for parado).
# Receita e flags exatamente como nos cards do OpenJev (serve/SERVE.md e helper/SERVE.md), com uma leitura (sem
# "read twice"). Precisa de UMA GPU de >= 48 GB e do env conda `openjev` com o vLLM (ver README).
#
#   LIMIT=20 DATASETS=scifact bash scripts/run_openjev_27b.sh                 # teste curto
#   setsid nohup bash scripts/run_openjev_27b.sh > /dev/null 2>&1 &          # tudo; log em logs/openjev.log
#   MODEL=openjev-1.1 bash scripts/run_openjev_27b.sh                        # OpenJev 1.1 (ver README: memória)
#
# Variáveis: MODEL (openjev = v1 no checkpoint FP8, padrão | openjev-1.1), DATASETS, LIMIT, CHUNK (64), MAX_TRIES (4),
#   PY (env envs/jev, roda o main.py), VLLM_ENV (env com o vLLM; padrão envs/openjev do projeto), JEV_HF_HOME,
#   CUDA_VISIBLE_DEVICES, VLLM_PORT (8000), HELPER_PORT (3000; o main.py usa 3000), READY_TIMEOUT (s, 3600),
#   MODEL_DIR (pasta com os pesos já baixados, em vez do cache do HF).
set -u
cd "$(dirname "$0")/.."
source scripts/env.sh   # tudo dentro do projeto: envs/, hf-cache/, .cache/
MODEL=${MODEL:-openjev}
PY=${PY:-"$(jev_env jev)/bin/python"}
VLLM_ENV=${VLLM_ENV:-"$(jev_env openjev)"}
DATASETS=${DATASETS:-"averitec scifact liar climatefever fever"}
LIMIT=${LIMIT:-}
CHUNK=${CHUNK:-64}
MAX_TRIES=${MAX_TRIES:-4}
VLLM_PORT=${VLLM_PORT:-8000}
HELPER_PORT=${HELPER_PORT:-3000}
READY_TIMEOUT=${READY_TIMEOUT:-3600}
export TOKENIZERS_PARALLELISM=false
export PATH="$VLLM_ENV/bin:$PATH"   # gcc/nvcc do env para o Triton/torch.compile do vLLM

case "$MODEL" in
  openjev)       # v1: pesos FP8 (openjev/openjev-FP8); o helper vem do repositório principal (openjev/openjev)
    WREPO=openjev/openjev-FP8;  WREV=b273c468cdc86e75207b94e809052e36ffa17d31
    HREPO=openjev/openjev;      HREV=b4a89f5884f3482a5e894b2e7ff01db8ea033726; HELPER=helper/shim.py
    VLLM_EXTRA=(--max-num-seqs 16 --quantization fp8) ;;            # como no card do FP8
  openjev-1.1)   # 1.1: pesos bf16, quantizados para FP8 pelo vLLM ao carregar; helper/compat.py no mesmo repositório
    WREPO=openjev/OpenJev-1.1;  WREV=f2db5ff4c648f2cae596ac7c764741f6d30993b4
    HREPO=$WREPO;               HREV=$WREV;  HELPER=helper/compat.py
    VLLM_EXTRA=(--max-num-seqs 256 --quantization fp8) ;;           # como no helper/SERVE.md do 1.1
  *) echo "MODEL deve ser openjev ou openjev-1.1"; exit 2 ;;
esac

mkdir -p logs
LOG=logs/openjev.log
say() { echo "[$(date +%F\ %T)] $*" | tee -a "$LOG"; }
VPY="$VLLM_ENV/bin/python"
[ -x "$VPY" ] && [ -x "$VLLM_ENV/bin/vllm" ] || { say "não achei o vLLM em $VLLM_ENV (ver README)"; exit 1; }

say "=== início: modelo=$MODEL ($WREPO@${WREV:0:7}) datasets=[$DATASETS] HF_HOME=$HF_HOME GPU=${CUDA_VISIBLE_DEVICES:-todas}"
say "baixando os pesos e o helper (pula o que já estiver no cache)"
if [ -n "${MODEL_DIR:-}" ]; then WDIR=$MODEL_DIR   # pesos já baixados numa pasta (ex.: hf download ... --local-dir)
else WDIR=$("$VPY" -c "from huggingface_hub import snapshot_download as d; print(d('$WREPO', revision='$WREV'))" 2>>"$LOG") \
  || { say "falha ao baixar $WREPO"; exit 1; }; fi
HDIR=$("$VPY" -c "from huggingface_hub import snapshot_download as d; print(d('$HREPO', revision='$HREV', allow_patterns=['helper/*', 'serve/*', '*.md']))" 2>>"$LOG") \
  || { say "falha ao baixar o helper de $HREPO"; exit 1; }

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; say "servidores parados"; }
trap cleanup EXIT
trap 'exit 130' INT TERM

wait_up() {   # url, pid, nome
  local t=0
  until curl -sf "$1" > /dev/null; do
    kill -0 "$2" 2>/dev/null || { say "$3 morreu ao iniciar; ver logs/$3.log"; return 1; }
    t=$((t + 10)); [ "$t" -ge "$READY_TIMEOUT" ] && { say "$3 não ficou pronto em ${READY_TIMEOUT}s"; return 1; }
    sleep 10
  done
}

say "subindo o vLLM (porta $VLLM_PORT); log em logs/openjev-vllm.log"
"$VLLM_ENV/bin/vllm" serve "$WDIR" --host 127.0.0.1 --served-model-name qwen --port "$VLLM_PORT" \
  --enable-prefix-caching --max-model-len 16384 --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image":1}' \
  --trust-remote-code --max-logprobs 64 --gdn-prefill-backend triton "${VLLM_EXTRA[@]}" > logs/openjev-vllm.log 2>&1 &
PIDS+=($!)
wait_up "http://127.0.0.1:$VLLM_PORT/v1/models" "${PIDS[0]}" openjev-vllm || exit 1
say "vLLM pronto"

say "subindo o helper ($HELPER, porta $HELPER_PORT); log em logs/openjev-helper.log"
env VLLM="http://127.0.0.1:$VLLM_PORT/v1" TOKENIZER="$WDIR" READOUT_T=0.85 READOUT_NOUL_T=1.829074 READOUT_NOUL_BIAS=0 \
  READOUT_TARGETED=1 READOUT_INSTR_STYLE=pyrepr SHIM_STAGGER=1 \
  "$VPY" "$HDIR/$HELPER" --host 127.0.0.1 --port "$HELPER_PORT" > logs/openjev-helper.log 2>&1 &
PIDS+=($!)
wait_up "http://127.0.0.1:$HELPER_PORT/v1/version" "${PIDS[1]}" openjev-helper || exit 1
curl -s "http://127.0.0.1:$HELPER_PORT/v1/version" > "logs/$MODEL-version.json"
say "helper pronto: $(head -c 300 "logs/$MODEL-version.json")"

EXTRA=(--chunk-size "$CHUNK")
[ -n "$LIMIT" ] && EXTRA+=(--limit "$LIMIT")
for try in $(seq 1 "$MAX_TRIES"); do
  say "tentativa $try"
  "$PY" main.py --model "$MODEL" --datasets $DATASETS "${EXTRA[@]}" >> "logs/$MODEL.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    mkdir -p "results/$MODEL" && cp "logs/$MODEL-version.json" "results/$MODEL/helper_version.json"
    say "=== CONCLUÍDO ($MODEL)"; exit 0
  fi
  say "falhou (código $rc); ver logs/$MODEL.log"
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { say "um servidor caiu; ver logs/openjev-*.log"; exit 1; }; done
  sleep 20
done
say "=== desistindo de $MODEL depois de $MAX_TRIES tentativas"
exit 1
