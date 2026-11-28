# Modelos

[← voltar ao README](../README.md)

Detalhes de cada modelo: como recebe a tarefa, como foi configurado, o que medimos e as ressalvas para o artigo. A
configuração de todos está em `MODELS`, no topo do [`main.py`](../main.py); os backends ficam em
[`core/models.py`](../core/models.py).

- [Como os modelos recebem a tarefa](#como-os-modelos-recebem-a-tarefa)
- [Tabela dos modelos](#tabela-dos-modelos)
- [LLMs abertos (transformers)](#llms-abertos-transformers)
- [LLMs da OpenAI](#llms-da-openai)
- [Jev (API do TypeSafe)](#jev-api-do-typesafe)
- [Laya](#laya)
- [Lev e decider-2b](#lev-e-decider-2b)
- [Clef e Clef-Flash](#clef-e-clef-flash)
- [Open-Jev-9B](#open-jev-9b)
- [OpenJev (27B)](#openjev-27b)
- [Contaminação dos dados de treino](#contaminação-dos-dados-de-treino)
- [Ambiente e problemas conhecidos](#ambiente-e-problemas-conhecidos)

## Como os modelos recebem a tarefa

- **LLMs** (abertos e da OpenAI) recebem um prompt por dataset (tarefa, rótulos com definições, regras do guia,
  claim e evidência) e respondem `Justification: ...` seguido de `Verdict: <rótulo>`. Com
  `--output-format label_only`, pedem só o rótulo. Todos rodam **sem modo raciocínio** e com decodificação gulosa.
- **System One** (Jev, Laya, Lev, decider, Clef, Open-Jev-9B, OpenJev) não geram texto: recebem **a mesma pergunta**
  estruturada do Jev, uma pergunta *Choice* com `state` (claim, metadados e evidência, no mesmo texto que os LLMs
  recebem), `instructions` (tarefa e regras) e `criteria` (`{rótulo: definição oficial}`). O conteúdo é o mesmo do
  prompt dos LLMs, só que no formato do Jev. Para ver a requisição exata:
  `bash scripts/run.sh --show-prompt --model jev`.
- **Leitura da resposta** (`core/parsing.py`): respostas com `<think>...</think>` são limpas antes. Cada predição
  registra a regra usada (`parsed_by`): `verdict` (linha `Verdict: X`, o normal), `fallback` (o modelo não seguiu o
  formato e pegamos o último rótulo citado; menos confiável) ou `structured` (System One, rótulo direto). O total de
  fallbacks aparece no `metrics.json` e no `summary.csv`. Resposta sem rótulo reconhecível conta como erro.

## Tabela dos modelos

| Tag | Checkpoint | Observação |
|---|---|---|
| `jev` | `jev-1.14.0` (API do TypeSafe) | System One proprietário |
| `laya-multilingual` | `convaiinnovations/laya` (multilingual, mmBERT-base) | **o Laya dos experimentos**: lê até 8.192 tokens |
| `laya` | `convaiinnovations/laya` (inglês, ModernBERT-large) | só comparação: 512 tokens cortam a evidência |
| `lev` | [`interfaze-ai/lev`](https://huggingface.co/interfaze-ai/lev) (LoRA sobre Qwen3.5-4B) | ver contaminação |
| `decider-2b` | [`Mapika/decider-2b`](https://huggingface.co/Mapika/decider-2b) (Qwen3.5-2B) | não avaliado (segfault na GPU local); ver contaminação |
| `clef-flash` | [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) (9B, Qwen3.5-9B) | 8-bit |
| `clef` | [`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) (27B, Qwen3.8-27B) | 8-bit, GPU de 48 GB |
| `open-jev-9b` | [`ZefanCai/Open-Jev-9B`](https://huggingface.co/ZefanCai/Open-Jev-9B) (LoRA + head sobre Qwen3.5-9B) | comunitário; 8-bit |
| `openjev` | [`openjev/openjev-FP8`](https://huggingface.co/openjev/openjev-FP8) (27B, Qwen3.8-27B) | vLLM + helper oficial |
| `openjev-1.1` | [`openjev/OpenJev-1.1`](https://huggingface.co/openjev/OpenJev-1.1) (27B) | idem, versão 1.1 |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `enable_thinking=False` |
| `gemma4-e4b` | `google/gemma-4-E4B-it` | ~8B de parâmetros totais (4B efetivos) |
| `gemma3-4b` | `google/gemma-3-4b-it` | |
| `deepseek-r1-8b` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `<think>` vazio |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | |
| `chatgpt` | `gpt-6-luna` (API da OpenAI) | `reasoning_effort="none"` |
| `chatgpt-terra` | `gpt-6.1-terra` | |
| `gpt-5-mini`, `gpt-5-nano` | API da OpenAI | |
| `gpt-4o-mini` | API da OpenAI | baseline mais usado em fact-checking |
| `mock` | — | rótulos aleatórios, para testar o pipeline (não entra no `summary.csv`) |

## LLMs abertos (transformers)

Backend `hf` (`HFBackend`): `transformers` direto, `device_map="auto"`, geração em lote (`batch_size=8`), gulosa
(`temperature=0`), até 512 tokens novos.

- **Quantização**: os experimentos usam **8-bit** (`--quantization 8bit`, bitsandbytes). Os resultados vão para
  `results/<modelo>-8bit/`, separados dos de bf16; quantizar muda um pouco as respostas, então não misture as duas
  condições na mesma tabela. Um 8B em bf16 ocupa ~16 GB mais o KV cache do lote.
- **Memória**: se der OOM, o backend reduz o `batch_size` sozinho. Com GPU grande, aumente (`--batch-size 32`).
- **Acesso**: Llama, Gemma e Mistral exigem aceitar a licença na página do modelo no Hugging Face e fazer login (ver
  o README).
- **Qwen3**: `enable_thinking=False`.
- **DeepSeek**: não existe DeepSeek-V3.1 de ~8B (o V3.1 tem 671B). Os DeepSeek de 8B são os destilados do R1, que são
  modelos de raciocínio. Para ficarem comparáveis, o prompt termina com um `<think>` vazio já fechado
  (`empty_think=True`, como o Qwen3 com `enable_thinking=False`), e o system prompt vai junto da mensagem do usuário
  (`merge_system=True`, recomendação da DeepSeek).

## LLMs da OpenAI

Backend `openai`. Exporte a chave antes (`export OPENAI_API_KEY=...`); ela nunca vai para o código. Requisições em
paralelo (`concurrency=8`), com novas tentativas em rate limit, timeout ou erro 5xx.

- Os modelos atuais da OpenAI são de raciocínio:

    | Modelo | Entrada / saída (US$ por milhão de tokens) | Sem raciocínio (`reasoning_effort="none"`)? |
    |---|---|---|
    | `gpt-6-luna` | 0,10 / 0,50 | sim |
    | `gpt-6.1-terra` | 1 / 5 | sim |
    | `gpt-6.2-sol` | 2 / 10 | não, mínimo `low` |
    | `gpt-6.2-astra` | 8 / 40 | não, mínimo `low` |

  Com Sol/Astra o modelo raciocina antes de responder, o que muda a comparação com os modelos locais. O raciocínio
  também consome o limite da resposta, então use `max_tokens` maior (ex.: 4096). Se o modelo recusar o
  `reasoning_effort` configurado, a execução **para com erro** em vez de seguir com o raciocínio padrão.
- Se o modelo recusar `temperature`/`seed`, o parâmetro é removido automaticamente (com aviso no log).
- Cobra por token: teste com `--limit` antes. O `metrics.json` registra os tokens gastos em `api_usage`.

## Jev (API do TypeSafe)

O Jev ([docs](https://docs.typesafe.ai)) é um modelo "System One": não gera texto, responde perguntas tipadas. Exporte
a chave antes (`export TYPESAFE_API_KEY=...`, pega no [console](https://console.typesafe.ai/keys)). Não usa GPU nem
pacote extra: a chamada HTTP usa a biblioteca padrão, com novas tentativas em 429/529/5xx.

- A resposta é o rótulo direto (`parsed_by = "structured"`). Cada linha do `predictions.jsonl` guarda também as
  `probabilities` de cada rótulo e a `confidence`, úteis para análises de calibração.
- Versão fixada em `jev-1.14.0`, porque o alias `jev-latest` muda com novas versões. Cobra só os tokens de entrada
  (US$ 0,042 por milhão); o `metrics.json` registra os tokens em `api_usage`.

## Laya

O [Laya](https://huggingface.co/convaiinnovations/laya), da Convai Innovations (Apache 2.0), é um encoder que responde
num único forward pass, com a mesma interface "System One" do Jev. Roda na CPU.

- **Usamos o `laya-multilingual`, não o `laya` (inglês), por causa do contexto.** O checkpoint em inglês lê só 512
  tokens, contando claim, evidência, instruções e definições: num teste com 16 claims por dataset, cortou a evidência
  de 8 no SciFact e 2 no AVeriTeC. O `laya-multilingual` (mmBERT-base, `max_len=8192`) não cortou nada. Cada predição
  registra `truncated` e `state_tokens_dropped`, e o `metrics.json` soma os cortes em `api_usage`.
- **Revisão fixada**: `LAYA_REVISION=reviewed`, os commits revisados pelos autores.
- **Instalação**: o `laya==0.4.8` **não** está no `envs/jev` e o `setup.sh` não o instala. Na máquina original ele
  ficava num venv à parte (`~/venvs/s1`, Python 3.12), usado pelo `scripts/run_laya.sh`. Para rodar de novo, crie um
  env à parte com o `laya==0.4.8` e passe o Python dele em `PY=`.
- Resultados do Python 3.13 (descartados, ver [problemas conhecidos](#ambiente-e-problemas-conhecidos)) estão em
  `results_archive/laya-multilingual_py313` (fora do git).

## Lev e decider-2b

System One abertos baseados no Qwen3.5. Recebem a mesma requisição do Jev e rodam no próprio processo
(`lev.load(...).system_one` e `Decider.system_one`), lendo a resposta dos logits. Precisam de GPU (os kernels do
Qwen3.5 são do flash-linear-attention).

- **Instalação** (não incluída no `setup.sh`; na máquina original, num venv à parte, `~/venvs/s1`):

    ```bash
    pip install "transformers>=5" peft accelerate "decider-ai>=1.10.0" flash-linear-attention "lev[serve] @ git+https://github.com/Abhinavexists/lev#subdirectory=packages/lev"
    ```

  O decider-2b baixa ~4 GB; o Lev baixa o Qwen3.5-4B (9,3 GB) mais o adapter. `scripts/run_system_one_gpu.sh` roda os
  dois com retomada.
- O **decider-2b não foi avaliado**: dá segfault na GPU da máquina usada (RTX 5060 Ti, WSL2).

## Clef e Clef-Flash

[`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) (9B, pós-treinado do Qwen3.5-9B) e
[`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) (27B, do Qwen3.8-27B), Apache-2.0. A API é compatível com a
do Jev. Uma "joint schema head" lê a resposta num único forward pass.

- **Código**: o `joint_schema_model.py` vem com os pesos no HF. O backend `clef` (`ClefBackend`) usa as funções
  oficiais dele (`encode_record`, `collate_records`, `systemone_answer`), na **revisão fixada** em `MODELS`. Contexto de
  16.384 tokens (o padrão oficial); se a evidência passar disso, o fim do `state` é cortado e registrado em `truncated`
  e `state_tokens_dropped` (não aconteceu em nenhum dataset com o Clef-Flash).
- **Clef-Flash em 8-bit**: em bf16 ele tem 19 GB e não cabe numa GPU de 16 GB. Em 8-bit: 10,9 GB na GPU, ~0,25 s por
  claim (~1 h para os 5 datasets numa RTX 5060 Ti). A head, o `lm_head` (que a head usa) e o encoder de visão (não
  usado) ficam em bf16.
- **Clef (27B) em 8-bit, no servidor**: 55 GB em bf16, ~31 GB em 8-bit, ~19 GB em 4-bit (as embeddings e o `lm_head`,
  de 248k × 5.120, não são quantizados). O `load_release_model` oficial põe o modelo inteiro numa placa só, então ele
  precisa de **uma** GPU de ≥ 64 GB em bf16 ou ≥ 40 GB em 8-bit. Rodamos em 8-bit (mesma quantização do Clef-Flash)
  numa GPU de 48 GB. Alternativa: a API do Workers AI (`@cf/cloudflare/clef`, US$ 0,24 por milhão de tokens de
  entrada; ~US$ 2,60 nos 5 datasets).
- O aviso do transformers "fast path is not available" é por causa do `causal-conv1d`: só a convolução cai para o
  torch; a atenção linear usa o kernel do flash-linear-attention.

## Open-Jev-9B

[`ZefanCai/Open-Jev-9B`](https://huggingface.co/ZefanCai/Open-Jev-9B) é um LoRA (rank 8) e uma head escalar sobre o
Qwen3.5-9B (revisão fixada pelo próprio checkpoint), de um autor independente (adapter Apache-2.0, código MIT). Apesar
do nome, **não é o OpenJev** (27B, abaixo).

- **Código**: o backend `open-jev` (`OpenJevBackend`) usa o preditor oficial do pacote `open-jev`
  (`jev.serving.load_predictor`, commit fixado). Cada rótulo vira um prompt próprio ("Context / Question / Proposed
  answer ... Answer Yes or No"), pontuado num forward separado; a temperatura salva (1,897) calibra o softmax entre os
  rótulos.
- **Instalação**: o `setup.sh` instala o pacote com `--no-deps` de propósito: ele pede transformers 5.10.2, e o resto
  do projeto usa o 5.14.1 (o Open-Jev funciona com ele).
- **Limite de 4.096 tokens por rótulo**: o código oficial recusa entradas maiores. Cortamos o fim da evidência até
  caber, e a predição registra `truncated` e `state_tokens_dropped`. Só aconteceu em 1 claim do SciFact (40 tokens).
- **8-bit**: as camadas de texto têm 13,8 GB em bf16 e não cabiam nos ~12,8 GB livres da GPU de 16 GB. Rodamos em 8-bit
  (`JEV_LOAD_8BIT=1` do próprio carregador). O carregador avisa que a head foi treinada contra o bf16. 8,4 GB na GPU,
  0,5 a 1 s por claim (~2 h para os 5 datasets).

## OpenJev (27B)

O OpenJev ([`openjev/openjev`](https://huggingface.co/openjev/openjev)) é a versão aberta do Jev, com 27B
(Qwen3.8-27B). Roda com o vLLM e um helper oficial que responde em `/v1/systemone` no formato da API do Jev. Por isso
usa o mesmo backend do Jev, apontando para o servidor local (sem chave): o claim, as instruções e os rótulos são
exatamente os mesmos.

- `scripts/run_openjev_27b.sh` baixa os pesos, sobe o vLLM e o helper com as flags dos cards
  (`--max-model-len 16384`, `--max-logprobs 64`, `--gdn-prefill-backend triton`, `--quantization fp8`; helper com
  `READOUT_T=0.85`, `READOUT_NOUL_T=1.829074`, `READOUT_TARGETED=1`, `READOUT_INSTR_STYLE=pyrepr`), roda os datasets e
  derruba os servidores no fim. O vLLM e o helper sobem em **portas livres** (num servidor compartilhado, as padrão
  podem ser de outra pessoa) e o `main.py` recebe a URL em `OPENJEV_URL`.
- `openjev` (padrão): v1, checkpoint FP8 ([`openjev/openjev-FP8`](https://huggingface.co/openjev/openjev-FP8), ~29 GB;
  segundo o card, 84,2% contra 84,0% do modelo em 16 bits). Cabe com folga numa GPU de 48 GB.
- `openjev-1.1` (`MODEL=openjev-1.1`): não tem checkpoint FP8; o vLLM lê os pesos em bf16 (54 GB) e quantiza ao
  carregar. Não testamos se isso cabe em 48 GB.
- Uma leitura por pergunta (sem o "read twice", que custa ~3,3× o tempo). O FP8 do vLLM precisa de GPU Ampere ou mais
  nova. Licença dos pesos: CC BY-NC 4.0.
- No fim, `results/openjev/helper_version.json` guarda a versão do helper e as constantes de calibração.

## Contaminação dos dados de treino

Importante para o artigo: reporte junto dos resultados.

- **Lev e decider-2b viram nossos datasets no treino** (conferido no README do Lev e no código de dados do
  `decider-ai`, `decider/data/tasks_extended.py`):
  - **FEVER**: está no treino dos dois. O decider usa exatamente o `copenlu/fever_gold_evidence`, a nossa fonte, no
    split `train`; nós avaliamos no `test`. Os claims são diferentes, mas a distribuição é a mesma, então no FEVER
    esses modelos **não são zero-shot**.
  - **LIAR**: o decider foi treinado no **LIAR2** (`chengxuphd/liar2`), uma versão estendida do LIAR com splits
    próprios. Declarações do nosso test podem ter aparecido no treino.
- **Open-Jev-9B**: o treino (80.816 exemplos sintéticos de jogos, fluxos de trabalho, atendimento, raciocínio e
  Wikispeedia; ver `package/metrics.json` do checkpoint) não inclui nenhum dos nossos datasets.
- **Jev, Laya, Clef/Clef-Flash**: não publicam os dados de treino em detalhe, então não dá para verificar.
- **OpenJev**: ainda a conferir.

## Ambiente e problemas conhecidos

- **Python 3.12, nunca 3.13.** Na máquina original o Python 3.13 dava segfault aleatório no próprio interpretador (o
  `scripts/run_v3.sh` do mestrado mediu 5 em 250 contra 0 em 250 no 3.12). O primeiro venv do Laya era 3.13 e
  quebrava sem parar; esses resultados foram descartados.
- **`gcc` no `PATH`.** O Triton compila os kernels do Qwen3.5 (flash-linear-attention) e precisa de um compilador C.
  O `setup.sh` instala o `gcc` do conda-forge no env, e os scripts põem `envs/jev/bin` no `PATH`. Sem isso o
  flash-linear-attention cai para a CPU.
- **Segfault ao iniciar.** Na RTX 5060 Ti (WSL2) acontece às vezes ao iniciar o CUDA, e sempre nas primeiras execuções
  com o cache do Triton vazio (enquanto ele compila os kernels). Os `scripts/run_*.sh` relançam e retomam do último
  checkpoint; só se preocupe se aparecer `=== desistindo`.
- **Scripts antigos.** `scripts/run_local_overnight.sh` (LLMs em sequência), `scripts/run_laya.sh` e
  `scripts/run_system_one_gpu.sh` foram usados na máquina original, com envs e caches de lá. Num computador novo, use
  `scripts/run.sh` para os LLMs (ver o README).
