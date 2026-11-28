# Fact-checking com LLMs sobre evidência original

O modelo recebe **claim + evidência original do dataset** (sem retrieval) e dá o veredito usando os
**rótulos e definições oficiais de cada dataset**. Cada dataset tem o seu prompt, com a tarefa, os
rótulos/definições e as regras do guia de anotação.

## Estrutura

```
main.py                 # escolhe modelo + datasets e roda (configuração no topo do arquivo)
download_data.py        # baixa e normaliza os datasets
core/
  benchmark.py          # classe base: Example, Label, montagem do prompt, leitura dos splits
  models.py             # backends: hf, jev (API), laya, lev, decider (System One locais), openai (ChatGPT), mock
  parsing.py            # extrai o rótulo da resposta (Verdict: X; remove <think>)
  metrics.py            # acurácia, macro-F1, P/R/F1 por classe, matriz de confusão
  runner.py             # loop de avaliação, retomável, grava resultados
benchmarks/
  averitec/  benchmark.py  data/{train,dev}.jsonl        data/raw/ (gerados pelo download_data.py)
  fever/     benchmark.py  data/{dev,test}.jsonl
  liar/      benchmark.py  data/{train,dev,test}.jsonl
  scifact/   benchmark.py  data/{train,dev}.jsonl
  climatefever/ benchmark.py data/test.jsonl
results/<modelo>/<dataset>/<split>[_n<N>]/  predictions.jsonl, metrics.json, prompt_example.txt
results/summary.csv     # uma linha por execução
resultados.ipynb        # tabelas de resultados (salvo já executado)
```

## Resultados

Os resultados completos estão versionados em `results/`: 14 modelos × 5 datasets, todos sobre o dataset inteiro
(splits na tabela de datasets abaixo). Cada execução tem as predições (`predictions.jsonl`: id, rótulo correto,
rótulo previsto e a resposta do modelo), as métricas (`metrics.json`) e um exemplo do prompt usado
(`prompt_example.txt`). Testes com `--limit` (`_n<N>`) não são versionados.

- **System One:** Jev (`jev-1.14.0`, API), Laya (`laya-multilingual`), Lev, Clef-Flash (9B, 8-bit), Open-Jev-9B (8-bit).
- **LLMs abertos (8-bit):** Llama-3.1-8B, Qwen3-8B, Gemma-4-E4B, Gemma-3-4B, DeepSeek-R1-Distill-Llama-8B,
  Mistral-7B-Instruct-v0.3.
- **LLMs proprietários (API da OpenAI):** GPT-6 Luna, GPT-5-mini, GPT-4o-mini.

O [`resultados.ipynb`](resultados.ipynb) está salvo com as saídas, então as tabelas aparecem direto no GitHub. O
decider-2b está configurado em `main.py`, mas não foi avaliado: dá segfault na GPU da máquina usada (RTX 5060 Ti, WSL2).

## Uso (no servidor)

Os dados não ficam no repositório: alguns datasets não permitem redistribuição, e somam ~85 MB.
O `download_data.py` baixa as fontes originais e gera exatamente os mesmos arquivos em `benchmarks/*/data/`.

```bash
git clone https://github.com/lucasfrag/jev-fact-checking.git && cd jev-fact-checking
```

**Tudo fica dentro da pasta do projeto** (e fora do git): os envs conda em `envs/` (`envs/jev`, `envs/openjev`), os
pesos do Hugging Face em `hf-cache/` e os caches de Triton, CUDA e vLLM em `.cache/`. Os `scripts/run_*.sh` (via
`scripts/env.sh`) e o `main.py` já apontam para lá; para pôr os pesos em outro disco, use `JEV_HF_HOME=/caminho`. Rode
os comandos abaixo de dentro da pasta do projeto. Fora dela ficam só o próprio Miniconda (`~/miniconda3`, com o cache
de pacotes do conda) e o cache do pip.

Use **Python 3.12**, num env do Miniconda (conda-forge). **Não use o Python 3.13**: nesta máquina ele dá segfault
aleatório no próprio interpretador (ver Laya, abaixo). O `gcc` do conda-forge é para o Triton, que compila os kernels
do Qwen3.5 (flash-linear-attention) e não acha compilador num WSL recém-instalado.

```bash
~/miniconda3/bin/conda create -y -p envs/jev --override-channels -c conda-forge python=3.12 gcc gxx
```

```bash
envs/jev/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0" "torchvision==0.26.0"
```

```bash
envs/jev/bin/python -m pip install "transformers==5.14.1" "accelerate==1.15.0" "bitsandbytes==0.49.2" "huggingface-hub==1.33.0" safetensors "openai>=1.40" flash-linear-attention pillow
```

Para o Open-Jev-9B: o `peft` e o carregador oficial num commit fixado. O `--no-deps` é de propósito: o pacote pede
transformers 5.10.2, e o resto do projeto usa o 5.14.1 (o Open-Jev funciona com ele).

```bash
envs/jev/bin/python -m pip install "peft==0.19.1" && envs/jev/bin/python -m pip install --no-deps "open-jev @ git+https://github.com/Zefan-Cai/Open-Jev@bd4118882f733574a3250a4b65fe4d884130c08b"
```

Para rodar à mão, ative o env (`conda activate ./envs/jev`) ou ponha `envs/jev/bin` no `PATH`. Sem isso, o
Triton não acha o `gcc`, e o flash-linear-attention cai para a CPU. Os scripts já fazem isso sozinhos.

Ou, num ambiente que já tenha o torch:

```bash
pip install -r requirements.txt
```

```bash
python download_data.py
```

Para usar só uma placa (ex.: a 2), defina a variável antes do comando. Dentro do Python, essa placa
aparece como `cuda:0`. Ao carregar o modelo, o log mostra as GPUs visíveis e avisa se o modelo não coube
e foi parcialmente para a CPU.

```bash
CUDA_VISIBLE_DEVICES=2 python main.py --model qwen3-8b --limit 20
```

O código de dados/prompt/métricas só usa a biblioteca padrão. Os modelos rodam direto com `transformers`,
baixados do Hugging Face na primeira execução. O Llama é gated: faça `huggingface-cli login` com um
token que tenha acesso.

```bash
python main.py --list                         # modelos e datasets disponíveis
```

```bash
python main.py --show-prompt --datasets liar  # ver o prompt exato de um dataset
```

```bash
python main.py --model qwen3-8b --datasets averitec scifact --limit 50
```

```bash
python main.py --model llama3.1-8b            # todos os DATASETS, splits completos
```

```bash
for m in llama3.1-8b qwen3-8b gemma4-e4b deepseek-r1-8b; do python main.py --model $m; done
```

### Rodar o Laya (CPU) em paralelo

O Laya roda na CPU, então pode rodar ao mesmo tempo que os modelos da GPU. `scripts/run_laya.sh` roda o
`laya-multilingual` em todos os datasets, com retomada e log em `logs/laya.log`. Ele usa o Python 3.12 do venv
`~/venvs/s1` na CPU (`CUDA_VISIBLE_DEVICES` vazio) e deixa núcleos livres para o job da GPU (`THREADS=16`).

```bash
nohup bash scripts/run_laya.sh > /dev/null 2>&1 &
```

### Rodar todos os modelos locais em sequência

`scripts/run_local_overnight.sh` roda os modelos locais um por vez, com log em `logs/overnight.log`.
Primeiro roda os 4 datasets menores para todos os modelos e depois o FEVER. Cada execução retoma de onde
parou. Se der segfault 2 vezes seguidas, o script para, porque isso indica um driver de GPU quebrado.

```bash
nohup bash scripts/run_local_overnight.sh > /dev/null 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 QUANT= BATCH=16 nohup bash scripts/run_local_overnight.sh > /dev/null 2>&1 &
```

O primeiro comando é para uma GPU de 16 GB, em 8-bit (o padrão). O segundo é para o servidor, em bf16.
Por padrão o script roda com `HF_HUB_OFFLINE=1`, para não alterar um cache do HF compartilhado com outros
projetos. Se o modelo ainda não estiver baixado, use `HF_HUB_OFFLINE=0` na primeira vez.

- Configuração padrão no topo de `main.py`: `MODEL`, `DATASETS`, `SPLITS`, `LIMIT`, `OUTPUT_FORMAT`...
- `--limit N` usa uma amostra aleatória fixa (`--seed`). Todos os modelos veem os mesmos claims.
- **Retomável**: se cair, rode o mesmo comando de novo. O que já tem saída é reaproveitado e o que
  falhou é refeito. `--overwrite` recomeça do zero.
- `--output-format label_only` pede só o rótulo. O padrão (`justification`) pede
  `Justification: ...` + `Verdict: <rótulo>`.
- `--no-metadata` tira speaker/data/contexto do prompt (AVeriTeC e LIAR).

### Clef (27B) no servidor do laboratório

O Clef de 27B roda em 8-bit (~31 GB de pesos) numa GPU de 48 GB. Passo a passo num Linux sem nada instalado:

1. **GPU e driver.** Veja o modelo da placa e a "CUDA Version" do driver. Placas Ampere ou mais novas (RTX A6000,
   A40, L40S, RTX 6000 Ada) servem. Uma Quadro RTX 8000 (Turing) não tem bf16 nativo e pode não funcionar.

    ```bash
    nvidia-smi
    ```

2. **Miniconda** (se ainda não tiver). O Python da base do Miniconda é 3.13, mas ele não é usado: os experimentos
   rodam no env `envs/jev`, de Python 3.12, dentro do projeto.

    ```bash
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && bash ~/miniconda.sh -b -p ~/miniconda3
    ```

3. **Env `envs/jev`** (Python 3.12, com o `gcc` que o Triton usa), dentro da pasta do projeto:

    ```bash
    ~/miniconda3/bin/conda create -y -p envs/jev --override-channels -c conda-forge python=3.12 gcc gxx
    ```

4. **PyTorch.** Use a build de CUDA que o driver suporta: `cu130` se o `nvidia-smi` mostrar CUDA ≥ 13.0, `cu128`
   se mostrar 12.8 ou 12.9, e `cu126` se mostrar 12.6 ou 12.7. Troque o `cu130` no comando:

    ```bash
    envs/jev/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0" "torchvision==0.26.0"
    ```

5. **Resto das dependências:**

    ```bash
    envs/jev/bin/python -m pip install "transformers==5.14.1" "accelerate==1.15.0" "bitsandbytes==0.49.2" "huggingface-hub==1.33.0" safetensors "openai>=1.40" flash-linear-attention pillow
    ```

6. **Conferir o ambiente** (deve mostrar a GPU com ~48 GB e `bf16 True`):

    ```bash
    envs/jev/bin/python -c "import torch, transformers, bitsandbytes, fla; print(torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30), 'GB', 'bf16', torch.cuda.is_bf16_supported())"
    ```

7. **Dados.** Baixe os datasets e confira que são idênticos aos da máquina local (todas as linhas devem dar `OK`):

    ```bash
    envs/jev/bin/python download_data.py && md5sum -c benchmarks/data.md5
    ```

8. **Teste curto** (20 claims do SciFact). A 1ª vez baixa os ~55 GB de pesos para `hf-cache/`, dentro do projeto; para outro disco,
   defina `JEV_HF_HOME=/caminho`. Com mais de uma GPU, escolha a placa com `CUDA_VISIBLE_DEVICES=<n>`.

    ```bash
    MODEL=clef LIMIT=20 DATASETS=scifact bash scripts/run_clef.sh
    ```

    Confira em `logs/clef-8bit.log` a memória usada na GPU (~31 GB depois de carregar) e o resultado; o
    `results/summary.csv` ganha uma linha `clef-8bit,scifact,dev,20,...`.

9. **Execução completa** (5 datasets, ~2,5 a 4 h; continua se a sessão SSH cair). Acompanhe com
   `tail -f logs/clef.log`. Se cair no meio, rodar o mesmo comando retoma do último checkpoint.

    ```bash
    MODEL=clef setsid nohup bash scripts/run_clef.sh > /dev/null 2>&1 &
    ```

10. **Trazer os resultados.** Versione a pasta e as linhas novas do `summary.csv` e mande para o GitHub. Na máquina
    local, `git pull` e `make` no paper atualizam a Tabela III.

    ```bash
    git add results/clef-8bit results/summary.csv && git commit -m "Publica os resultados do Clef (27B, 8-bit, 5 datasets)" && git push
    ```

### OpenJev (27B) no servidor do laboratório

O OpenJev ([`openjev/openjev`](https://huggingface.co/openjev/openjev)) é a versão aberta do Jev, com 27B
(Qwen3.8-27B). Ele roda com o vLLM e um helper oficial que responde em `/v1/systemone` no formato da API do Jev. Por
isso usa o mesmo `JevBackend` do Jev, apontando para o servidor local (sem chave): o claim, as instruções e os
rótulos são exatamente os mesmos. O `scripts/run_openjev_27b.sh` faz tudo: baixa os pesos, sobe o vLLM e o helper com
as flags dos cards, roda os 5 datasets e para os servidores no fim.

- `openjev` (padrão): v1, no checkpoint FP8 ([`openjev/openjev-FP8`](https://huggingface.co/openjev/openjev-FP8),
  ~29 GB; segundo o card, 84,2% contra 84,0% do modelo em 16 bits). Cabe com folga na GPU de 48 GB.
- `openjev-1.1`: a versão 1.1 ([`openjev/OpenJev-1.1`](https://huggingface.co/openjev/OpenJev-1.1)). Não tem
  checkpoint FP8: o vLLM lê os pesos em bf16 (54 GB) e quantiza ao carregar. Não testamos se isso cabe em 48 GB.
- Uma leitura por pergunta (sem o "read twice", que custa ~3,3× o tempo). Licença dos pesos: CC BY-NC 4.0.

Passo a passo, com o env `envs/jev` e os dados já prontos (passos 1 a 7 do Clef acima):

1. **GPU.** O FP8 do vLLM precisa de uma placa Ampere ou mais nova (A6000, A40, L40S, RTX 6000 Ada). Numa Turing
   (Quadro RTX 8000) não roda.

2. **Env `envs/openjev` com o vLLM**, separado do `envs/jev` (o vLLM traz o próprio torch). Versões travadas como no card:

    ```bash
    ~/miniconda3/bin/conda create -y -p envs/openjev --override-channels -c conda-forge python=3.12 gcc gxx
    ```

    ```bash
    envs/openjev/bin/python -m pip install "vllm==0.29.0" "openai==3.16.2" "httpx==0.28.1" "transformers==5.17.0" "zstandard==0.25.0"
    ```

    Se o vLLM não instalar ou não achar a GPU (driver antigo), o card usou o container oficial
    `vllm/vllm-openai:v0.29.0`.

3. **Teste curto** (20 claims do SciFact). A 1ª vez baixa ~29 GB para `hf-cache/` (ou `JEV_HF_HOME`); o vLLM leva
   alguns minutos para subir. Com mais de uma GPU, ponha `CUDA_VISIBLE_DEVICES=<n>` na frente.

    ```bash
    LIMIT=20 DATASETS=scifact bash scripts/run_openjev_27b.sh
    ```

    O log principal é `logs/openjev.log`; o do vLLM e o do helper ficam em `logs/openjev-vllm.log` e
    `logs/openjev-helper.log`. O `results/summary.csv` ganha uma linha `openjev,scifact,dev,20,...`.

4. **Execução completa** (5 datasets; continua se a sessão SSH cair):

    ```bash
    setsid nohup bash scripts/run_openjev_27b.sh > /dev/null 2>&1 &
    ```

    Se parar no meio, rodar de novo retoma do último checkpoint. No fim, `results/openjev/helper_version.json` guarda
    a versão do helper e as constantes de calibração usadas.

5. **Trazer os resultados:**

    ```bash
    git add results/openjev results/summary.csv && git commit -m "Publica os resultados do OpenJev (27B, FP8, 5 datasets)" && git push
    ```

### Modelos (`MODELS` em `main.py`)

Modelos do HF de ~8B rodando direto com `transformers` (`core/models.py`, `HFBackend`): bf16,
`device_map="auto"`, geração em lote (`batch_size=8`), gulosa (`temperature=0`), `max_tokens=512`.
Todos sem modo raciocínio (veredito direto).

| tag | checkpoint | observação |
|---|---|---|
| `jev` | `jev-1.14.0` (API do TypeSafe) | pergunta estruturada (Choice); ver abaixo |
| `laya` | `convaiinnovations/laya` (inglês, ModernBERT-large) | só comparação: contexto de 512 tokens corta a evidência |
| `laya-multilingual` | `convaiinnovations/laya` (multilingual, mmBERT-base) | **o Laya dos experimentos**: lê até 8.192 tokens |
| `lev` | [`interfaze-ai/lev`](https://huggingface.co/interfaze-ai/lev) (LoRA sobre Qwen3.5-4B) | System One aberto; GPU; ver contaminação |
| `decider-2b` | [`Mapika/decider-2b`](https://huggingface.co/Mapika/decider-2b) (Qwen3.5-2B) | System One aberto; GPU; ver contaminação |
| `clef-flash` | [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) (9B, Qwen3.5-9B) | System One aberto; GPU; 8-bit na GPU de 16 GB |
| `clef` | [`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) (27B, Qwen3.8-27B) | System One aberto; 8-bit na GPU de 48 GB do servidor (ver abaixo) |
| `open-jev-9b` | [`ZefanCai/Open-Jev-9B`](https://huggingface.co/ZefanCai/Open-Jev-9B) (LoRA + head sobre Qwen3.5-9B) | System One aberto, comunitário; GPU; 8-bit na GPU de 16 GB |
| `openjev` | [`openjev/openjev-FP8`](https://huggingface.co/openjev/openjev-FP8) (27B, Qwen3.8-27B) | System One aberto; vLLM + helper, só no servidor (ver acima) |
| `openjev-1.1` | [`openjev/OpenJev-1.1`](https://huggingface.co/openjev/OpenJev-1.1) (27B, Qwen3.8-27B) | idem, versão 1.1 (FP8 ao carregar) |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `enable_thinking=False` |
| `gemma4-e4b` | `google/gemma-4-E4B-it` | ~8B de parâmetros totais (4B efetivos) |
| `deepseek-r1-8b` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | o mesmo do mestrado |
| `chatgpt` | `gpt-6-luna` (API da OpenAI) | `reasoning_effort="none"`; ver abaixo |
| `mock` | — | rótulos aleatórios, para testar o pipeline |

- **Memória**: um 8B em bf16 ocupa ~16 GB + o KV cache do lote. Se der OOM, o backend reduz o
  `batch_size` sozinho. Com GPU grande, aumente o `batch_size` (`--batch-size 32`).
  - Em GPUs de até ~16 GB, use `--quantization 4bit` (ou `8bit`; precisa de `bitsandbytes`). Os
    resultados vão para `results/<modelo>-4bit/`, separados dos de bf16. Isso importa: quantizar muda
    um pouco as respostas, então não misture as duas condições na mesma tabela do artigo.
- **Laya (open-source, local)**: o [Laya](https://huggingface.co/convaiinnovations/laya), da Convai Innovations
  (Apache 2.0), é a alternativa aberta ao Jev, com a mesma interface "System One". A requisição é a mesma do
  Jev: uma pergunta Choice com `{rótulo: definição}`, sobre o claim e a evidência. Ele roda localmente, como um
  encoder que responde num único forward pass, sem gerar texto.
  - **Instalação**: o `laya==0.4.8` está no mesmo venv do Lev e do decider (`~/venvs/s1`, **Python 3.12**). Rode
    com o Python dele, por exemplo `~/venvs/s1/bin/python main.py --model laya-multilingual`.
    **Não use o Python 3.13 do miniconda base.** Nesta máquina ele dá segfault aleatório no próprio
    interpretador; o `scripts/run_v3.sh` do mestrado mediu 5 em 250 contra 0 em 250 no 3.12. O primeiro venv do
    Laya (`~/venvs/laya`) era 3.13 e quebrava sem parar. Os resultados gerados nele foram descartados e estão em
    `results_archive/laya-multilingual_py313`.
  - **Checkpoints**: o `laya` (inglês) lê só **512 tokens**, contando claim, evidência, instruções e as
    definições dos rótulos. Ele corta a evidência longa, até em claims curtos. O `laya-multilingual`, com
    `max_len=8192`, lê tudo. Cada predição registra `truncated` e `state_tokens_dropped`, e o `metrics.json`
    soma os cortes em `api_usage`.
  - **Revisão fixada**: os checkpoints usam `LAYA_REVISION=reviewed`, os commits revisados pelos autores.
    Rode uma vez com `HF_HUB_OFFLINE=0` para baixá-los.
- **Lev e decider-2b (System One abertos, baseados no Qwen)**: recebem a **mesma requisição** do Jev e do Laya
  (pergunta Choice com `{rótulo: definição}`) e rodam no próprio processo (`Decider.system_one` e
  `lev.load(...).system_one`), lendo a resposta dos logits, sem gerar texto.
  - **Instalação**: num venv separado, para não mexer nos outros:

    ```bash
    python -m venv ~/venvs/s1
    ```

    ```bash
    ~/venvs/s1/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
    ```

    ```bash
    ~/venvs/s1/bin/python -m pip install "transformers>=5" peft accelerate "decider-ai>=1.10.0" flash-linear-attention "lev[serve] @ git+https://github.com/Abhinavexists/lev#subdirectory=packages/lev"
    ```

    Para rodar, use o Python desse venv: `~/venvs/s1/bin/python main.py --model decider-2b` (ou `--model lev`).
    Na primeira vez, rode com `HF_HUB_OFFLINE=0` para baixar os pesos: o decider-2b tem ~4 GB; o Lev baixa o
    Qwen3.5-4B (9,3 GB) mais o adapter.
  - Precisam de **GPU** para ter velocidade de experimento. Na CPU levam vários segundos por claim.
  - **Status (18/11/2026): integração ainda não validada ponta a ponta.** O código monta a mesma requisição dos
    outros System One, e os pacotes e pesos estão instalados em `~/venvs/s1` e `hf-cache/`. Mas o teste na CPU
    não terminou, porque os kernels do Qwen3.5 (flash-linear-attention) só rodam na GPU, e a GPU estava ocupada.
    Antes de rodar tudo, teste com `--limit 5`.
- **Clef e Clef-Flash (Cloudflare, System One abertos)**: [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash)
  (9B, pós-treinado do Qwen3.5-9B) e [`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) (27B, do Qwen3.8-27B),
  Apache-2.0. A API é compatível com a do Jev, então recebem a **mesma requisição** (pergunta Choice com
  `{rótulo: definição}`). Uma "joint schema head" lê a resposta num único forward pass, sem gerar texto.
  - **Código**: o `joint_schema_model.py` vem junto dos pesos no HF. O backend `clef` (`core/models.py`, `ClefBackend`)
    usa as funções oficiais dele (`encode_record`, `collate_records`, `systemone_answer`), na **revisão fixada** em
    `MODELS`. O contexto é de 16.384 tokens (o padrão oficial). Se a evidência passar disso, o fim do `state` é cortado,
    e cada predição registra `truncated` e `state_tokens_dropped`, como no Laya.
  - **Clef-Flash (9B) em 8-bit**: em bf16 ele tem 19 GB e não cabe na RTX 5060 Ti (16 GB, com ~2,7 GB usados pelo
    Windows). Rodamos em 8-bit (`--quantization 8bit`, como os LLMs abertos), e os resultados vão para
    `results/clef-flash-8bit/`. A head, o `lm_head` (que a head usa) e o encoder de visão (não usado) ficam em bf16.
  - **Clef (27B) não roda na máquina local** (RTX 5060 Ti de 16 GB). Em bf16 são 55 GB, em 8-bit ~31 GB, e em 4-bit
    ~19 GB (as embeddings e o `lm_head`, de 248k × 5.120, não são quantizados). Nada disso cabe em 16 GB de GPU, e o
    offload para a CPU também não funciona, porque o WSL tem 31 GB de RAM. O `load_release_model` oficial põe o
    modelo inteiro numa placa só, então ele precisa de **uma** GPU de ≥ 64 GB em bf16 ou de ≥ 40 GB em 8-bit.
    **Rodamos em 8-bit na GPU de 48 GB do servidor do laboratório** (mesma quantização do Clef-Flash), com o passo a
    passo de [Clef (27B) no servidor](#clef-27b-no-servidor-do-laboratório). A alternativa seria a API do Workers AI
    (`@cf/cloudflare/clef`, US$ 0,24 por milhão de tokens de entrada; ~US$ 2,60 nos 5 datasets).
  - **Rodar**: `scripts/run_clef.sh` roda o `clef-flash` em 8-bit em todos os datasets, com retomada e log em
    `logs/clef.log` e `logs/clef-flash-8bit.log`. Na RTX 5060 Ti: 10,9 GB na GPU, ~0,25 s por claim (~1 h para os
    5 datasets; a 1ª chamada é mais lenta, porque o Triton compila os kernels). O aviso do transformers "fast path is
    not available" é por causa do `causal-conv1d` (só a convolução cai para o torch; a atenção linear usa o kernel do
    flash-linear-attention). Às vezes ele dá segfault ao iniciar o CUDA, como os outros modelos nesta máquina, e o
    script relança e retoma.

    ```bash
    setsid nohup bash scripts/run_clef.sh > /dev/null 2>&1 &
    ```

  - Contaminação: o card não lista os dados de treino, então não dá para verificar (como no Jev e no Laya).
- **Open-Jev-9B (comunitário)**: [`ZefanCai/Open-Jev-9B`](https://huggingface.co/ZefanCai/Open-Jev-9B) é um LoRA
  (rank 8) e uma head escalar sobre o Qwen3.5-9B (revisão fixada pelo próprio checkpoint), de um autor independente
  (adapter Apache-2.0, código MIT). Apesar do nome, **não é o OpenJev** (`openjev`, 27B; ver acima).
  - **Código**: o backend `open-jev` (`core/models.py`, `OpenJevBackend`) usa o preditor oficial do pacote `open-jev`
    (`jev.serving.load_predictor`, commit fixado). Cada rótulo vira um prompt próprio ("Context / Question / Proposed
    answer ... Answer Yes or No"), pontuado num forward separado; a temperatura salva (1,897) calibra o softmax entre
    os rótulos. Mesma pergunta Choice do Jev.
  - **Limite de 4.096 tokens por rótulo**: o código oficial recusa entradas maiores. Para não perder o claim,
    cortamos o fim da evidência até caber, e a predição registra `truncated` e `state_tokens_dropped`. Na prática
    quase não acontece: só 1 claim do SciFact passa do limite (medianas de 300 a 700 tokens).
  - **8-bit**: as camadas de texto têm 13,8 GB em bf16 e não cabem nos ~12,8 GB livres da RTX 5060 Ti. Rodamos em
    8-bit (`--quantization 8bit`, pelo `JEV_LOAD_8BIT=1` do próprio carregador), como o Clef-Flash e os LLMs abertos.
    O carregador avisa que a head foi treinada contra o bf16. Na RTX 5060 Ti: 8,4 GB na GPU, 0,5 a 1 s por claim
    (~2 h para os 5 datasets).

    ```bash
    setsid nohup bash scripts/run_open_jev_9b.sh > /dev/null 2>&1 &
    ```

  - Contaminação: o treino (80.816 exemplos sintéticos de jogos, fluxos de trabalho, atendimento, raciocínio e
    Wikispeedia; ver `package/metrics.json`) não inclui nenhum dos nossos datasets de fact-checking.
- **Jev (API do TypeSafe)**: o Jev ([docs](https://docs.typesafe.ai)) é um modelo "System One". Ele
  não gera texto: responde perguntas tipadas. Exporte a chave antes (`export TYPESAFE_API_KEY=...`;
  pega no [console](https://console.typesafe.ai/keys)). Ele não usa GPU.
  - Cada claim vira **uma pergunta Choice**. `state` leva o claim, os metadados e a evidência, no mesmo
    texto que os LLMs recebem. `instructions` leva a tarefa e as regras do guia. `criteria` leva
    `{rótulo: definição oficial}`. O conteúdo é o mesmo do prompt dos LLMs, só que no formato do Jev.
    Para ver a requisição exata: `python main.py --show-prompt --model jev`.
  - A resposta é o rótulo direto, sem parsing (`parsed_by = "structured"`). Cada linha do
    `predictions.jsonl` guarda também a `probabilities` de cada rótulo e a `confidence`, o que serve
    para análises de calibração.
  - A versão está fixada em `jev-1.14.0`, porque o alias `jev-latest` muda com novas versões. Cobra só
    pelos tokens de entrada (US$ 0,042 por milhão); o `metrics.json` registra os tokens em `api_usage`.
  - Não precisa de pacote extra: a chamada HTTP usa a biblioteca padrão, com novas tentativas em
    429/529/5xx.
- **ChatGPT (API)**: exporte a chave antes de rodar (`export OPENAI_API_KEY=...`). A chave nunca vai
  para o código. Requisições em paralelo (`concurrency=8`), com novas tentativas em rate limit, timeout
  ou erro 5xx.
  - Para usar outro modelo, troque `model` na entrada ou crie outra. Já existem `chatgpt` (`gpt-6-luna`)
    e `chatgpt-terra` (`gpt-6.1-terra`). Os modelos atuais da OpenAI são de raciocínio:

    | modelo | entrada / saída (US$ por milhão de tokens) | sem raciocínio (`reasoning_effort="none"`)? |
    |---|---|---|
    | `gpt-6-luna` | 0,10 / 0,50 | sim |
    | `gpt-6.1-terra` | 1 / 5 | sim |
    | `gpt-6.2-sol` | 2 / 10 | não, mínimo `low` |
    | `gpt-6.2-astra` | 8 / 40 | não, mínimo `low` |

    Com Sol/Astra o modelo raciocina antes de responder, o que muda a comparação com os modelos locais
    (que rodam sem raciocínio). O raciocínio também consome o limite da resposta, então use `max_tokens`
    maior (ex.: 4096). Se o modelo recusar o `reasoning_effort` configurado, a execução **para com erro**
    em vez de seguir com o raciocínio padrão.
  - Se o modelo recusar `temperature`/`seed`, o parâmetro é removido automaticamente (com aviso no log).
  - Cobra por token: teste com `--limit` antes. O `metrics.json` registra os tokens gastos em `api_usage`.
- **DeepSeek**: não existe DeepSeek-V3.1 de ~8B (o V3.1 tem 671B). Os DeepSeek de 8B são os destilados
  do R1, que são modelos de raciocínio. Para ficarem comparáveis aos outros, o prompt termina com um
  `<think>` vazio já fechado (`empty_think=True`, igual ao Qwen3 com `enable_thinking=False`), e o system
  prompt vai junto da mensagem do usuário (`merge_system=True`, recomendação da DeepSeek).
- Respostas com `<think>...</think>` são limpas antes de extrair o rótulo. Cada predição registra a
  regra usada para achar o rótulo (`parsed_by`). `verdict` é a linha `Verdict: X`, que é o normal.
  `fallback` é quando o modelo não seguiu o formato e pegamos o último rótulo citado no texto (menos
  confiável). O total de fallbacks aparece no `metrics.json` e no `summary.csv`.

### Tabela de resultados

`resultados.ipynb` (na raiz) monta **uma tabela por dataset**: modelos nas linhas, com Acurácia, F1 macro
e F1 micro, além de `n`, status e respostas inválidas. No fim há uma visão geral do F1 macro, com modelos
× datasets. As métricas são calculadas a partir dos `predictions.jsonl`, então execuções em andamento
também aparecem, marcadas como `parcial (feitos/total)`. Por padrão, as amostras com `--limit` ficam de
fora (`INCLUIR_AMOSTRAS = True` para incluí-las).

Para o artigo (IJCNN 2027, pasta `../jev-fact-checking-paper`), `scripts/export_latex.py` gera as tabelas LaTeX com
a mesma leitura: duas tabelas principais (Acc e F1 macro, modelos × datasets), uma dos modelos pagos (APIs: Jev e
GPT, `results_paid.tex`) e outra dos abertos (o resto, `results_open.tex`), com o negrito dentro de cada tabela, e a
tabela dos datasets. As tabelas de F1 por classe saíram do artigo por falta de espaço, mas continuam disponíveis com
`--per-class`, e a tabela única antiga com `--single-main`. Execuções parciais saem com † e o n/N no rodapé. Na pasta
do artigo, `make` regenera as tabelas e compila.

## Datasets

| dataset | split avaliado | n | rótulos | evidência original |
|---|---|---|---|---|
| AVeriTeC | dev (o teste não tem rótulos públicos) | 500 | Supported, Refuted, Not Enough Evidence, Conflicting Evidence/Cherrypicking | pares pergunta-resposta dos anotadores |
| FEVER | test (= paper_test) | 9.908 | SUPPORTS, REFUTES, NOT ENOUGH INFO | sentenças da Wikipédia |
| LIAR (LIAR-PLUS) | test | 1.273 | TRUE, MOSTLY TRUE, HALF TRUE, MOSTLY FALSE, FALSE, PANTS ON FIRE | justificativa extraída do relatório do PolitiFact |
| SciFact | dev (o teste não tem rótulos públicos) | 300 | SUPPORTS, REFUTES, NOINFO | abstracts citados pelo claim |
| Climate-FEVER | test (split único) | 1.535 | SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED | 5 sentenças da Wikipédia |


### De onde vêm os rótulos e as definições

- **AVeriTeC**: guia de anotação, Apêndice J.3.4 do artigo (Schlichtkrull et al., 2023,
  [arXiv:2305.13117](https://arxiv.org/abs/2305.13117)). Ex.: *"Supported: The claim is supported by
  the arguments and evidence presented."* As notas sobre NEE e Refuted do mesmo guia entram como regras.
  Os nomes dos rótulos são os do `eval.py` oficial.
- **FEVER**: Seção 3.2 e Apêndices A.7/A.8 (guia da tarefa de rotulagem) de Thorne et al., 2018
  ([arXiv:1803.05355](https://arxiv.org/abs/1803.05355)): o que conta como support/refute, a definição
  de NEI e regras como *"avoid applying your own world-knowledge"*.
- **LIAR**: definições **literais** do Truth-O-Meter do
  [PolitiFact](https://www.politifact.com/article/2018/feb/12/principles-truth-o-meter-politifacts-methodology-i/),
  que é a fonte dos rótulos do LIAR. `barely-true` no arquivo = *Mostly False* (nome antigo).
  O `metrics.json` também traz o LIAR binário (true/mostly-true/half-true vs. o resto).
- **SciFact**: [guia de anotação de evidência](https://scifact.s3-us-west-2.amazonaws.com/doc/evidence-annotation-instructions.pdf),
  Seções 3.2 (direção: Supports/Contradicts) e 3.3 (suporte total/parcial, "withhold scientific
  skepticism"). Os nomes dos rótulos são os do artigo (Wadden et al., 2020, [arXiv:2004.14974](https://arxiv.org/abs/2004.14974)).
- **Climate-FEVER**: Apêndice D de Diggelmann et al., 2020 ([arXiv:2012.00614](https://arxiv.org/abs/2012.00614)).
  O rótulo do claim é definido a partir dos vereditos de cada sentença: SUPPORTS = alguma apoia e as
  outras são NEI; REFUTES = alguma refuta e as outras são NEI; NOT_ENOUGH_INFO = todas NEI;
  DISPUTED = há apoio e refutação. Conferimos: essa regra reproduz o rótulo gold em 1.535/1.535 claims.

### Decisões e ressalvas (importante para o artigo)

- **Contaminação: Lev e decider-2b viram nossos datasets no treino.** Isso foi conferido no README do Lev e no
  código de dados do `decider-ai` (`decider/data/tasks_extended.py`):
  - **FEVER**: está no treino dos dois. O decider usa exatamente o `copenlu/fever_gold_evidence`, a nossa
    fonte, no split `train`; nós avaliamos no `test`. Os claims são diferentes, mas a distribuição é a mesma, então
    no FEVER esses dois modelos **não são zero-shot**.
  - **LIAR**: o decider foi treinado no **LIAR2** (`chengxuphd/liar2`), uma versão estendida do LIAR com splits
    próprios. Declarações do nosso test podem ter aparecido no treino.
  - Jev e Laya não publicam os dados de treino em detalhe, então não dá para verificar a contaminação deles.
  - **No artigo, reporte isso junto dos resultados** de FEVER e LIAR desses modelos.
- **Laya: usamos o `laya-multilingual`, não o `laya` (inglês), por causa do tamanho do contexto.** O
  checkpoint em inglês lê só 512 tokens, contando claim, evidência, instruções e as definições dos rótulos.
  Com isso ele corta a evidência: num teste com 16 claims por dataset, cortou 8 de 16 no SciFact e 2 de 16 no
  AVeriTeC. O `laya-multilingual` (mmBERT-base, `max_len=8192`) lê até 8.192 tokens e não cortou nada em
  nenhum dataset. O `laya` continua em `MODELS` só para comparação, e não entra nos experimentos.
- **FEVER / NOT ENOUGH INFO**: o FEVER não tem evidência gold para NEI. Usamos
  [`copenlu/fever_gold_evidence`](https://huggingface.co/datasets/copenlu/fever_gold_evidence), que
  resolve o texto das sentenças gold. Para os claims NEI, as sentenças foram obtidas por retrieval
  **pelos autores desse dataset**. Nós não fazemos retrieval nenhum, mas essa evidência de NEI não
  é "gold". O campo `meta.evidence_source` marca isso. Linhas por conjunto de evidência foram
  agrupadas por claim.
- **LIAR-PLUS v1, e não v2**: os arquivos atuais do repo (`*2.tsv`, v2) têm justificativas
  **desalinhadas** dos claims ([issue #4](https://github.com/Tariq60/LIAR-PLUS/issues/4)). Medimos
  pelo sobrenome do speaker presente na justificativa: v1 ≈ 72–74% em todos os splits, contra
  v2 = 10% no train e 42% no test. Usamos a v1 (commit `42d9791`, indicado no próprio README do repo).
  Sobre ela reaplicamos a lista de palavras proibidas da v2 (`forbidden_words.txt`), que remove ~6% das
  frases que poderiam vazar o veredito. Isso se desliga com `FILTER_VERDICT_WORDS` em
  `benchmarks/liar/benchmark.py`. Claims sem justificativa ficam de fora (10 no test).
  As colunas de histórico do speaker não são usadas, porque vazam o rótulo.
- **AVeriTeC**: a evidência são as perguntas e respostas dos anotadores. O campo `justification`
  fica em `meta`, mas **nunca** vai para o prompt, porque descreve o veredito.
- **SciFact**: a evidência são todos os abstracts citados pelo claim, também para NOINFO. Assim o
  formato da entrada não denuncia o rótulo (por isso não usamos só as frases-rationale).
- **Climate-FEVER**: as 5 sentenças foram escolhidas pelo sistema de retrieval **dos autores** e depois
  anotadas. Usamos exatamente esse conjunto, sem retrieval nosso. Os rótulos por sentença ficam em
  `meta`, fora do prompt.
- Resposta sem rótulo reconhecível conta como erro (`invalid` no `metrics.json`).

## Adicionar um dataset

1. Crie `benchmarks/<nome>/benchmark.py` com uma subclasse de `core.benchmark.Benchmark` definindo
   `task`, `labels` (com as definições oficiais), `guidelines`, `splits`, `download()` e `format_evidence()`.
   Use os existentes como modelo.
2. Crie `benchmarks/<nome>/__init__.py` e registre em `benchmarks/__init__.py`.
3. Rode `python download_data.py <nome>` e `python main.py --show-prompt --datasets <nome>`.
