# Fact-checking com evidência original: System One × LLMs

Este projeto avalia modelos na **etapa de veredito** do fact-checking. Cada modelo recebe o **claim e a evidência
original do dataset** (sem retrieval) e escolhe um dos **rótulos oficiais do dataset**, com as definições tiradas dos
artigos e guias de anotação. Assim, o que se mede é só a capacidade de julgar a evidência.

Comparamos três famílias de modelos em cinco datasets (AVeriTeC, FEVER, LIAR-PLUS, SciFact e Climate-FEVER):

- **System One**: respondem uma pergunta de múltipla escolha num único passo, sem gerar texto. Jev (API), Laya, Lev,
  Clef, Open-Jev-9B e OpenJev.
- **LLMs abertos** de 4 a 8B: Llama 3.1, Qwen3, Gemma 4, Gemma 3, DeepSeek-R1-Distill e Mistral.
- **LLMs proprietários** da OpenAI: GPT-4o-mini, GPT-5-mini e GPT-6 Luna.

Os resultados alimentam o artigo, no repositório
[jev-fact-checking-paper](https://github.com/lucasfrag/jev-fact-checking-paper).

## Sumário

1. [Resultados](#resultados)
2. [Passo a passo: do zero até o primeiro resultado](#passo-a-passo-do-zero-até-o-primeiro-resultado)
3. [Como rodar cada modelo](#como-rodar-cada-modelo)
4. [Rodar num servidor compartilhado](#rodar-num-servidor-compartilhado)
5. [Opções do `main.py`](#opções-do-mainpy)
6. [Onde fica cada coisa](#onde-fica-cada-coisa)
7. [Tabelas do notebook e do artigo](#tabelas-do-notebook-e-do-artigo)
8. [Documentação detalhada](#documentação-detalhada)

## Resultados

Os resultados completos ficam versionados em [`results/`](results/), sempre sobre o dataset inteiro (13.516 claims
por modelo). As tabelas estão no notebook [`resultados.ipynb`](resultados.ipynb), salvo já executado, então elas
aparecem direto no GitHub.

| Família | Modelos | Situação |
|---|---|---|
| System One | Jev (`jev-1.14.0`), Laya (`laya-multilingual`), Lev, Clef-Flash (9B, 8-bit), Open-Jev-9B (8-bit) | ✅ completos |
| System One | Clef (27B, 8-bit), OpenJev (27B, FP8) | ✅ completos (servidor do laboratório) |
| LLMs abertos (8-bit) | Llama-3.1-8B, Qwen3-8B, Gemma-4-E4B, Gemma-3-4B, DeepSeek-R1-Distill-Llama-8B, Mistral-7B-v0.3 | ✅ completos |
| LLMs proprietários | GPT-6 Luna, GPT-5-mini, GPT-4o-mini | ✅ completos |

## Passo a passo: do zero até o primeiro resultado

**Tudo fica dentro da pasta do projeto**: o Miniconda, os ambientes Python, os pesos dos modelos e os caches. Nada vai
para o seu home. No fim, apagar a pasta apaga tudo.

### Requisitos

- **Linux ou WSL2** com `git` e `curl`.
- **GPU NVIDIA** com o driver instalado (o comando `nvidia-smi` deve funcionar). Memória necessária por modelo
  [na tabela abaixo](#como-rodar-cada-modelo): 16 GB bastam para os modelos de até 9B; os de 27B precisam de 48 GB.
- **Espaço em disco**: ~8 GB para o ambiente, mais os pesos dos modelos que for rodar.
- Para os modelos por API: uma chave do TypeSafe (Jev) e/ou da OpenAI (GPT).

### 1. Baixar o projeto

O repositório é privado. O GitHub não aceita a senha da conta no `git`: em `Password`, cole um **token**.

<details>
<summary>Como criar o token</summary>

1. No GitHub: **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. **Expiration**: o tempo que for usar (ex.: 30 dias).
3. **Repository access**: *Only select repositories* → `lucasfrag/jev-fact-checking`.
4. **Permissions**: em **Contents**, escolha *Read and write* (o "write" é para enviar os resultados). Se a tela tiver
   um botão *+ Add permissions*, é por ele que se adiciona o **Contents**.
5. Gere e copie o token (`github_pat_...`); ele só aparece uma vez.

Alternativa: um token *classic* só com o escopo `repo` (vale para todos os seus repositórios; dê validade curta).
</details>

```bash
git -c credential.helper='cache --timeout=43200' clone https://github.com/lucasfrag/jev-fact-checking.git && cd jev-fact-checking
```

Para o `git push` não pedir o token de novo nas próximas 12 h (só na memória, nada gravado em disco):

```bash
git config credential.helper 'cache --timeout=43200'
```

Seu nome e e-mail nos commits deste repositório:

```bash
git config user.name "Seu Nome" && git config user.email "voce@exemplo.com"
```

> Evite pôr o token na URL ou usar `credential.helper store`: os dois gravam o token em texto puro.

### 2. Escolher a GPU

Veja as placas e a **CUDA Version** do driver (no canto de cima, à direita):

```bash
nvidia-smi
```

Se a máquina tiver mais de uma GPU, escolha a sua. Os scripts se recusam a rodar sem isso, para não ocupar a GPU de
outra pessoa. **Repita em cada sessão de terminal nova** (o número é o da sua placa no `nvidia-smi`):

```bash
export CUDA_VISIBLE_DEVICES=4
```

### 3. Instalar

O `setup.sh` instala o Miniconda e o ambiente `envs/jev` (Python 3.12, PyTorch e dependências), baixa os datasets e
confere que são idênticos aos usados nos experimentos. Leva alguns minutos. Escolha o `TORCH_CUDA` pela CUDA Version
do passo 2:

| CUDA Version no `nvidia-smi` | `TORCH_CUDA` |
|---|---|
| 13.0 ou mais | `cu130` (padrão) |
| 12.8 ou 12.9 | `cu128` |
| 12.6 ou 12.7 | `cu126` |

```bash
TORCH_CUDA=cu130 bash scripts/setup.sh
```

Para o OpenJev (27B), acrescente `openjev` no fim: `TORCH_CUDA=cu130 bash scripts/setup.sh openjev`. Isso cria também
o ambiente do vLLM. Rodar o `setup.sh` de novo pula o que já está pronto.

No fim ele deve mostrar `dados idênticos (md5 OK)` e a sua GPU, com `bf16=True`.

### 4. Testar

O modelo `mock` responde rótulos aleatórios e não usa GPU. Serve para conferir que tudo funciona:

```bash
bash scripts/run.sh --model mock --datasets scifact --limit 20
```

Deve terminar com uma tabela "Resumo" (a acurácia não importa: os rótulos são aleatórios).

### 5. Rodar um modelo

Um teste curto com um modelo de verdade (20 claims do SciFact; na 1ª vez baixa ~19 GB de pesos):

```bash
LIMIT=20 DATASETS=scifact bash scripts/run_open_jev_9b.sh
```

Se terminar com `=== CONCLUÍDO`, rode o modelo em todos os datasets. Com `nohup ... &`, a execução continua mesmo se
você fechar o terminal ou cair a conexão SSH:

```bash
nohup bash scripts/run_open_jev_9b.sh > /dev/null 2>&1 &
```

Para conferir se está rodando: `pgrep -af "scripts/run_|main.py"`. Rode o comando **uma vez só**: duas cópias ao mesmo
tempo disputam a GPU e falham.

Acompanhe pelo log (`Ctrl+C` só para de mostrar; a execução continua):

```bash
tail -f logs/open-jev.log
```

Se cair no meio, **rode o mesmo comando de novo**: ele retoma do último ponto salvo. Os comandos de cada modelo estão
na [próxima seção](#como-rodar-cada-modelo).

### 6. Ver os resultados

Cada execução grava em `results/<modelo>/<dataset>/<split>/`:

- `predictions.jsonl`: uma linha por claim, com o rótulo correto, o previsto e a resposta do modelo;
- `metrics.json`: acurácia, macro-F1, F1 por classe, matriz de confusão e uso de tokens;
- `prompt_example.txt`: um exemplo do prompt usado.

O `results/summary.csv` ganha uma linha por execução. Testes com `--limit` vão para pastas `_n<N>` (ex.: `dev_n20`) e
não entram no git.

### 7. Enviar os resultados e liberar o disco

Versione a pasta do modelo e o `summary.csv` (troque `open-jev-9b-8bit` pela pasta do seu modelo):

```bash
git add results/open-jev-9b-8bit results/summary.csv && git commit -m "Resultados do Open-Jev-9B" && git pull --rebase && git push
```

Quando terminar tudo, confira que nada seu está rodando (a resposta deve vir vazia) e apague a pasta:

```bash
pgrep -af "main.py|vllm"
```

```bash
cd .. && rm -rf jev-fact-checking
```

Se criou um token só para isso, revogue-o no GitHub.

## Como rodar cada modelo

Todos os comandos rodam de dentro da pasta do projeto. Os scripts `run_*.sh` têm retomada, novas tentativas e log em
`logs/`; aceitam `LIMIT=20 DATASETS=scifact` na frente para um teste curto. Para rodar em segundo plano, use
`nohup <comando> > /dev/null 2>&1 &`, como no passo 5.

| Modelo | Comando | GPU | Pesos | Tempo (5 datasets) |
|---|---|---|---|---|
| Clef-Flash (9B) | `bash scripts/run_clef.sh` | ~11 GB | 19 GB | ~1 h¹ |
| Clef (27B) | `MODEL=clef bash scripts/run_clef.sh` | ~31 GB (48 GB, Ampere+) | 55 GB | ~2 h² |
| Open-Jev-9B | `bash scripts/run_open_jev_9b.sh` | ~8,4 GB | 19 GB | ~2 h¹ |
| OpenJev (27B) | `bash scripts/run_openjev_27b.sh` | 90% de uma GPU de 48 GB, Ampere+ | 29 GB | ~1,5 h² |
| LLMs abertos | `bash scripts/run.sh --model qwen3-8b --quantization 8bit` | ~10 GB | ~16 GB | várias horas |
| Jev (API) | `bash scripts/run.sh --model jev` | — | — | — |
| GPT (API) | `bash scripts/run.sh --model gpt-5-mini` | — | — | — |

¹ medido numa RTX 5060 Ti de 16 GB. ² medido na GPU de 48 GB do servidor do laboratório.

- **Logs**: `logs/clef.log` e `logs/<modelo>.log` (Clef), `logs/open-jev.log` (Open-Jev-9B), `logs/openjev.log` mais
  `logs/openjev-vllm.log` e `logs/openjev-helper.log` (OpenJev).
- **OpenJev** precisa do `setup.sh openjev` ([passo 3](#3-instalar)). Ele sobe um servidor vLLM e o helper oficial em
  portas livres e os derruba no fim. Rode-o sozinho na GPU: o vLLM reserva 90% da memória.
- **LLMs abertos**: troque `qwen3-8b` por `llama3.1-8b`, `gemma4-e4b`, `gemma3-4b`, `deepseek-r1-8b` ou `mistral-7b`.
  Os experimentos usam `--quantization 8bit`. Llama, Gemma e Mistral exigem aceitar a licença na página do modelo no
  Hugging Face e fazer login uma vez (o token fica em `hf-cache/`, dentro do projeto):

    ```bash
    HF_HOME=hf-cache envs/jev/bin/hf auth login
    ```

- **Modelos por API**: exporte a chave antes (`export TYPESAFE_API_KEY=...` para o Jev, `export OPENAI_API_KEY=...`
  para os GPT). As APIs cobram por token: teste com `--limit 20` antes. Os outros GPT: `chatgpt` (GPT-6 Luna),
  `gpt-4o-mini`, `gpt-5-nano`, `chatgpt-terra`.
- **Laya, Lev e decider-2b** precisam de pacotes que o `setup.sh` não instala; ver [docs/modelos.md](docs/modelos.md).

Lista completa de modelos e datasets:

```bash
bash scripts/run.sh --list
```

## Rodar num servidor compartilhado

Resumo do que o projeto já faz por você e do que fica a seu cargo:

- ✅ **Disco**: tudo fica dentro da pasta (inclusive Miniconda, pesos e caches). Clone dentro do HD que você vai usar.
  Para pôr só os pesos em outro disco: `export JEV_HF_HOME=/outro/disco/hf-cache`.
- ✅ **Portas**: o OpenJev usa portas livres escolhidas na hora, para não falar com o servidor de outra pessoa (para
  fixar: `VLLM_PORT` e `HELPER_PORT`).
- ✅ **Pacotes**: o Python do projeto ignora pacotes do seu `~/.local` (`PYTHONNOUSERSITE=1`).
- ⚠️ **GPU**: defina `CUDA_VISIBLE_DEVICES` em toda sessão nova ([passo 2](#2-escolher-a-gpu)). Os scripts não
  rodam sem ela quando há mais de uma GPU. O `python main.py` direto não confere isso: prefira `scripts/run.sh`.
- ⚠️ **Uma coisa por vez na GPU**: os modelos de 27B não cabem juntos numa placa de 48 GB.
- ⚠️ **Fim do trabalho**: envie os resultados, confira que nada está rodando e apague a pasta
  ([passo 7](#7-enviar-os-resultados-e-liberar-o-disco)).

## Opções do `main.py`

O `scripts/run.sh` repassa todas as opções para o `main.py`, já com o ambiente do projeto.

| Opção | O que faz |
|---|---|
| `--model <tag>` | modelo (lista com `--list`) |
| `--datasets <nomes>` | `averitec`, `fever`, `liar`, `scifact`, `climatefever` (padrão: todos) |
| `--limit N` | amostra aleatória fixa de N claims (`--seed`); todos os modelos veem os mesmos |
| `--quantization 8bit\|4bit` | modelos locais quantizados; os resultados vão para `results/<modelo>-8bit/` |
| `--batch-size N` | claims por lote na GPU (LLMs abertos) |
| `--output-format label_only` | pede só o rótulo (o padrão pede justificativa + `Verdict:`) |
| `--no-metadata` | tira speaker, data e contexto do prompt (AVeriTeC e LIAR) |
| `--split <nome>` | mesmo split para todos os datasets (padrão: o de cada um) |
| `--overwrite` | ignora as predições salvas e recomeça |
| `--show-prompt` | mostra um prompt (ou a requisição do Jev) e sai |

Exemplos:

```bash
bash scripts/run.sh --show-prompt --datasets liar
```

```bash
bash scripts/run.sh --model llama3.1-8b --quantization 8bit --datasets averitec scifact --limit 50
```

## Onde fica cada coisa

```
jev-fact-checking/
├── main.py                 configuração dos modelos (MODELS) e ponto de entrada
├── download_data.py        baixa e normaliza os datasets
├── core/
│   ├── benchmark.py        classe base dos datasets e montagem do prompt
│   ├── models.py           backends: hf, openai, jev, laya, lev, decider, clef, open-jev, mock
│   ├── parsing.py          extrai o rótulo da resposta
│   ├── metrics.py          acurácia, macro-F1, F1 por classe, matriz de confusão
│   └── runner.py           loop de avaliação com retomada
├── benchmarks/<dataset>/   um módulo por dataset (rótulos, definições, regras, download)
├── scripts/
│   ├── setup.sh            instala tudo dentro da pasta
│   ├── run.sh              roda o main.py com o ambiente do projeto
│   ├── run_clef.sh, run_open_jev_9b.sh, run_openjev_27b.sh
│   ├── env.sh              caminhos do projeto (usado pelos scripts)
│   └── export_latex.py     gera as tabelas do artigo
├── docs/                   documentação detalhada (modelos e datasets)
├── results/                resultados versionados + summary.csv
└── resultados.ipynb        tabelas de resultados
```

Criadas pelo `setup.sh` e pelas execuções (fora do git):

| Pasta | O que tem |
|---|---|
| `envs/conda` | Miniconda do projeto |
| `envs/jev`, `envs/openjev` | ambientes Python 3.12 (o `openjev` só para o OpenJev) |
| `hf-cache/` | pesos do Hugging Face e o token do `hf auth login` |
| `.cache/` | caches de Triton, CUDA, vLLM e torch.compile |
| `benchmarks/*/data/` | datasets baixados |
| `logs/` | logs dos scripts |

Para rodar algo à mão com o Python do projeto, ponha o ambiente no `PATH` (o Triton precisa do `gcc` dele):

```bash
export PATH="$PWD/envs/jev/bin:$PATH"
```

## Tabelas do notebook e do artigo

- **Notebook**: [`resultados.ipynb`](resultados.ipynb) monta uma tabela por dataset (acurácia, F1 macro e micro, `n`,
  situação e respostas inválidas) e uma visão geral do F1 macro. Calcula tudo a partir dos `predictions.jsonl`, então
  execuções em andamento aparecem como `parcial (feitos/total)`. Amostras com `--limit` ficam de fora
  (`INCLUIR_AMOSTRAS = True` para incluí-las). O Jupyter não vem no `setup.sh`:
  `envs/jev/bin/python -m pip install jupyter`.
- **Artigo**: `scripts/export_latex.py` gera as tabelas LaTeX: uma dos modelos pagos (APIs: Jev e GPT,
  `results_paid.tex`), uma dos abertos (`results_open.tex`) e a dos datasets. Execuções parciais saem com † e o n/N no
  rodapé. As tabelas de F1 por classe continuam disponíveis com `--per-class`. No repositório do artigo (ao lado
  deste, em `../jev-fact-checking-paper`), `make` regenera as tabelas e compila o PDF.

## Documentação detalhada

- [**docs/modelos.md**](docs/modelos.md): como cada modelo recebe a tarefa, configuração, quantização, memória,
  contaminação dos dados de treino e problemas conhecidos.
- [**docs/datasets.md**](docs/datasets.md): os cinco datasets, de onde vêm os rótulos e as definições, decisões sobre
  os dados e como adicionar um dataset.
