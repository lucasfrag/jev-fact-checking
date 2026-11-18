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
  models.py             # backends: hf (transformers), openai (ChatGPT via API) e mock
  parsing.py            # extrai o rótulo da resposta (Verdict: X; remove <think>)
  metrics.py            # acurácia, macro-F1, P/R/F1 por classe, matriz de confusão
  runner.py             # loop de avaliação, retomável, grava resultados
benchmarks/
  averitec/  benchmark.py  data/{train,dev}.jsonl        data/raw/ (gerados pelo download_data.py)
  fever/     benchmark.py  data/{dev,test}.jsonl
  liar/      benchmark.py  data/{train,dev,test}.jsonl
  scifact/   benchmark.py  data/{train,dev}.jsonl
  vitaminc/  benchmark.py  data/{dev,test}.jsonl
  climatefever/ benchmark.py data/test.jsonl
results/<modelo>/<dataset>/<split>[_n<N>]/  predictions.jsonl, metrics.json, prompt_example.txt
results/summary.csv     # uma linha por execução
```

## Uso (no servidor)

Os dados não ficam no repositório: alguns datasets não permitem redistribuição, e seriam ~200 MB.
O `download_data.py` baixa as fontes originais e gera exatamente os mesmos arquivos em `benchmarks/*/data/`.

```bash
git clone https://github.com/lucasfrag/jev-fact-checking.git && cd jev-fact-checking
```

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

- Configuração padrão no topo de `main.py`: `MODEL`, `DATASETS`, `SPLITS`, `LIMIT`, `OUTPUT_FORMAT`...
- `--limit N` usa uma amostra aleatória fixa (`--seed`). Todos os modelos veem os mesmos claims.
- **Retomável**: se cair, rode o mesmo comando de novo. O que já tem saída é reaproveitado e o que
  falhou é refeito. `--overwrite` recomeça do zero.
- `--output-format label_only` pede só o rótulo. O padrão (`justification`) pede
  `Justification: ...` + `Verdict: <rótulo>`.
- `--no-metadata` tira speaker/data/contexto do prompt (AVeriTeC e LIAR).

### Modelos (`MODELS` em `main.py`)

Modelos do HF de ~8B rodando direto com `transformers` (`core/models.py`, `HFBackend`): bf16,
`device_map="auto"`, geração em lote (`batch_size=8`), gulosa (`temperature=0`), `max_tokens=512`.
Todos sem modo raciocínio (veredito direto).

| tag | checkpoint | observação |
|---|---|---|
| `jev` | **TODO** | colocar o id do HF ou o caminho do checkpoint |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `enable_thinking=False` |
| `gemma4-e4b` | `google/gemma-4-E4B-it` | ~8B de parâmetros totais (4B efetivos) |
| `deepseek-r1-8b` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | o mesmo do mestrado |
| `chatgpt` | `gpt-6-luna` (API da OpenAI) | `reasoning_effort="none"`; ver abaixo |
| `mock` | — | rótulos aleatórios, para testar o pipeline |

- **Memória**: um 8B em bf16 ocupa ~16 GB + o KV cache do lote. Se der OOM, o backend reduz o
  `batch_size` sozinho. Também dá para fixar um `batch_size` menor ou usar `quantization="8bit"`/`"4bit"`
  (precisa de `bitsandbytes`) na entrada do modelo em `MODELS`. Com GPU grande, aumente o `batch_size`.
- **ChatGPT (API)**: exporte a chave antes de rodar (`export OPENAI_API_KEY=...`). A chave nunca vai
  para o código. Requisições em paralelo (`concurrency=8`), com novas tentativas em rate limit, timeout
  ou erro 5xx.
  - Os modelos atuais da OpenAI são de raciocínio. `reasoning_effort="none"` desliga o raciocínio, como
    nos modelos locais. Isso só existe no `gpt-6-luna` (o mais barato) e no `gpt-6.1-terra`.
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

## Datasets

| dataset | split avaliado | n | rótulos | evidência original |
|---|---|---|---|---|
| AVeriTeC | dev (o teste não tem rótulos públicos) | 500 | Supported, Refuted, Not Enough Evidence, Conflicting Evidence/Cherrypicking | pares pergunta-resposta dos anotadores |
| FEVER | test (= paper_test) | 9.908 | SUPPORTS, REFUTES, NOT ENOUGH INFO | sentenças da Wikipédia |
| LIAR (LIAR-PLUS) | test | 1.273 | TRUE, MOSTLY TRUE, HALF TRUE, MOSTLY FALSE, FALSE, PANTS ON FIRE | justificativa extraída do relatório do PolitiFact |
| SciFact | dev (o teste não tem rótulos públicos) | 300 | SUPPORTS, REFUTES, NOINFO | abstracts citados pelo claim |
| VitaminC | test | 55.197 pares | SUPPORTS, REFUTES, NOT ENOUGH INFO | 1 sentença da Wikipédia (revisão real ou sintética) |
| Climate-FEVER | test (split único) | 1.535 | SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED | 5 sentenças da Wikipédia |

O VitaminC é grande: com geração direta no `transformers`, o test inteiro leva várias horas por modelo. Para uma amostra, use
`--limit` (ex.: `python main.py --datasets vitaminc --limit 5000`).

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
- **VitaminC**: Seções 3.2 e 4 de Schuster et al., 2021 ([arXiv:2103.08541](https://arxiv.org/abs/2103.08541)):
  a evidência "supports c (SUP), refute[s] it (REF), or [does] not contain enough information (NEI)",
  e *"when an explicit contradiction was not possible, a NEI relation was used"*. Também entra a regra
  central do dataset: o veredito segue a evidência dada, mesmo que ela contrarie o conhecimento do
  modelo, porque as revisões sintéticas podem ser contrafactuais.
- **Climate-FEVER**: Apêndice D de Diggelmann et al., 2020 ([arXiv:2012.00614](https://arxiv.org/abs/2012.00614)).
  O rótulo do claim é definido a partir dos vereditos de cada sentença: SUPPORTS = alguma apoia e as
  outras são NEI; REFUTES = alguma refuta e as outras são NEI; NOT_ENOUGH_INFO = todas NEI;
  DISPUTED = há apoio e refutação. Conferimos: essa regra reproduz o rótulo gold em 1.535/1.535 claims.

### Decisões e ressalvas (importante para o artigo)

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
- **VitaminC**: cada linha é um par claim-evidência (o mesmo claim aparece com versões diferentes da
  sentença). O `metrics.json` traz as métricas separadas por revisão real e sintética.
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
