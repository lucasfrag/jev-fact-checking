# Datasets

[← voltar ao README](../README.md)

Cada modelo recebe o **claim e a evidência original do dataset**: nada de retrieval nosso. O prompt de cada dataset
traz a tarefa, os **rótulos oficiais com as definições** tiradas do artigo ou do guia de anotação e as regras do guia.
Para ver o prompt exato de um dataset:

```bash
bash scripts/run.sh --show-prompt --datasets liar
```

## Os cinco datasets

| Dataset | Split avaliado | Claims | Rótulos | Evidência original |
|---|---|---:|---|---|
| AVeriTeC | dev (o teste não tem rótulos públicos) | 500 | Supported, Refuted, Not Enough Evidence, Conflicting Evidence/Cherrypicking | pares pergunta-resposta dos anotadores |
| FEVER | test (= paper_test) | 9.908 | SUPPORTS, REFUTES, NOT ENOUGH INFO | sentenças da Wikipédia |
| LIAR (LIAR-PLUS) | test | 1.273 | TRUE, MOSTLY TRUE, HALF TRUE, MOSTLY FALSE, FALSE, PANTS ON FIRE | justificativa extraída do relatório do PolitiFact |
| SciFact | dev (o teste não tem rótulos públicos) | 300 | SUPPORTS, REFUTES, NOINFO | abstracts citados pelo claim |
| Climate-FEVER | test (split único) | 1.535 | SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED | 5 sentenças da Wikipédia |

**Total: 13.516 claims** por modelo.

## Download

Os dados não ficam no repositório, porque alguns datasets não permitem redistribuição (somam ~85 MB). O
`download_data.py` baixa as fontes originais e gera sempre os mesmos arquivos em `benchmarks/<nome>/data/`. O
`scripts/setup.sh` já faz isso e confere o resultado com `benchmarks/data.md5`. À mão:

```bash
envs/jev/bin/python download_data.py && md5sum -c benchmarks/data.md5
```

Todas as linhas devem dar `OK`. Para baixar só um dataset: `envs/jev/bin/python download_data.py scifact`.

## De onde vêm os rótulos e as definições

- **AVeriTeC**: guia de anotação, Apêndice J.3.4 do artigo (Schlichtkrull et al., 2023,
  [arXiv:2305.13117](https://arxiv.org/abs/2305.13117)). Ex.: *"Supported: The claim is supported by the arguments
  and evidence presented."* As notas sobre NEE e Refuted do mesmo guia entram como regras. Os nomes dos rótulos são os
  do `eval.py` oficial.
- **FEVER**: Seção 3.2 e Apêndices A.7/A.8 (guia da tarefa de rotulagem) de Thorne et al., 2018
  ([arXiv:1803.05355](https://arxiv.org/abs/1803.05355)): o que conta como support/refute, a definição de NEI e regras
  como *"avoid applying your own world-knowledge"*.
- **LIAR**: definições **literais** do Truth-O-Meter do
  [PolitiFact](https://www.politifact.com/article/2018/feb/12/principles-truth-o-meter-politifacts-methodology-i/),
  a fonte dos rótulos do LIAR. `barely-true` no arquivo = *Mostly False* (nome antigo). O `metrics.json` também traz o
  LIAR binário (true/mostly-true/half-true contra o resto).
- **SciFact**: [guia de anotação de evidência](https://scifact.s3-us-west-2.amazonaws.com/doc/evidence-annotation-instructions.pdf),
  Seções 3.2 (direção: Supports/Contradicts) e 3.3 (suporte total/parcial, "withhold scientific skepticism"). Os
  nomes dos rótulos são os do artigo (Wadden et al., 2020, [arXiv:2004.14974](https://arxiv.org/abs/2004.14974)).
- **Climate-FEVER**: Apêndice D de Diggelmann et al., 2020 ([arXiv:2012.00614](https://arxiv.org/abs/2012.00614)).
  O rótulo do claim vem dos vereditos de cada sentença: SUPPORTS = alguma apoia e as outras são NEI; REFUTES = alguma
  refuta e as outras são NEI; NOT_ENOUGH_INFO = todas NEI; DISPUTED = há apoio e refutação. Conferimos: essa regra
  reproduz o rótulo gold em 1.535 de 1.535 claims.

## Decisões sobre os dados (importante para o artigo)

- **FEVER / NOT ENOUGH INFO**: o FEVER não tem evidência gold para NEI. Usamos
  [`copenlu/fever_gold_evidence`](https://huggingface.co/datasets/copenlu/fever_gold_evidence), que resolve o texto das
  sentenças gold. Para os claims NEI, as sentenças foram obtidas por retrieval **pelos autores desse dataset**. Nós
  não fazemos retrieval nenhum, mas essa evidência de NEI não é "gold". O campo `meta.evidence_source` marca isso. As
  linhas por conjunto de evidência foram agrupadas por claim.
- **LIAR-PLUS v1, e não v2**: os arquivos atuais do repositório (`*2.tsv`, v2) têm justificativas **desalinhadas** dos
  claims ([issue #4](https://github.com/Tariq60/LIAR-PLUS/issues/4)). Medimos pelo sobrenome do speaker presente na
  justificativa: v1 ≈ 72–74% em todos os splits, contra v2 = 10% no train e 42% no test. Usamos a v1 (commit
  `42d9791`, indicado no próprio README do repositório). Sobre ela reaplicamos a lista de palavras proibidas da v2
  (`forbidden_words.txt`), que remove ~6% das frases que poderiam vazar o veredito; isso se desliga com
  `FILTER_VERDICT_WORDS` em `benchmarks/liar/benchmark.py`. Claims sem justificativa ficam de fora (10 no test). As
  colunas de histórico do speaker não são usadas, porque vazam o rótulo.
- **AVeriTeC**: a evidência são as perguntas e respostas dos anotadores. O campo `justification` fica em `meta`, mas
  **nunca** vai para o prompt, porque descreve o veredito.
- **SciFact**: a evidência são todos os abstracts citados pelo claim, também para NOINFO. Assim o formato da entrada
  não denuncia o rótulo (por isso não usamos só as frases-rationale).
- **Climate-FEVER**: as 5 sentenças foram escolhidas pelo sistema de retrieval **dos autores** e depois anotadas.
  Usamos exatamente esse conjunto, sem retrieval nosso. Os rótulos por sentença ficam em `meta`, fora do prompt.
- **Metadados**: AVeriTeC e LIAR trazem speaker, data e contexto no prompt; `--no-metadata` tira isso.
- Resposta sem rótulo reconhecível conta como erro (`invalid` no `metrics.json`).

## Adicionar um dataset

1. Crie `benchmarks/<nome>/benchmark.py` com uma subclasse de `core.benchmark.Benchmark` definindo `task`, `labels`
   (com as definições oficiais), `guidelines`, `splits`, `download()` e `format_evidence()`. Use os existentes como
   modelo.
2. Crie `benchmarks/<nome>/__init__.py` e registre a classe em `benchmarks/__init__.py`.
3. Baixe e confira o prompt:

    ```bash
    envs/jev/bin/python download_data.py <nome> && bash scripts/run.sh --show-prompt --datasets <nome>
    ```

4. Atualize o `benchmarks/data.md5` (`md5sum benchmarks/*/data/*.jsonl > benchmarks/data.md5`).
