# System One Models vs. LLMs for Fact-Checking with Original Evidence

This repository evaluates models on the **verdict step** of fact-checking. Each model receives a claim together with
the **original evidence released with the dataset** (no retrieval of our own) and must choose one of the
**dataset's own labels**, each given with its official definition and annotation rules.

We compare three families of models on five datasets (AVeriTeC, FEVER, LIAR-PLUS, SciFact, and Climate-FEVER):

- **System One models**, which answer a structured choice question in a single forward pass, without generating
  text: Jev (API), Laya, Lev, Clef-Flash, Clef-27B, Open-Jev-9B, and OpenJev-27B.
- **Open LLMs** with 4–8B parameters: Llama-3.1, Qwen3, Gemma-4, Gemma-3, DeepSeek-R1-Distill, and Mistral.
- **Proprietary LLMs** from OpenAI: GPT-4o-mini, GPT-5-mini, and GPT-6 Luna.

## Contents

1. [Requirements](#requirements)
2. [How to run](#how-to-run)
3. [Results](#results)
4. [Datasets](#datasets)
5. [Prompts](#prompts)
6. [Repository structure](#repository-structure)

## Requirements

- **Linux** (or WSL2) with `git` and `curl`. Python and conda are **not** needed: the setup script installs its own
  Miniconda inside the project folder.
- **NVIDIA GPU** with a working driver (`nvidia-smi`): 16 GB for models up to 9B, 48 GB (Ampere or newer) for the
  27B models. See the [table of models](#3-running-experiments).
- **Disk**: about 8 GB for the environment, plus the weights of the models you run (19–55 GB each).
- For the API models: a TypeSafe key (Jev) and/or an OpenAI key (GPT).
- For Llama, Gemma, and Mistral: a Hugging Face account that has accepted the model licenses.

Everything (Miniconda, Python environments, model weights, and caches) stays **inside the project folder**, so it can
run on a shared server and be removed by deleting the folder.

## How to run

### 1) Clone the repository

```bash
git clone https://github.com/lucasfrag/jev-fact-checking.git
cd jev-fact-checking
```

### 2) Configure the environment

On a machine with several GPUs, choose yours first (the scripts refuse to run otherwise). Repeat this in every new
terminal:

```bash
export CUDA_VISIBLE_DEVICES=0
```

Install the environment and download the datasets. Pick `TORCH_CUDA` from the CUDA version shown by `nvidia-smi`:
`cu130` for 13.0 or newer (default), `cu128` for 12.8–12.9, `cu126` for 12.6–12.7.

```bash
TORCH_CUDA=cu130 bash scripts/setup.sh
```

It ends with `dados idênticos (md5 OK)` (the datasets match the ones we used) and the name of your GPU. To run
OpenJev-27B, also create its vLLM environment with `TORCH_CUDA=cu130 bash scripts/setup.sh openjev`.

If you will run API or gated models, set the keys and log in to Hugging Face:

```bash
export TYPESAFE_API_KEY=...   # Jev
export OPENAI_API_KEY=...     # GPT models
HF_HOME=hf-cache envs/jev/bin/hf auth login
```

Check that everything works with the `mock` model (random labels, no GPU):

```bash
bash scripts/run.sh --model mock --datasets scifact --limit 20
```

### 3) Running experiments

Each command runs one model on the five datasets:

| Model | Command | GPU memory | Time |
|---|---|---|---|
| Clef-Flash (9B, 8-bit) | `bash scripts/run_clef.sh` | ~11 GB | ~1 h |
| Clef-27B (8-bit) | `MODEL=clef bash scripts/run_clef.sh` | ~31 GB | ~2 h |
| Open-Jev-9B (8-bit) | `bash scripts/run_open_jev_9b.sh` | ~9 GB | ~2 h |
| OpenJev-27B (FP8, vLLM) | `bash scripts/run_openjev_27b.sh` | 90% of a 48 GB GPU | ~1.5 h |
| Open LLMs (8-bit) | `bash scripts/run.sh --model qwen3-8b --quantization 8bit` | ~10 GB | several hours |
| Jev (API) | `bash scripts/run.sh --model jev` | – | – |
| GPT (API) | `bash scripts/run.sh --model gpt-5-mini` | – | – |

- **Other models:** replace `qwen3-8b` with `llama3.1-8b`, `gemma4-e4b`, `gemma3-4b`, `deepseek-r1-8b`, or
  `mistral-7b`, and `gpt-5-mini` with `gpt-4o-mini` or `chatgpt` (GPT-6 Luna). `bash scripts/run.sh --list` shows all
  models. Laya and Lev need extra packages; see [docs/modelos.md](docs/modelos.md).
- **Quick test:** prefix any command with `LIMIT=20 DATASETS=scifact`.
- **Long runs:** run in the background with `nohup <command> > /dev/null 2>&1 &` and follow the log in `logs/`. If a
  run stops, run the same command again: it resumes from the last saved claim.
- **Options:** `scripts/run.sh` passes its arguments to `main.py`, e.g. `--datasets liar scifact`, `--limit N`,
  `--no-metadata`, `--output-format label_only`, `--overwrite` (see `bash scripts/run.sh --help`).

When you are done, delete the project folder to free the disk.

## Results

Each run writes to `results/<model>/<dataset>/<split>/`:

- `predictions.jsonl`: one line per claim with the gold label, the predicted label, and the model's answer;
- `metrics.json`: accuracy, macro-F1, per-class F1, and confusion matrix;
- `prompt_example.txt`: the first prompt of the run.

`results/summary.csv` gets one line per run. The notebook [`resultados.ipynb`](resultados.ipynb) builds all tables from
the predictions (it is saved already executed, so it renders on GitHub).

**Main results:** accuracy / macro-F1 (%) on the full split of each dataset (13,516 claims per model). Best value of
each column in bold.

| Model | AVeriTeC | FEVER | LIAR-PLUS | SciFact | Climate-FEVER |
|---|---:|---:|---:|---:|---:|
| ***System One models*** | | | | | |
| Jev | 80.6 / 63.2 | **84.6** / **84.4** | 48.6 / **48.0** | 83.7 / 83.4 | 58.3 / **55.5** |
| Laya (multilingual) | 13.8 / 14.9 | 41.1 / 38.6 | 17.5 / 15.2 | 25.3 / 18.8 | 27.8 / 21.6 |
| Lev | 76.8 / 61.1 | 81.3 / 80.9 | 40.5 / 40.2 | 83.3 / 83.1 | 57.9 / 53.8 |
| Clef-Flash | 78.4 / 62.7 | 78.8 / 78.1 | 41.0 / 37.5 | 81.0 / 80.3 | 56.4 / 52.0 |
| Clef-27B | 80.6 / **68.7** | 81.0 / 80.3 | 46.0 / 43.8 | 82.0 / 81.0 | **61.4** / 55.0 |
| Open-Jev-9B | 67.6 / 58.2 | 80.4 / 80.2 | 40.1 / 36.9 | 79.0 / 77.3 | 59.4 / 54.0 |
| OpenJev-27B | **85.4** / 67.4 | 82.4 / 81.6 | 49.2 / 46.4 | **85.0** / **84.2** | 58.4 / 49.9 |
| ***Open LLMs (4–8B, 8-bit)*** | | | | | |
| Llama-3.1-8B | 64.0 / 54.8 | 73.5 / 73.1 | 34.6 / 31.6 | 72.0 / 70.2 | 42.4 / 40.9 |
| Qwen3-8B | 75.4 / 59.5 | 79.9 / 79.3 | 35.0 / 33.2 | 75.3 / 73.7 | 55.0 / 51.7 |
| Gemma-4-E4B | 66.2 / 50.1 | 80.5 / 80.2 | 42.8 / 37.6 | 84.7 / 83.3 | 59.2 / 52.1 |
| Gemma-3-4B | 52.4 / 43.3 | 67.1 / 66.0 | 32.4 / 27.4 | 54.3 / 47.4 | 52.0 / 46.5 |
| DeepSeek-R1-8B | 60.4 / 46.8 | 63.1 / 61.4 | 34.4 / 32.8 | 51.0 / 41.8 | 51.3 / 47.9 |
| Mistral-7B | 69.0 / 54.4 | 71.0 / 70.1 | 41.9 / 37.0 | 63.7 / 59.1 | 43.3 / 34.4 |
| ***Proprietary LLMs (API)*** | | | | | |
| GPT-6 Luna | 55.4 / 49.2 | 81.8 / 81.8 | **49.7** / 45.6 | 82.7 / 82.2 | 47.6 / 40.2 |
| GPT-5-mini | 77.2 / 64.3 | 83.2 / 82.9 | 47.8 / 43.2 | 81.3 / 80.9 | 57.3 / 52.6 |
| GPT-4o-mini | 78.0 / 66.2 | 81.5 / 80.9 | 45.5 / 44.2 | 82.3 / 81.5 | 56.2 / 52.9 |

## Datasets

The models receive only the evidence released with each dataset. We evaluate the test split when its labels are
public, and the dev split otherwise (AVeriTeC and SciFact).

| Dataset | Split | Claims | Evidence given to the model | Labels |
|---|---|---:|---|---|
| AVeriTeC | dev | 500 | Question–answer pairs written by the annotators | `Supported`, `Refuted`, `Not Enough Evidence`, `Conflicting Evidence/Cherrypicking` |
| FEVER | test | 9,908 | Wikipedia sentences (gold; retrieved for NOT ENOUGH INFO) | `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO` |
| LIAR-PLUS | test | 1,273 | Justification extracted from the PolitiFact report | `TRUE`, `MOSTLY TRUE`, `HALF TRUE`, `MOSTLY FALSE`, `FALSE`, `PANTS ON FIRE` |
| SciFact | dev | 300 | Abstracts cited by the claim | `SUPPORTS`, `REFUTES`, `NOINFO` |
| Climate-FEVER | test | 1,535 | 5 Wikipedia sentences chosen by the dataset authors | `SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`, `DISPUTED` |

<details>
<summary><b>AVeriTeC</b>: labels and rules</summary>

Source: Annotation guidelines, Appendix J of [Schlichtkrull et al., 2023](https://arxiv.org/abs/2305.13117).

**Task:** Determine the veracity of a real-world claim using the question-answer evidence collected from the web. Assume that everything reported in the evidence is accurate.

| Label | Definition |
|---|---|
| `Supported` | The claim is supported by the arguments and evidence presented. |
| `Refuted` | The claim is contradicted by the arguments and evidence presented. |
| `Not Enough Evidence` | There is not enough evidence to support or refute the claim. The evidence either directly argues that appropriate evidence cannot be found, or leaves some aspect of the claim neither supported nor refuted. |
| `Conflicting Evidence/Cherrypicking` | The claim is misleading due to conflicting evidence/cherry-picking, but not explicitly refuted. This includes cherry-picking, true-but-misleading claims (e.g. the claim "Alice has never lost an election" with evidence showing Alice has only ever run unopposed), as well as cases where conflicting or internally contradictory evidence can be found. Conflicting evidence may also be relevant if a situation has recently changed, and the claim fails to mention this. |

**Annotation rules:**

- Many fact-checking agencies mark claims as refuted (or similar) if supporting evidence does not exist, without giving any refuting evidence. Use Not Enough Evidence for this case.
- In situations where evidence can be found that the claim is unlikely, even if the evidence is not conclusive, Refuted may be used; use your own judgment.

</details>

<details>
<summary><b>FEVER</b>: labels and rules</summary>

Source: Sec. 3.2 and Appendix A of [Thorne et al., 2018](https://arxiv.org/abs/1803.05355).

**Task:** Classify whether the claim is supported or refuted by the evidence sentences extracted from Wikipedia, or whether there is not enough information to make a decision.

| Label | Definition |
|---|---|
| `SUPPORTS` | The evidence directly states information that supports the claim, or information that is synonymous with information in the claim (possibly in conjunction with other evidence sentences). |
| `REFUTES` | The evidence directly states information that refutes the claim: information that is antonymous with the claim, that refutes it through negation or quantification, or that is about a different entity where only one is permitted (e.g. place of birth can only be one place); possibly in conjunction with other evidence sentences. |
| `NOT ENOUGH INFO` | The claim cannot be supported or refuted by the information given (e.g. because it is too general, or too specific). |

**Annotation rules:**

- Apply common-sense reasoning to the evidence, but avoid applying your own world knowledge: base your decision on the information presented in the evidence.
- Ask yourself: if I was given only these sentences, do I have stronger reason to believe the claim is true (SUPPORTS) or stronger reason to believe the claim is false (REFUTES)?
- Differences in verb tense that do not affect the meaning should be ignored.
- If a claim tags something to a time period, treat it as such ("Neil Armstrong was an astronaut in 2013" can be refuted because he was dead at the time).
- A list of films someone was in or jobs a person held is not necessarily exclusive.

</details>

<details>
<summary><b>LIAR-PLUS</b>: labels and rules</summary>

Source: [PolitiFact's Truth-O-Meter](https://www.politifact.com/article/2018/feb/12/principles-truth-o-meter-politifacts-methodology-i/), where the LIAR labels come from.

**Task:** Rate the truthfulness of a statement made by a public figure, using PolitiFact's Truth-O-Meter, based on the evidence from the fact-checking report. The burden of proof is on the speaker.

| Label | Definition |
|---|---|
| `TRUE` | The statement is accurate and there's nothing significant missing. |
| `MOSTLY TRUE` | The statement is accurate but needs clarification or additional information. |
| `HALF TRUE` | The statement is partially accurate but leaves out important details or takes things out of context. |
| `MOSTLY FALSE` | The statement contains an element of truth but ignores critical facts that would give a different impression. |
| `FALSE` | The statement is not accurate. |
| `PANTS ON FIRE` | The statement is not accurate and makes a ridiculous claim. |

</details>

<details>
<summary><b>SciFact</b>: labels and rules</summary>

Source: [Evidence annotation instructions](https://scifact.s3-us-west-2.amazonaws.com/doc/evidence-annotation-instructions.pdf), Sec. 3.2–3.3 ([Wadden et al., 2020](https://arxiv.org/abs/2004.14974)).

**Task:** Verify a scientific claim against the abstract(s) of the scientific article(s) cited for it. Decide whether the abstracts support the claim, refute (contradict) it, or provide no relevant evidence.

| Label | Definition |
|---|---|
| `SUPPORTS` | You have more reason to believe the claim is true after reading the abstract(s): some set of sentences, taken together in the context of the abstract, provides reasonable support that the claim is true. |
| `REFUTES` | You have more reason to believe the claim is false after reading the abstract(s): some set of sentences, taken together in the context of the abstract, contradicts the claim. |
| `NOINFO` | The abstract(s) do not provide any relevant evidence to support or contradict the claim. |

**Annotation rules:**

- If the evidence supports a special case of the claim (or the exact claim), this counts as support ("smoking causes lung cancer in men" supports "smoking causes cancer").
- If the evidence only supports a generalization of the claim or leaves conditions stated in the claim unsatisfied, ask: if the minimally re-written claim were true, would that make me more confident in the original claim? If not, choose NOINFO.
- Withhold scientific skepticism: whether the methodology seems flawed should not affect your conclusion. Take the authors' words at face value.
- Evidence may report new findings from the study or findings from previous work; both count.
- Watch out for double and triple negatives (e.g. "We failed to conclude that aspirin cures headaches"). Acronyms and synonyms (e.g. HIV for human immunodeficiency virus) count as matches.

</details>

<details>
<summary><b>Climate-FEVER</b>: labels and rules</summary>

Source: Label aggregation rule, Appendix D of [Diggelmann et al., 2020](https://arxiv.org/abs/2012.00614).

**Task:** Verify a real-world claim about climate change against the evidence sentences from Wikipedia. First judge each evidence sentence on its own (does it support the claim, refute it, or not give enough information to validate it?), then combine these judgments into the claim label below.

| Label | Definition |
|---|---|
| `SUPPORTS` | At least one evidence sentence supports the claim and all the others do not give enough information (none refutes it). |
| `REFUTES` | At least one evidence sentence refutes the claim and all the others do not give enough information (none supports it). |
| `NOT_ENOUGH_INFO` | None of the evidence sentences supports or refutes the claim: all of them do not give enough information to validate it. |
| `DISPUTED` | There is both supporting and refuting evidence for the claim among the evidence sentences. |

**Annotation rules:**

- Evidence that covers only some facets of the claim does not give enough information to validate it.

</details>

Data decisions (details in [docs/datasets.md](docs/datasets.md)):

- **FEVER:** gold evidence from [`copenlu/fever_gold_evidence`](https://huggingface.co/datasets/copenlu/fever_gold_evidence);
  FEVER has no gold evidence for `NOT ENOUGH INFO`, so those claims come with sentences retrieved by that dataset's
  authors.
- **LIAR-PLUS:** release v1 (the v2 justifications are misaligned with their claims), with sentences that contain
  verdict words removed using the v2 word list. The speaker's credit history is not used, as it leaks the label.
- **AVeriTeC:** the annotators' justification is never shown, as it states the verdict.
- **SciFact:** the evidence is every cited abstract, also for `NOINFO`, so the input format does not reveal the label.

`python download_data.py` downloads and normalizes the data (`scripts/setup.sh` already does it and checks the
files against `benchmarks/data.md5`).

## Prompts

All models receive the same content for a claim; only the format changes:

- **LLMs** receive a system message and a user message with, in this order: the task, the claim (with speaker, date,
  and context when the dataset has them), the evidence, the definition of every label, the annotation rules, and the
  answer format. They answer with a short justification and a line `Verdict: <label>`, which is parsed; an answer
  with no recognizable label counts as an error.
- **System One models** receive a structured *choice* question: the claim, its metadata, and the evidence form the
  `state`; the task and rules are the `instructions`; each label is an option whose criterion is its official
  definition. The prediction is the option with the highest probability.

Example for an AVeriTeC claim (gold label: `Refuted`):

<details>
<summary>Prompt for the LLMs</summary>

```text
[system]
You are an expert fact-checker. You assess the veracity of claims using only the evidence you are given, following the labeling guidelines exactly.

[user]
Task: Determine the veracity of a real-world claim using the question-answer evidence collected from the web. Assume that everything reported in the evidence is accurate.

Claim: US President Trump canceled the Democrats’ HR6666 bill, known as the COVID-19 TRACE Act.
Claim date: 1-9-2020

Evidence (question-answer pairs):
Q1: Is the TRACE Act still active?
A1: Yes. The Bill was introduced on the 1st May 2020 and is active.

Verdict labels:
- Supported: The claim is supported by the arguments and evidence presented.
- Refuted: The claim is contradicted by the arguments and evidence presented.
- Not Enough Evidence: There is not enough evidence to support or refute the claim. The evidence either directly argues that appropriate evidence cannot be found, or leaves some aspect of the claim neither supported nor refuted.
- Conflicting Evidence/Cherrypicking: The claim is misleading due to conflicting evidence/cherry-picking, but not explicitly refuted. This includes cherry-picking, true-but-misleading claims (e.g. the claim "Alice has never lost an election" with evidence showing Alice has only ever run unopposed), as well as cases where conflicting or internally contradictory evidence can be found. Conflicting evidence may also be relevant if a situation has recently changed, and the claim fails to mention this.

Labeling guidelines:
- Many fact-checking agencies mark claims as refuted (or similar) if supporting evidence does not exist, without giving any refuting evidence. Use Not Enough Evidence for this case.
- In situations where evidence can be found that the claim is unlikely, even if the evidence is not conclusive, Refuted may be used; use your own judgment.

Respond in exactly this format:
Justification: <a brief explanation grounded in the evidence>
Verdict: <one of: Supported | Refuted | Not Enough Evidence | Conflicting Evidence/Cherrypicking>
```

</details>

<details>
<summary>Request for the System One models</summary>

```json
{
  "state": {
    "claim": "US President Trump canceled the Democrats’ HR6666 bill, known as the COVID-19 TRACE Act.",
    "claim_date": "1-9-2020",
    "evidence": "Q1: Is the TRACE Act still active?\nA1: Yes. The Bill was introduced on the 1st May 2020 and is active."
  },
  "questions": {
    "verdict": {
      "type": "choice",
      "instructions": {
        "task": "Determine the veracity of a real-world claim using the question-answer evidence collected from the web. Assume that everything reported in the evidence is accurate.",
        "question": "What is the verdict for `claim`, based only on `evidence`?",
        "guidelines": [
          "Many fact-checking agencies mark claims as refuted (or similar) if supporting evidence does not exist, without giving any refuting evidence. Use Not Enough Evidence for this case.",
          "In situations where evidence can be found that the claim is unlikely, even if the evidence is not conclusive, Refuted may be used; use your own judgment.",
          "Use only the information in `evidence` (and the claim's own details), not outside knowledge."
        ]
      },
      "criteria": {
        "Supported": "The claim is supported by the arguments and evidence presented.",
        "Refuted": "The claim is contradicted by the arguments and evidence presented.",
        "Not Enough Evidence": "There is not enough evidence to support or refute the claim. The evidence either directly argues that appropriate evidence cannot be found, or leaves some aspect of the claim neither supported nor refuted.",
        "Conflicting Evidence/Cherrypicking": "The claim is misleading due to conflicting evidence/cherry-picking, but not explicitly refuted. This includes cherry-picking, true-but-misleading claims (e.g. the claim \"Alice has never lost an election\" with evidence showing Alice has only ever run unopposed), as well as cases where conflicting or internally contradictory evidence can be found. Conflicting evidence may also be relevant if a situation has recently changed, and the claim fails to mention this."
      }
    }
  }
}
```

</details>

To print the prompt of any dataset, or the request sent to a System One model:

```bash
bash scripts/run.sh --show-prompt --datasets liar
bash scripts/run.sh --show-prompt --datasets liar --model jev
```

The task, labels, and rules of each dataset are defined in `benchmarks/<dataset>/benchmark.py`; the prompt is built in
`core/benchmark.py`.

## Repository structure

```
main.py              entry point and model configuration
download_data.py     downloads and normalizes the datasets
core/                prompt building, model backends, answer parsing, metrics, evaluation loop
benchmarks/          one module per dataset: labels, definitions, rules, download
scripts/             setup.sh, run.sh, run_<model>.sh, export_latex.py (paper tables)
results/             predictions and metrics of every run, summary.csv
resultados.ipynb     results tables
docs/                more details on models and datasets (in Portuguese)
```
