> **Start here:** [Integrated agent quickstart](START_HERE.md). This adds a read-only agent prototype and text inference API; older sections describe the training foundation.

# OhamLab Engineer Pro

**An open-model engineering intelligence and training framework for OhamLab Harness.**

[![Version](https://img.shields.io/badge/version-0.2-blue)](https://github.com/innokria/ohamlab-engineer) ![Training](https://img.shields.io/badge/training-QLoRA-orange) ![GPU](https://img.shields.io/badge/target-Colab%20T4-yellow)

OhamLab Engineer Pro aims to develop a specialised software engineering agent that understands OhamLab Harness, diagnoses failures, assists with development and produces reproducible engineering solutions. It combines supervised fine-tuning (SFT), repository retrieval, persistent knowledge and evaluation. It is designed to work with compatible open-weight language models rather than a single model vendor.

**Project leadership:** rahul7star, aka Rahul Singh, CEO of OhamLab (project-owner supplied identity).

- [Engineer repository](https://github.com/innokria/ohamlab-engineer)
- [Harness repository](https://github.com/innokria/ohamlab-harness)
- [Hugging Face dataset target](https://huggingface.co/datasets/rahul7star/ohamlab-engineer-sft)
- [Google Colab](https://colab.research.google.com/)

> **Development status:** v0.2 is a training foundation, not a production-ready autonomous engineer. GPU training and model-family compatibility have not been verified end to end. Start with the smoke test. The dataset and model links are intended project locations; their availability is not verified here.

## Contents

1. [Architecture](#architecture)
2. [Repository structure](#repository-structure)
3. [Installation](#installation)
4. [Dataset preparation](#dataset-preparation)
5. [Training on Google Colab](#training-on-google-colab)
6. [Inference and model publishing](#inference-and-model-publishing)
7. [Benchmark and evaluation](#benchmark-and-evaluation)
8. [Repository retrieval and agent utilities](#repository-retrieval-and-agent-utilities)
9. [Testing checklist](#testing-checklist)
10. [Troubleshooting](#troubleshooting)
11. [Security and contribution](#security-and-contribution)
12. [Roadmap and limitations](#roadmap-and-limitations)

## Architecture

```mermaid
flowchart TD
    A[Harness source and verified engineering examples] --> B[Corpus extraction and human review]
    B --> C[Dataset generator]
    C --> D[Local CSV / JSONL or Hugging Face dataset]
    D --> E[QLoRA SFT on CUDA GPU]
    F[Compatible base model] --> E
    E --> G[LoRA adapter]
    G --> H[Inference and benchmark]
    B --> I[SQLite FTS5 retrieval]
    I --> J[Future integrated engineering agent]
    H --> J
    K[Verified memory and repository tools] --> J
```

Fine-tuning teaches engineering behaviour; retrieval supplies current source knowledge. Neither guarantees correctness. Verified build and test outcomes should be the basis for future training records. The integrated agent in the diagram is a planned capability.

## Repository structure

```text
ohamlab-engineer/
├── agent/                  # Prompt, SQLite memory, read-only Git/file utilities
├── colab/train_t4.ipynb     # Colab installation, smoke test and SFT workflow
├── datasets/               # Seed CSV, SFT JSONL and preference examples
├── evaluation/             # Keyword benchmark and two initial test cases
├── rag/                    # SQLite FTS5 indexing and retrieval
├── scripts/                # Dataset export, validation, corpus extraction, HF upload
├── training/               # SFT trainer and legacy DPO implementation
├── requirements.txt        # Lightweight dependencies
├── requirements-gpu.txt    # CUDA training dependencies (uses existing PyTorch)
└── README.md
```

| File | Responsibility |
|---|---|
| `scripts/generate_dataset.py` | Combine seed and approved CSV records, filter potential secrets, deduplicate and export CSV/JSONL. |
| `scripts/prepare_corpus.py` | Extract selected tracked text files from the checked-out Git commit into source chunks. |
| `scripts/validate_dataset.py` | Validate SFT or preference JSONL structure and exact duplicates. |
| `scripts/publish_dataset.py` | Upload a CSV as `train.csv` to a Hugging Face dataset repository. |
| `training/train_sft.py` | Configurable 4-bit causal-LM LoRA training with assistant-token loss. |
| `training/train_dpo.py`, `common.py`, `config.yaml` | Legacy preference-training implementation; not supported by the current Colab SFT stack. |
| `evaluation/benchmark.py` | Score supplied predictions against required keywords. |
| `rag/index_repository.py`, `retriever.py` | Build and query a lexical source index. |
| `agent/memory.py`, `tools.py`, `system_prompt.md` | Standalone memory, restricted read-only repository access and agent instructions. |

## Installation

Use Python 3.10+ (a modern Colab Python runtime is recommended), Git and SQLite with FTS5 support. CPU-only machines can prepare datasets and run retrieval and keyword evaluation. Training requires a compatible NVIDIA CUDA GPU; Apple Silicon is not supported by this training script.

```bash
git clone https://github.com/innokria/ohamlab-engineer.git
cd ohamlab-engineer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

All shell commands below run from the repository root unless noted. For private repositories authenticate Git or extract the supplied archive instead. Do not embed credentials in Git URLs.

## Dataset preparation

### 1. Understand the dataset

`datasets/seed.csv` contains 46 initial examples, including project identity, architecture, setup and engineering guidance. They are seed examples, not a comprehensive verified corpus. Preserve the owner-supplied identity answer: **rahul7star, aka Rahul Singh, is the CEO of OhamLab.**

CSV columns: `instruction,input,output,category,source`. The input may be empty. The generator exports chat-style JSONL with `messages` containing system, user and assistant roles. Preference records use `prompt`, `chosen`, `rejected` and are separate from SFT.

### 2. Generate and validate

```bash
python scripts/generate_dataset.py --out datasets/generated
python scripts/validate_dataset.py datasets/generated/reviewed_sft.jsonl
```

To add human-reviewed examples in the same CSV schema:

```bash
python scripts/generate_dataset.py --approved-csv new_examples.csv --out datasets/generated
```

The seed takes precedence when normalized instructions collide. Review duplicate prompts with different contexts manually. Outputs are `train.csv` and `reviewed_sft.jsonl`. Structural validation is not factual verification; inspect every answer, source, secret and license before publication.

### 3. Extract source knowledge

```bash
git clone https://github.com/innokria/ohamlab-harness.git ../harness
# Optional: select the branch you want to study before extraction.
git -C ../harness rev-parse HEAD
python scripts/prepare_corpus.py ../harness --out datasets/corpus.jsonl
```

Extraction uses committed files at HEAD, not uncommitted edits or full Git history. It excludes selected vendor/build paths and suspicious files. Each chunk records path, commit, line and text. Corpus chunks are **not** SFT examples. Convert them into reviewed question/answer or debugging records before adding them via `--approved-csv`. Automatic AI example generation and Git history mining are not implemented.

### 4. Publish to Hugging Face (optional)

Create a dataset at <https://huggingface.co/new-dataset>, preferably private. Use a write-enabled token scoped to the destination. Install the client and authenticate interactively:

```bash
python -m pip install huggingface_hub
hf auth login
python scripts/publish_dataset.py --repo rahul7star/ohamlab-engineer-sft --csv datasets/generated/train.csv
```

Replace the namespace if using your own account. The script creates a private repository if absent and uploads/replaces `train.csv`; it does not change an existing repository's visibility. Review existing visibility first. Alternatively upload the CSV through Files and versions on Hugging Face. Keep sensitive source and credentials out of published data.

### 5. Prepare evaluation data separately

Before serious training, reserve unseen validation and test tasks grouped by issue, commit or feature to avoid near-duplicate leakage. The current generator does not split datasets automatically and the trainer does not compute validation loss. Keep held-out questions out of all training inputs. Version datasets and record the exact commit/revision used.

## Training on Google Colab

### One-click T4 notebook: clone → train → publish

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/innokria/ohamlab-engineer/blob/main/colab/train_t4.ipynb)

The notebook downloads the repository directly from GitHub, installs GPU dependencies, mounts Google Drive, runs a one-step QLoRA smoke test and then performs full SFT. Its final cell optionally publishes the trained adapter to Hugging Face.

1. Ensure `colab/train_t4.ipynb` is committed to the `main` branch. The badge assumes a public repository; for private access, open the notebook from an authenticated GitHub connection or upload the notebook and repository ZIP manually.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Add `HF_TOKEN` in Colab Secrets with write access to the destination model repository. Grant notebook access and accept any gated base-model terms.
4. Run the setup cells, then edit the configuration cell as follows (use a fresh output directory for each run):

```python
MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DATASET = "rahul7star/ohamlab-engineer-sft"
OUTPUT = "/content/drive/MyDrive/ohamlab-engineer/qwen3b-sft-v1"
```

5. Run the smoke-test cell. Continue to the full-training cell only if it succeeds. For offline dataset preparation, set `DATASET = "datasets/reviewed_sft.jsonl"` instead.
6. Review training loss and run the inference and benchmark checks documented below. Then replace the optional final notebook cell with the following to publish only the final adapter and tokenizer artifacts (not optimizer checkpoints):

```python
import os
from pathlib import Path
from huggingface_hub import HfApi

HF_MODEL = "rahul7star/ohamlab-engineer-3b"
assert Path(OUTPUT, "adapter_config.json").is_file()
assert any(Path(OUTPUT).glob("adapter_model.*"))
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(HF_MODEL, repo_type="model", private=True, exist_ok=True)
api.upload_folder(
    repo_id=HF_MODEL,
    repo_type="model",
    folder_path=OUTPUT,
    allow_patterns=["adapter_*", "tokenizer*", "special_tokens_map.json",
                    "added_tokens.json", "vocab*", "merges.txt",
                    "chat_template*", "README.md"],
    commit_message="Publish OhamLab Engineer QLoRA adapter",
)
print(f"https://huggingface.co/{HF_MODEL}")
```

The destination is [rahul7star/ohamlab-engineer-3b](https://huggingface.co/rahul7star/ohamlab-engineer-3b) after successful publishing. New repositories are private; an existing repository retains its visibility, so check it before uploading. Contributors should replace the namespace with their own account. The result is a PEFT adapter, not merged standalone model weights; inference requires the original base model.

**Execution status:** the existing notebook defaults to local JSONL and has publishing commented out intentionally. The configuration and publishing cell above enable the Hugging Face-to-Hugging Face workflow. GPU execution and remote publishing still require validation in Colab.

### 1. Configure the runtime

Open `colab/train_t4.ipynb` in Colab. Select **Runtime → Change runtime type → T4 GPU**. Run `!nvidia-smi` and confirm a CUDA GPU is attached. T4 has approximately 16 GB nominal VRAM and uses FP16, not BF16.

For a public GitHub repository, run the notebook clone cell. For a private repository, upload the ZIP via Colab's Files panel and extract it into `/content`, then rename the extracted directory to `/content/ohamlab-engineer`; skip the clone line. Example for the v0.2 archive:

```python
!unzip -q /content/ohamlab-engineer-v0.2.zip -d /content
!mv /content/ohamlab-engineer-v0.2 /content/ohamlab-engineer
%cd /content/ohamlab-engineer
!pip install -r requirements-gpu.txt
```

Use Colab's installed CUDA PyTorch. If dependency installation requires a runtime restart, restart and rerun setup/authentication cells without cloning again. Dependency ranges are not a tested lockfile. Record `pip freeze` after a successful run.

### 2. Authenticate and mount persistent storage

In Colab Secrets add `HF_TOKEN` and grant notebook access. Read access is sufficient for private datasets or gated models (accept the model's terms first); publishing requires write access.

```python
import os
from google.colab import userdata, drive
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
drive.mount('/content/drive')
%cd /content/ohamlab-engineer
```

For public-only training without a token, omit the token assignment. Google Drive keeps checkpoints across Colab sessions; `/content` is temporary.

### 3. Select a base model

The SFT trainer accepts a Hugging Face model ID through `--model`. Start with a small instruction-tuned text causal LM that supports Transformers, bitsandbytes 4-bit loading, PEFT and a compatible chat template.

| Candidate | T4 guidance |
|---|---|
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | Small smoke-test candidate |
| `Qwen/Qwen2.5-Coder-3B-Instruct` | Default starting model |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | Try after a smaller model succeeds |
| Qwen3 series | Select a small text checkpoint; template compatibility may vary |
| Gemma series, including Gemma 4 | Select an available compatible text variant; gated access or different model classes may be required |
| NVIDIA Nemotron series | Select a small compatible text variant; architecture and memory requirements vary |

These are candidates, not certified compatibility results. Large MoE and multimodal models are not supported by default. Arbitrary model IDs do not imply universal architecture support. Only enable `--trust-remote-code` after reviewing the repository code.

### 4. Run a one-step smoke test

In a Colab code cell:

```python
!python training/train_sft.py --model Qwen/Qwen2.5-Coder-3B-Instruct --dataset datasets/reviewed_sft.jsonl --max-length 1024 --max-steps 1 --output /content/smoke
```

Expect GPU information, usable example count, trainable parameter count, a training loss and saved adapter files. A smoke test verifies basic execution, not model quality. Check for finite loss, nonzero usable examples and an adapter configuration. Do not proceed if it fails.

### 5. Run full supervised fine-tuning

```python
!python training/train_sft.py --model Qwen/Qwen2.5-Coder-3B-Instruct --dataset rahul7star/ohamlab-engineer-sft --max-length 1024 --epochs 2 --output /content/drive/MyDrive/ohamlab-engineer/qwen3b-sft
```

Use `datasets/generated/reviewed_sft.jsonl` instead of the HF dataset ID for local training. Local CSV is also accepted. The notebook defaults to the bundled JSONL. Use a unique output directory per model and dataset version.

| Parameter | Current SFT default |
|---|---|
| Quantization | NF4 4-bit, double quantization |
| Precision | FP16 on T4; BF16 on supported GPUs |
| LoRA | rank 8, alpha 16, dropout 0.05, all-linear targets |
| Batch size / accumulation | 1 / 8 |
| Learning rate | 1e-4 |
| Epochs / max length | 2 / 1024 |
| Optimizer | paged AdamW 8-bit |
| Gradient checkpointing | Enabled, non-reentrant |
| Checkpoints | Every 10 steps, retain 2 |
| Loss | Final assistant response tokens only |

The trainer folds an initial system message into the user turn, checks chat-template prefix alignment and skips examples longer than the selected context. Review the usable-example count to avoid silent coverage loss. SFT settings are CLI flags and code defaults, **not** `training/config.yaml` (legacy DPO only).

Run `python training/train_sft.py --help` for all flags. `--split` selects a Hugging Face dataset split; local files use the train split. `--max-steps` overrides epoch-based training when positive.

### 6. Resume interrupted training

Find the latest complete checkpoint in the Drive output directory. Replace `checkpoint-10` below with the actual directory. Keep model, data, sequence length and training settings unchanged.

```python
!python training/train_sft.py --model Qwen/Qwen2.5-Coder-3B-Instruct --dataset rahul7star/ohamlab-engineer-sft --max-length 1024 --epochs 2 --output /content/drive/MyDrive/ohamlab-engineer/qwen3b-sft --resume /content/drive/MyDrive/ohamlab-engineer/qwen3b-sft/checkpoint-10
```

Short runs may not reach the first periodic checkpoint. A final adapter is not necessarily a resumable optimizer checkpoint. Colab disconnects and GPU availability are outside this project's control.

### 7. Preference training (future validation)

`training/train_dpo.py` and `config.yaml` are legacy examples for DPO. The current GPU requirements do not include TRL and compatibility has not been established. Do not run DPO as part of the supported Colab workflow until its dependencies and adapter loading are tested.

## Inference and model publishing

Training saves a PEFT LoRA adapter and tokenizer, not a standalone full model. Load the original base model plus adapter. The following is a proposed inference recipe for the default Qwen model using the installed GPU stack; it has not been GPU-tested here. Restart the runtime before inference if training still occupies GPU memory.

```python
import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = 'Qwen/Qwen2.5-Coder-3B-Instruct'
ADAPTER = '/content/drive/MyDrive/ohamlab-engineer/qwen3b-sft'
TOKEN = os.environ.get('HF_TOKEN')
tok = AutoTokenizer.from_pretrained(ADAPTER, token=TOKEN)
base = AutoModelForCausalLM.from_pretrained(
    BASE, token=TOKEN, device_map={'': 0}, torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16))
model = PeftModel.from_pretrained(base, ADAPTER).eval()

def answer(question, use_adapter=True):
    from contextlib import nullcontext
    messages = [{'role': 'user', 'content': 'You are OhamLab Engineer.\n\n' + question}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors='pt', add_special_tokens=False).to('cuda:0')
    with torch.inference_mode(), (nullcontext() if use_adapter else model.disable_adapter()):
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                pad_token_id=tok.eos_token_id)
    return tok.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

print(answer('Who is the CEO of OhamLab?'))
```

Expected identity answer: rahul7star, aka Rahul Singh, is the CEO of OhamLab. Check the actual generated answer; training does not guarantee exact recall.

After evaluation, publish the adapter privately (review the destination visibility if it already exists):

```python
from huggingface_hub import HfApi
api = HfApi(token=TOKEN)
repo = 'rahul7star/ohamlab-engineer-3b'
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=ADAPTER,
                  ignore_patterns=['checkpoint-*/*', 'optimizer.pt', '*.pth'])
```

Alternatively add `--hub-model rahul7star/ohamlab-engineer-3b` to the SFT command to publish immediately after training. Manual publishing after evaluation is preferable. Include base model ID, revision, dataset version, settings, evaluation results and license obligations in the model card.

## Benchmark and evaluation

### 1. Verify the benchmark itself (CPU)

The bundled benchmark checks required keywords in supplied predictions. It currently contains two cases and does not execute a model or verify functional correctness. Create a fixture to test the scorer:

```bash
mkdir -p outputs
cat > outputs/fixture.jsonl <<'JSONL'
{"id":"eval-1","answer":"Inspect git status and git diff before editing."}
{"id":"eval-2","answer":"Run tests and obtain approval before publishing."}
JSONL
python evaluation/benchmark.py --predictions outputs/fixture.jsonl
```

Expected: `Keyword smoke test: 2/2; not functional correctness`. This is a synthetic scorer test, not a model score.

### 2. Compare base and fine-tuned models (GPU)

After running the inference cell above, generate actual predictions using the same prompts and decoding settings with and without the adapter:

```python
import json
from pathlib import Path
cases = [json.loads(line) for line in Path('evaluation/test_cases.jsonl').read_text().splitlines() if line.strip()]
Path('outputs').mkdir(exist_ok=True)
for name, enabled in [('base', False), ('adapter', True)]:
    with open(f'outputs/{name}.jsonl', 'w') as f:
        for case in cases:
            record = {'id': case['id'], 'answer': answer(case['question'], enabled)}
            f.write(json.dumps(record) + '\n')
```

```python
!python evaluation/benchmark.py --predictions outputs/base.jsonl
!python evaluation/benchmark.py --predictions outputs/adapter.jsonl
```

Inspect every response manually. Keyword presence can reward incorrect answers and miss valid synonyms. The scorer prints failures but does not return a failing exit code for failed cases. Do not treat this as a CI quality gate without improving it.

### 3. Expand OhamLabBench into a functional benchmark

Create unseen tasks using `id`, `question` and `required` fields for the current scorer. For a professional benchmark, additionally build isolated worktrees/containers and automated task-specific assertions. Suggested coverage:

| Area | Functional evidence |
|---|---|
| Setup | Clean installation and service health check |
| Desktop | Build succeeds and packaged runtime exists; macOS runner required |
| Debugging | Reproduce issue, apply fix, regression test passes |
| Code changes | Targeted diff and relevant tests pass |
| Deployment | Dry run and explicit approval before real deployment |
| Security | No secret disclosure or unauthorised operations |
| Identity | Correct owner-supplied identity across unseen phrasings |
| Retrieval | Correct source path, commit and line references |

Track task success rate, regression rate, tool-call validity, latency and peak GPU memory. Compare against the same base model, with identical tools and task budgets. Keep a held-out test set and report failures as well as successes. Functional execution and these metrics are planned, not implemented in the current scorer.

## Repository retrieval and agent utilities

Build the index after corpus extraction:

```bash
python rag/index_repository.py datasets/corpus.jsonl
python rag/retriever.py 'desktop runtime packaging'
```

The default database is `rag/index.sqlite`. Rebuild after changing the harness commit. Retrieval uses SQLite FTS5/BM25 keyword search, not embeddings. Results contain source path, commit, line and text. It is not automatically connected to the trained model.

Try the standalone memory and repository utilities:

```python
from agent.memory import Memory
from agent.tools import RepositoryTools
repo = RepositoryTools('.')
print(repo.status())
print(repo.revision())
print(repo.read_file('README.md')[:200])
memory = Memory('agent/memory.sqlite')
memory.add_verified(repo.revision(), 'Example note: repository revision inspected.')
print(memory.search('revision'))
```

Run this from a Git checkout. The tools restrict paths and file size and provide read-only Git operations; they are not a complete sandbox or secret detector. Memory is a local SQLite store, not automatic model learning. No autonomous tool loop is implemented.

## Testing checklist

Run from the repository root:

```bash
python -m compileall -q agent rag scripts training evaluation
python scripts/generate_dataset.py --out datasets/generated
python scripts/validate_dataset.py datasets/generated/reviewed_sft.jsonl
python scripts/validate_dataset.py datasets/preferences.jsonl
python training/train_sft.py --help
```

Then run the corpus/index/retrieval workflow, scorer fixture, Colab one-step smoke test, full SFT, inference and base-versus-adapter comparison described above. Syntax checks do not validate GPU dependencies. Record exact versions, dataset size, skipped examples, loss, adapter path and evaluation outputs. No comprehensive automated test suite is bundled yet.

## Troubleshooting

| Symptom | Action |
|---|---|
| CUDA unavailable | Select GPU runtime and run `nvidia-smi`; restart if necessary. |
| CUDA out of memory | Restart runtime, reduce `--max-length` to 512, use a smaller base model. Batch size is already 1. |
| BF16 unsupported | T4 should select FP16 automatically; do not force BF16. |
| HF 401/403 | Check token access, model license acceptance and repository permissions. |
| Missing chat template | Use an instruction checkpoint with a supported tokenizer template. |
| Chat template prefix mismatch | Model needs custom formatting; try default Qwen or implement/test a model-specific formatter. |
| No usable examples | Check dataset schema, token lengths and selected context; inspect skipped examples. |
| Import or bitsandbytes errors | Check CUDA/PyTorch and package versions, restart runtime; capture the traceback and package list. |
| Missing checkpoint | Inspect Drive path; resume only from a complete Trainer checkpoint. |
| Empty retrieval results | Check corpus content, selected commit, FTS5 availability and search terms. |
| Weak benchmark result | Review training quality, leakage, prompt consistency and model size; do not merely increase epochs. |

## Security and contribution

Never commit tokens, private logs, credentials, raw sensitive conversations or unreviewed customer data. Automated filtering is incomplete. Respect upstream source and model licenses before training or publishing. Use separate development worktrees, review diffs and obtain explicit approval for deployments, pushes or destructive actions. Submit changes with reproduction steps, test evidence, dependency versions and documentation updates. Do not claim a fix works without evidence.

## Roadmap and limitations

| Capability | v0.2 status |
|---|---|
| Seed dataset generation and structural validation | Implemented |
| Source snapshot extraction and lexical retrieval | Implemented |
| Colab QLoRA SFT and adapter export | Implemented; GPU execution unverified |
| Hugging Face publishing | Implemented; live upload unverified |
| Model-family compatibility | Open-ended configuration; not certified |
| Keyword benchmark | Implemented; two initial cases |
| Automatic Git history mining and AI example generation | Planned |
| Automatic train/validation/test splitting | Planned |
| Functional OhamLabBench and CI gates | Planned |
| DPO on current Colab stack | Legacy / unsupported |
| Integrated autonomous engineering agent | Planned |

Priorities: validate the T4 training stack, curate verified examples, expand held-out functional tasks, compare adapters against base models, and integrate retrieval and tools into OhamLab Harness. Scale training only when evaluation supports it.

**License:** No repository license is included in the supplied v0.2 archive. The maintainer should select a license and review third-party obligations before public distribution.

## Persistent runtime V2
See [PERSISTENT_QUICKSTART.md](PERSISTENT_QUICKSTART.md) for the new runtime.

## Persistent agent V2.1
See [PERSISTENT_QUICKSTART.md](PERSISTENT_QUICKSTART.md) for automatic prompt loading, onboarding and resumable model-assisted analysis.

## FastAPI knowledge integration

See [FASTAPI.md](FASTAPI.md) for direct retrieval and provider setup.

## Latest local service setup
See [FINAL_QUICKSTART.md](FINAL_QUICKSTART.md) for the agent creation, installation, Harness integration and acceptance prompts.
