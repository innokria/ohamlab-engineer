# OhamLab Engineer
Training and retrieval starter kit for a specialised OhamLab engineering agent.

## Quick start
Python 3.11 recommended. Use a separate Linux NVIDIA GPU environment for QLoRA; indexing and dataset preparation work on macOS.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/innokria/ohamlab-harness.git ../harness
python scripts/prepare_corpus.py ../harness --out datasets/corpus.jsonl
python rag/index_repository.py datasets/corpus.jsonl
python rag/retriever.py 'desktop runtime packaging'
python scripts/validate_dataset.py datasets/debugging.jsonl
```

Corpus records are retrieval material, NOT supervised training examples. Review source licenses and remove confidential material before training or publishing. The seed examples are illustrative and must be reviewed; they are not verified fixes. Replace or expand them with tested task trajectories. Keep evaluation tasks and related commits out of training.

## GPU training
Install `requirements-gpu.txt` in a CUDA-enabled environment with compatible PyTorch. Check model license and access first. Edit `training/config.yaml` to point to your reviewed JSONL data. Then run:

```bash
python training/train_sft.py --config training/config.yaml
python training/train_dpo.py --config training/config.yaml
```

DPO is optional and requires real reviewed preference pairs. The DPO script starts from the SFT adapter. Outputs are adapters, not standalone models. No training has been run in this starter kit. Do not expect useful model improvement from the tiny seed dataset.

## Evaluation
```bash
python evaluation/benchmark.py --predictions predictions.jsonl
```
Predictions contain `id` and `answer`. This initial keyword smoke test is not a measure of engineering success. Add isolated checkout/build/test tasks before using results to make release decisions. Compare the base model and adapter under identical conditions.

## Runtime
`agent/system_prompt.md` is a proposed agent instruction file. `agent/tools.py` provides restricted read-only Git and file tools; `agent/memory.py` provides local SQLite notes. Integrate these with your chosen model runtime explicitly; no autonomous tool execution or harness UI integration is included. The RAG starter uses SQLite FTS5 lexical retrieval, not embeddings.

## Data workflow
1. Extract source corpus from a pinned Git revision.
2. Curate real tasks, verified patches, test outputs and tool trajectories; redact secrets manually as well as automatically.
3. Split by task/commit family before training; avoid near-duplicate leakage.
4. Run SFT, evaluate against the base model, optionally run DPO.
5. Publish adapters and datasets only after license, privacy and quality review.
