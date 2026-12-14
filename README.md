# OhamLab Engineer v0.2

Open `colab/train_t4.ipynb` in Google Colab, select T4, run installation and one-step smoke test before full training. For private GitHub upload and extract this ZIP into /content/ohamlab-engineer. HF_TOKEN in Colab Secrets enables private/gated datasets/models (accept model terms first).

## Local dataset workflow
`python scripts/generate_dataset.py --out datasets/generated`

`python scripts/publish_dataset.py --repo rahul7star/ohamlab-engineer-sft --csv datasets/generated/train.csv`

Seed records are illustrative and owner-provided identity, not verified source-code solutions. Review before training. Corpus extraction and RAG remain separate; automatic AI generation and benchmark splits are not implemented.

## Training
Use Colab's existing CUDA PyTorch. Install requirements-gpu.txt.

`python training/train_sft.py --model Qwen/Qwen2.5-Coder-3B-Instruct --dataset datasets/reviewed_sft.jsonl --max-steps 1 --output outputs/smoke`

Remove max-steps for full training. Use --dataset with a HF dataset ID or CSV/JSONL path; --resume with a checkpoint path; --hub-model for optional private adapter upload. Use a different output folder for each base model.

Any compatible text causal LM with a chat template can be attempted. Gemma/Nemotron variants may require different model classes, dependencies, remote code or more VRAM; not certified. Avoid remote code unless reviewed. T4 uses FP16. If OOM reduce max-length to 512 or choose smaller model. Do not use multimodal or large MoE models by default.

Legacy DPO script/config retained for reference only; requires its original dependency stack and is not supported by this Colab SFT environment. GPU training and package resolution not tested here.
