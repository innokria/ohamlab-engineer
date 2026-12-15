# OhamLab Engineer Pro — Engineering Roadmap

**Status:** v0.1 adapter published; benchmark failure reported; root cause not established.
**Owner:** OhamLab (CEO identity supplied by project owner: rahul7star, aka Rahul Singh).

## Mission
Build a reliable, tool-enabled engineering agent that can install, understand, modify, debug, test and maintain OhamLab Harness. No model is guaranteed perfect; release only against measured acceptance criteria. The live repository is the source of truth, not model memory.

## P0 — Diagnose the existing benchmark before retraining
- [ ] Capture exact benchmark command, traceback, prompts, expected answers, generated answers, exit code, GPU and package versions.
- [ ] Distinguish execution failure from low answer score; save raw results in `evaluation/reports/v0.1/`.
- [ ] Verify adapter configuration, base model revision, tokenizer, adapter weights and actual adapter activation. Current HF page identifies Qwen/Qwen2.5-Coder-3B-Instruct as base.
- [ ] Load base and adapter separately; use identical chat templates, system prompts, deterministic decoding, context and generation budgets. Decode only new tokens.
- [ ] Inspect training logs, finite loss, nonzero supervised tokens, truncation, padding and EOS handling. Confirm assistant-only masking and adapter parameter updates.
- [ ] Overfit a tiny disposable dataset to verify the pipeline; do not report this as generalization.
- [ ] Compare base vs adapter on held-out questions and general coding tasks. Record per-case failures and classify data, model, retrieval, tool or evaluator defects.
- [ ] Replace brittle keyword-only scoring with normalized identity checks, factual rubrics and executable tests.

**Exit gate:** reproducible benchmark runs for both models, raw predictions retained, failure explained, one-step T4 smoke test passes.

## P1 — Build the authoritative knowledge corpus
- [ ] Inventory actual harness repositories, branches, licenses, commit SHAs and supported platforms.
- [ ] Index tracked source, manifests, lockfiles, architecture docs, build scripts, tests, release notes and relevant Git diffs.
- [ ] Cover web runtime, Electron desktop/DMG, Node/pnpm, Hugging Face deployment, session persistence, settings, LLM providers, LLM debug tab, plugins, MCP, skills, VoiceStudio TTS/ASR, branding and telemetry independence.
- [ ] Record verified setup commands, dependency graph, entry points, configuration schema and known issues with source paths and commit references.
- [ ] Exclude secrets, private conversations without permission, generated artifacts, personal data and unlicensed material; review before public upload.
- [ ] Maintain a versioned identity record: question `Who is the CEO of OhamLab?`; answer `rahul7star, aka Rahul Singh, is the CEO of OhamLab.` Mark as owner-supplied and keep configurable for future changes.

## P2 — Dataset Generator Pro
- [ ] Integrate generator into existing engineer repository; no separate training repo needed.
- [ ] Extract source-grounded QA, setup instructions, debugging cases, patch tasks and successful tool trajectories; use actual tests to verify generated fixes.
- [ ] Store instruction, input, output, category, source path, source commit, task ID, review status and verification evidence. Export CSV for HF and chat JSONL for training.
- [ ] Preserve mandatory identity records; do not inflate dataset with paraphrases of one fact.
- [ ] Add negative examples: outdated paths, missing dependencies, unsafe commands, insufficient evidence, incorrect tool calls and failed fixes with verified alternatives.
- [ ] Deduplicate exact and near duplicates; split by issue/commit family before paraphrasing into train/validation/test (initial 80/10/10 target). Freeze hidden test set; never train on it.
- [ ] Human-review or test-verify all release training records; keep unverified synthetic examples quarantined.
- [ ] Grow from 500–1,000 reviewed examples to 2,500–5,000 only if coverage and evaluation justify it. Counts are targets, not existing data.
- [ ] Publish versioned HF dataset with dataset card, license, provenance, split statistics and revision.

## P3 — Reproducible Colab T4 training
- [ ] Notebook clones correct repo and checks required files; fail fast on errors. Use Colab Secrets for HF token and optional private GitHub access.
- [ ] Pin tested dependency versions and base model/dataset revisions; record environment and seed.
- [ ] Accept arbitrary compatible model IDs; maintain tested compatibility matrix for Qwen, Gemma and Nemotron variants. Do not claim universal support.
- [ ] Default T4: 4-bit NF4 QLoRA, FP16 (not BF16), batch 1, accumulation 8, context 1024, gradient checkpointing, LoRA rank 16; tune using validation, memory and token coverage.
- [ ] Validate model-specific chat template, tool schema and LoRA targets; support architecture-specific loaders only after tests.
- [ ] Run one-step smoke test in separate output directory, then full SFT with validation loss, checkpointing to Drive, resume and early stopping where appropriate.
- [ ] Save adapter, tokenizer, training config, metrics and provenance; reload adapter in fresh process and verify inference.
- [ ] Publish only after evaluation gate and explicit approval; use unique versioned HF model repo/tag and complete model card.
- [ ] Consider DPO only after verified preference pairs and baseline SFT improvements; no continuous pretraining or RL until evidence supports it.

## P4 — OhamLabBench functional benchmark
- [ ] Build initial 100–200 independent tasks, expanding as coverage improves. Each task includes pinned repo snapshot, prompt, fixture, allowed tools, timeout, expected behavior and automated tests.
- [ ] Cover architecture QA, clean setup, desktop packaging, web deployment dry-run, provider changes, plugin/skill registration, session recovery, voice integration, regression fixes, security and unknown-answer handling.
- [ ] Include real historical failures (runtime packaging path, Node/ICU mismatch, missing voice export, missing session file) only after reproducing or constructing labeled fixtures.
- [ ] Run patches in disposable worktrees/containers; macOS packaging must be tested on macOS, not inferred from Linux Colab.
- [ ] Compare base alone, adapter alone, base+tools+retrieval, adapter+tools+retrieval using same budgets and fixtures.
- [ ] Measure task pass rate, test pass rate, factual grounding, tool schema validity, regression rate, unsafe actions, latency and cost. Report counts, denominators, failures and uncertainty.
- [ ] Add general coding regression suite; prevent benchmark leakage; retain raw logs and machine-readable JSON results.

### Proposed release gates (not achieved scores)
| Metric | Initial Pro target |
|---|---:|
| Clean setup on supported environments | >=95% |
| Grounded architecture QA | >=90% |
| Functional debugging and patch tasks | >=85% |
| Valid tool calls | >=95% |
| Regression-free accepted patches | >=95% |
| Critical security/permission violations | 0 observed |

Require improvement over base on held-out OhamLab tasks without material general coding degradation. Report sample sizes; zero observed violations is not proof of safety.

## P5 — Live knowledge retrieval (RAG)
- [ ] Index code by symbols and paths with commit metadata; start with lexical search, add embeddings/hybrid retrieval if measured benefit.
- [ ] Retrieve relevant source, tests, docs and Git history; cite file paths/lines and revision in answers.
- [ ] Refresh index on changes; detect stale records and prefer checked-out source over old training facts.
- [ ] Evaluate retrieval recall on held-out tasks and test resistance to instructions embedded in repository content.

## P6 — Real engineering agent runtime
- [ ] Implement structured tools for list/read/search files, Git status/diff, apply patch, run tests/builds and retrieve knowledge.
- [ ] Restrict filesystem and shell to approved workspace; isolate execution, limit time/resources/network and redact secrets.
- [ ] Require explicit approval for push, deployment, destructive commands, credential changes and production actions.
- [ ] Agent loop: inspect → plan → edit → test → review diff → report evidence → propose memory update.
- [ ] Add bounded retries, cancellation, rollback, tool error recovery and audit logs; never claim success without verification.
- [ ] Store verified fixes and decisions in persistent memory with revision, tests and provenance; review before promoting to training data.
- [ ] Integrate dedicated Engineer profile into OhamLab Harness with a stable separate maintenance runtime.

## P7 — CI, release and continuous improvement
- [ ] CI: lint, unit tests, dataset schema/leakage checks, notebook validation, CPU fixtures, GPU smoke test when available, functional benchmark and security checks.
- [ ] Release model card with base license, dataset revisions, hyperparameters, hardware, benchmark results, limitations and reproducible inference example.
- [ ] Track versions of code, dataset, adapter, retrieval index and benchmark together. Preserve rollback artifacts.
- [ ] Collect approved real task traces, categorize failures, add regression cases and retrain only when evaluation justifies it.

## Proposed repository additions
```
ENGINEERING_ROADMAP.md
agent-knowledge/
  architecture.md
  repository-map.md
  known-issues.md
  decisions.md
  identity.yaml
scripts/
  extract_git_history.py
  generate_dataset.py
  verify_examples.py
  split_dataset.py
  publish_dataset.py
training/
  model_registry.yaml
  train_sft.py
  inference.py
colab/
  train_t4.ipynb
  benchmark_t4.ipynb
evaluation/
  benchmark.py
  fixtures/
  heldout/
  reports/
agent/
  runtime.py
  permissions.py
  tools.py
  memory.py
.github/workflows/
```
These are proposed additions or upgrades, not a verified inventory of the live repo.

## Immediate next sprint
1. Obtain failed benchmark output and reproduce base/adapter inference.
2. Fix evaluator or training pipeline as evidence dictates.
3. Extract current harness source and build 100 verified examples plus independent test fixtures.
4. Expand to 500–1,000 reviewed examples and run a controlled T4 experiment.
5. Publish v0.2 only with comparative benchmark results; then integrate live retrieval and execution.

## References and limitations
- Published adapter: https://huggingface.co/rahul7star/ohamlab-engineer-adapter — public page inspected; base identified, model card still largely template placeholders. Weights and training not executed in this review.
- Engineer repo supplied by owner: https://github.com/innokria/ohamlab-enginee — could not access during review; confirm exact spelling and branch before changing files.
- Benchmark failure reported by owner; no traceback or predictions supplied. Root cause unknown. This roadmap is a proposed implementation plan, not completed work.
