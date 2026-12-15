# OhamLab Engineer — integrated prototype

Use this file as the single entry point. Existing training and dataset scripts are preserved. No retraining is needed to try the adapter.

## 1. Kaggle: validate model + semantic RAG
Import `kaggle/ohamlab_engineer_rag.ipynb`, enable T4 and Internet, add HF_TOKEN and (if required) GITHUB_TOKEN. Run sequentially. Review retrieval and four-way comparisons. Publishing is optional; inspect corpus for secrets first. The index contains source text. This notebook is a separate semantic retrieval experiment; the CLI below uses live SQLite keyword retrieval, not the FAISS index.

## 2. Local agent
From the engineer repository root, in a Python virtual environment:

```sh
pip install -r requirements-agent.txt
python -m unittest discover -s tests -v
python run_agent.py --repo /absolute/path/to/ohamlab-harness 'Explain desktop startup and cite files'
```

The runtime indexes tracked working-tree files (commit metadata is HEAD, not proof of clean contents), retrieves context and loops over read/search/status/diff-stat tools. It is read-only and bounded. Model JSON compliance is not guaranteed. The trace is local and may contain source code. No autonomous patching, command execution, deployment or verified builds are implemented. Secret filtering is heuristic; use a reviewed checkout.

## 3. Harness provider smoke test

```sh
python -m inference.server --port 8080
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"ohamlab-engineer","messages":[{"role":"user","content":"Hello"}]}'
```

In Harness custom provider settings try base URL `http://127.0.0.1:8080/v1`, model `ohamlab-engineer`. This is a non-streaming text API only; it does not expose the CLI agent or native tool calls. Harness compatibility is unverified. Bind locally only; no authentication is implemented. CPU inference may be slow and require substantial RAM. Kaggle is not a permanent serving host.

## 4. Release gates
- [ ] Run GPU inference and compare base vs adapter with held-out tasks.
- [ ] Validate retrieval against real harness checkout, including vendor source where appropriate.
- [ ] Integrate semantic + keyword retrieval and context budgeting into runtime.
- [ ] Implement native Harness tool-call protocol and streaming after inspecting actual Harness source.
- [ ] Add isolated worktree editing, approved sandboxed build/test commands, timeouts and rollback.
- [ ] Functional benchmark: install, repair, build and regression tests in disposable environments.
- [ ] Confirm actual Harness integration on macOS and hosted deployment.

The supplied archive is the engineer repository, not the Harness implementation. No claim of production readiness is made. Existing benchmark is keyword-only and requires predictions; notebook comparisons are manual review. Local fixture tests validate orchestration, not model quality.
