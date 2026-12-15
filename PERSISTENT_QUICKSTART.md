# Persistent Engineer V2 foundation
Install `pip install -r requirements-agent.txt`. Python 3.10+ and SQLite FTS5 required.

```
python persistent.py learn --all --dataset
python persistent.py status
python persistent.py chat 'How does the plugin system work?'
python persistent.py export brain.pt
python persistent.py --brain restored restore brain.pt
uvicorn inference.persistent_server:app --host 127.0.0.1 --port 8080
```
Use `learn --local /path/to/harness` for offline source ingestion. Repeat learn to update changed files. Configure branches and dataset in sources.json. The dataset must contain exactly 5000 rows and the expected filename. Set HF_TOKEN for private downloads. Set OHAM_MODEL to select a compatible merged Transformers model. The server is local-only, unauthenticated, non-streaming; use distinct `user` values for session separation. Do not expose publicly. Brain exports include conversation history; keep private. Restore replaces existing brain contents. Existing training and legacy agent commands remain unchanged.

This version indexes actual source and retains chat history; it does not yet autonomously reason over every package, verify answers, generate semantic embeddings, or run scheduled learning. Keyword FTS5 is used, not FAISS. No model weights are included. Source revision is tracked per source, not per chunk. Review secrets before indexing or exporting. GPU and remote downloads require testing in your environment.
