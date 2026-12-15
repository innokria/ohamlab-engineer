# OhamLab Engineer 2.3 — local service and agent kit
Start here. Python 3.10+ and Git required. Run from repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-service.txt
python persistent.py onboard
python persistent.py status
export OHAM_BRAIN="$PWD/brain"
python -m uvicorn inference.persistent_server:app --host 127.0.0.1 --port 8080
```
In another terminal (same environment): `python scripts/smoke_api.py`.
Inspect failed sources in status. Initial onboarding indexes text, not deep understanding. Refresh with `python persistent.py learn --all` while API is stopped. Keep the brain directory across restarts. Do not commit brain contents or credentials.

## Harness setup
Give Harness `prompts/install_agent.md`, then `prompts/create_agent.md` and `prompts/harness_integration.md`. For acceptance use `prompts/test_agent.md`. Native registration depends on the Harness runtime and is not automated here. The API is accessible through terminal/HTTP tools. Use `/v1/knowledge/search` with the existing Harness LLM, no GPU required. Swagger: http://127.0.0.1:8080/docs. See FASTAPI.md for endpoints. Set OHAM_API_KEY before remote access and use HTTPS; keep loopback by default.

## Optional local model
Install compatible PyTorch and Transformers/Accelerate separately or use the existing GPU requirements on supported platforms. `python persistent.py analyse --limit 20` saves unverified model analysis; `python persistent.py chat --no-onboard` uses the merged model. `.pt` export requires PyTorch. Training remains separate. No native MCP server, streaming, semantic vector retrieval or background worker in this release.

## Tests
`pip install -r requirements-test.txt` then `python -m pytest -q tests/test_final_api.py`. Live smoke checks require a running API. See prompts/test_agent.md for semantic acceptance. Remote ingestion and model inference must be verified on your host.
