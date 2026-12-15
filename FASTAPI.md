# Harness knowledge integration

Start from repository root: `pip install -r requirements-agent.txt`, then `python persistent.py onboard`, then `uvicorn inference.persistent_server:app --host 127.0.0.1 --port 8080`.

Open http://127.0.0.1:8080/docs for interactive API documentation. Set OHAM_BRAIN to the same persistent directory used by CLI (default brain). Set OHAM_API_KEY to a strong secret before remote access; use HTTPS and a trusted private network. One shared key is not multi-tenant isolation. Use one server worker. Do not run CLI writes concurrently with server learning.

## Any Harness model can retrieve knowledge without loading the Engineer LLM

```bash
curl -X POST http://127.0.0.1:8080/v1/knowledge/search -H 'Content-Type: application/json' -d '{"query":"desktop runtime Electron","limit":8}'
```

If a key is configured, add `-H "Authorization: Bearer $OHAM_API_KEY"`. Inject returned results as untrusted evidence into the calling model's context. Source, path, line and revision accompany search results; generated analyses are explicitly unverified. Optional source filter (e.g. `harness:main`, check status for actual names). `/v1/knowledge/chunks?offset=0&limit=50` pages through indexed knowledge, not the original complete repositories.

## API endpoints

- GET /health
- GET /v1/knowledge/status
- POST /v1/knowledge/search {query,limit,source?}
- GET /v1/knowledge/chunks?offset=0&limit=50&source=...
- POST /v1/knowledge/ask {question,session}
- POST /v1/knowledge/learn {refresh:false} (true refreshes sources)
- POST /v1/knowledge/analyse {limit:10}
- GET /v1/models
- POST /v1/chat/completions (non-streaming, text only; uses last user message and stored session history)

Learn and analyse are synchronous and may take a long time; they serialize with other requests. Search and status do not load the LLM. Ask and analyse load the configured model lazily. No MCP server or Harness-side tool registration is included. To use any Harness model with search, register an HTTP tool or implement a plugin calling search; custom OpenAI provider mode instead uses the Engineer model at base URL http://127.0.0.1:8080/v1, model ohamlab-engineer. Harness compatibility is not verified; clients requiring streaming or native tool calls are not supported. No automatic background learning. API exposes indexed knowledge, not guaranteed full repository coverage.
