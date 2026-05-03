# Nvidia NIM ↔ Claude Code Proxy

Run [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) for free using [Nvidia NIM](https://build.nvidia.com) models.

A minimal, fast local proxy that translates Anthropic Messages API ↔ OpenAI Chat Completions (which Nvidia NIM uses). No bloat — just the proxy.

---

## Quick Start

```bash
git clone https://github.com/herrradek/nvidia-claude-proxy
cd nvidia-claude-proxy

# Edit .env with your Nvidia API key (free at https://build.nvidia.com)
cp .env.example .env
nano .env   # set NVIDIA_API_KEY

./start.sh
```

In a **second terminal**:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8082
export ANTHROPIC_API_KEY=fake-key
claude
```

That's it.

---

## How It Works

```
Claude Code CLI
    │  POST /v1/messages  (Anthropic format)
    ▼
┌─────────────────────────────────┐
│    nvidia-claude-proxy          │
│  • translates request format    │
│  • maps Claude model names      │
│  • streams SSE bidirectionally  │
│  • retries on 429 / 5xx         │
└─────────────────────────────────┘
    │  POST /v1/chat/completions  (OpenAI format)
    ▼
Nvidia NIM API (integrate.api.nvidia.com)
```

---

## Configuration

All settings live in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | *required* | Your NIM API key |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | NIM endpoint |
| `PORT` | `8082` | Local proxy port |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` |
| `MAX_RETRIES` | `3` | Retries on 429 / 5xx |
| `MODEL_DEFAULT` | `qwen/qwen2.5-coder-32b-instruct` | Sonnet requests |
| `MODEL_FAST` | `meta/llama-3.1-8b-instruct` | Haiku requests |
| `MODEL_SMART` | `meta/llama-3.3-70b-instruct` | Opus requests |
| `MODEL_REASON` | `nvidia/llama-3.1-nemotron-70b-instruct-hf` | Reasoning |

---

## Model Recommendations

Claude Code sends tool calls constantly (Read, Edit, Bash, etc). Pick models that reliably support function calling:

| Model | Strengths | Best for |
|---|---|---|
| `qwen/qwen2.5-coder-32b-instruct` | Code, tool calling | Default ✓ |
| `meta/llama-3.3-70b-instruct` | General, reliable | Complex tasks |
| `meta/llama-3.1-8b-instruct` | Speed | Simple tasks |
| `nvidia/llama-3.1-nemotron-70b-instruct-hf` | Reasoning | Architecture |

---

## Troubleshooting

**Port already in use**
```bash
PORT=8083 ./start.sh
# and update ANTHROPIC_BASE_URL accordingly
```

**401 / authentication error**
- Check `NVIDIA_API_KEY` in `.env`
- Verify at https://build.nvidia.com

**429 / rate limit**
- Free tier has limits (~40 req/min); the proxy auto-retries with backoff
- Reduce concurrency or wait

**Tool calls not working**
- Try `MODEL_DEFAULT=meta/llama-3.3-70b-instruct` — more reliable for complex tool flows
- Check `LOG_LEVEL=DEBUG` to see raw NIM responses

**Claude Code can't connect**
- Ensure `ANTHROPIC_BASE_URL` has no trailing slash
- Health check: `curl http://127.0.0.1:8082/healthz`

---

## Limitations

- **No image / vision support** — NIM text models only; images are replaced with a notice
- **Token counting is approximate** — `/v1/messages/count_tokens` estimates at 4 chars/token
- **Free tier rate limits** — shared Nvidia infrastructure; add `MAX_RETRIES=5` if needed

---

## Why Not the Others?

| Solution | Problem |
|---|---|
| `Alishahryar1/free-claude-code` | Requires Python 3.14, 150+ files, Discord/Telegram bloat |
| `miroljubspasic/llm-api-bridge` | Requires Go toolchain (not on most Macs), stub token counting |
| LiteLLM proxy | ~800MB install, complex config |

This proxy is ~400 lines of Python, requires Python 3.11+, and starts in under 5 seconds.
