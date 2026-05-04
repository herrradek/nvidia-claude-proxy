# Claude Code Proxy

Run [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) for free using open-weight models via any OpenAI-compatible provider.

A minimal local proxy (~400 lines) that translates Anthropic Messages API ↔ OpenAI Chat Completions. No bloat, no Discord bots, no voice — just the proxy.

---

## Speed: Pick Your Provider

| Provider | Speed (free) | Rate limit | Tool calling | Free key |
|---|---|---|---|---|
| **Cerebras** | ~1800 tok/s | 1M tok/day | ✓ llama-3.3-70b | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| **Groq** | ~500 tok/s | 6k TPM / 1k RPD | ✓ llama-3.3-70b-versatile | [console.groq.com](https://console.groq.com) |
| Nvidia NIM | ~30–100 tok/s | none stated | ✓ llama-3.3-70b | [build.nvidia.com](https://build.nvidia.com) |

**Recommendation:** Start with Cerebras — fastest inference, generous free quota.

> **Important:** Not all models support tool calling, which Claude Code requires for every file/bash operation. Tested working: `llama-3.3-70b` on all three providers.

---

## Quick Start

```bash
git clone https://github.com/herrradek/nvidia-claude-proxy
cd nvidia-claude-proxy
cp .env.example .env
nano .env   # choose a provider and set LLM_API_KEY
./start.sh
```

In a **second terminal**:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8082
export ANTHROPIC_API_KEY=fake-key
claude
```

---

## Provider Configuration

### Cerebras (fastest)

```env
LLM_API_KEY=csk-your-key
LLM_BASE_URL=https://api.cerebras.ai/v1
MODEL_DEFAULT=llama-3.3-70b
MODEL_FAST=llama3.1-8b
MODEL_SMART=llama-3.3-70b
```

### Groq

```env
LLM_API_KEY=gsk_your-key
LLM_BASE_URL=https://api.groq.com/openai/v1
MODEL_DEFAULT=llama-3.3-70b-versatile
MODEL_FAST=llama-3.1-8b-instant
MODEL_SMART=llama-3.3-70b-versatile
```

### Nvidia NIM

```env
LLM_API_KEY=nvapi-your-key
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
MODEL_DEFAULT=meta/llama-3.3-70b-instruct
MODEL_FAST=meta/llama-3.1-8b-instruct
MODEL_SMART=meta/llama-3.3-70b-instruct
```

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
Cerebras / Groq / Nvidia NIM / any OpenAI-compatible API
```

---

## All Settings (`.env`)

| Variable | Default | Description |
|---|---|---|
| `LLM_API_KEY` | *required* | Provider API key |
| `LLM_BASE_URL` | Nvidia NIM | Provider endpoint |
| `PORT` | `8082` | Local proxy port |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` |
| `MAX_RETRIES` | `3` | Retries on 429/5xx |
| `MODEL_DEFAULT` | `meta/llama-3.3-70b-instruct` | Sonnet requests |
| `MODEL_FAST` | `meta/llama-3.1-8b-instruct` | Haiku requests |
| `MODEL_SMART` | `meta/llama-3.3-70b-instruct` | Opus requests |

Legacy: `NVIDIA_API_KEY` and `NVIDIA_BASE_URL` still work as fallbacks.

---

## Troubleshooting

**Slow tokens (< 50 tok/s)**
- Switch to Cerebras or Groq — see [Provider Configuration](#provider-configuration) above
- On Nvidia NIM: use `meta/llama-3.3-70b-instruct` not 397B+ models

**429 / rate limit**
- The proxy auto-retries with backoff
- Groq free tier: 6k TPM — switch to Cerebras for higher limits

**Tool calls not working**
- Verify model supports function calling (not all do)
- `LOG_LEVEL=DEBUG` shows raw provider responses

**Port already in use**
```bash
PORT=8083 ./start.sh
# update ANTHROPIC_BASE_URL to match
```

**Health check**
```bash
curl http://127.0.0.1:8082/healthz
```

---

## Limitations

- No image/vision support — images replaced with a text notice
- Token counting (`/v1/messages/count_tokens`) is estimated at 4 chars/token
- Each provider has its own rate limits on the free tier

---

## Why Not the Others?

| Solution | Problem |
|---|---|
| `Alishahryar1/free-claude-code` | Requires Python 3.14, 150+ files, Discord/Telegram bloat |
| `miroljubspasic/llm-api-bridge` | Requires Go toolchain (not on most Macs), stub token counting |
| LiteLLM proxy | ~800MB install, complex config |

This proxy is ~400 lines of Python, requires Python 3.11+, and starts in < 5 seconds.
