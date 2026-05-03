#!/usr/bin/env bash
# nvidia-claude-proxy — one-command launcher for macOS
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " Nvidia NIM ↔ Claude Code Proxy"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

# ── 1. Python 3.11+ ─────────────────────────────────────────────────────────

find_python() {
    for cmd in python3.13 python3.12 python3.11 python3; do
        if command -v "$cmd" &>/dev/null; then
            ver=$("$cmd" -c "import sys; v=sys.version_info; print(v.major,v.minor)")
            major=$(echo "$ver" | awk '{print $1}')
            minor=$(echo "$ver" | awk '{print $2}')
            if [ "$major" -ge 3 ] && [ "$minor" -ge 11 ]; then
                echo "$cmd"
                return 0
            fi
        fi
    done
    return 1
}

PYTHON=$(find_python 2>/dev/null || true)
if [ -z "$PYTHON" ]; then
    echo "ERROR: Python 3.11+ not found."
    echo
    echo "Install options:"
    echo "  brew install python@3.13"
    echo "  or: https://www.python.org/downloads/"
    exit 1
fi
echo "Python : $PYTHON ($($PYTHON --version 2>&1))"

# ── 2. uv ────────────────────────────────────────────────────────────────────

if ! command -v uv &>/dev/null; then
    echo "Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Add to PATH for this session
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
echo "uv     : $(uv --version)"

# ── 3. .env ──────────────────────────────────────────────────────────────────

if [ ! -f .env ]; then
    cp .env.example .env
    echo
    echo "Created .env from .env.example."
    echo
    echo "NEXT STEP: edit .env and set your NVIDIA_API_KEY"
    echo "  Get a free key at https://build.nvidia.com → 'Get API Key'"
    echo
    echo "Then run ./start.sh again."
    exit 1
fi

# Verify .env is gitignored (security check)
if git rev-parse --git-dir &>/dev/null 2>&1; then
    if ! git check-ignore -q .env 2>/dev/null; then
        echo "WARNING: .env is NOT in .gitignore — your API key could leak!"
        echo "  Fix: echo '.env' >> .gitignore"
    fi
fi

# ── 4. Dependencies ───────────────────────────────────────────────────────────

echo "Syncing dependencies..."
uv sync --quiet

# ── 5. Read port from .env ────────────────────────────────────────────────────

PORT=$(grep -E '^PORT=' .env 2>/dev/null | head -1 | cut -d= -f2 | tr -d '"' || true)
PORT=${PORT:-8082}

# ── 6. Launch ─────────────────────────────────────────────────────────────────

echo
echo "Starting proxy on http://127.0.0.1:${PORT}"
echo
echo "In another terminal, run:"
echo
echo "  export ANTHROPIC_BASE_URL=http://127.0.0.1:${PORT}"
echo "  export ANTHROPIC_API_KEY=fake-key"
echo "  claude"
echo
echo "Press Ctrl+C to stop."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec uv run uvicorn proxy:app \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --log-level info \
    --no-access-log
