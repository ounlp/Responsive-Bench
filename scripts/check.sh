#!/bin/bash
# Checks that must pass before a PR. Runs in cloud sessions (Stop hook) and in CI,
# from a fresh clone on Ubuntu. No API keys needed, nothing is published.
# Installs dependencies only when they are missing.
set -u
cd "$(dirname "$0")/.." || exit 1

failed=()
run() {
  local name="$1"; shift
  echo "=== $name"
  if "$@"; then echo "--- ok: $name"; else echo "--- FAILED: $name"; failed+=("$name"); fi
}

# --- setup (only what is missing) ---
python3 -c "import pytest, jsonschema, shapely, playwright, bs4, PIL" 2>/dev/null \
  || python3 -m pip install -q -r requirements-dev.txt
# The metrics clear PLAYWRIGHT_BROWSERS_PATH (see a11y_helpers.py), so the browser
# has to be in Playwright's default cache. This is a no-op when it is already there.
env -u PLAYWRIGHT_BROWSERS_PATH python3 -m playwright install chromium >/dev/null
[ -f node_modules/axe-core/axe.min.js ] || npm ci --silent
[ -d frontend/node_modules ] || (cd frontend && npm ci --silent)

# --- checks ---
# Syntax errors and undefined names only. The full rule set has ~270 findings in existing code.
run "ruff (errors only)" python3 -m ruff check --isolated --select E9,F63,F7,F82 src scripts tools tests
run "pytest (data, configs, metric scores)" python3 -m pytest -q tests
run "frontend build (tsc + vite)" bash -c \
  'cd frontend && mkdir -p public/data && cp leaderboard_data/*.json public/data/ && VITE_LEADERBOARD_ONLY=1 npm run build --silent >/dev/null'

echo
if [ ${#failed[@]} -eq 0 ]; then
  echo "All checks passed."
  exit 0
fi
echo "Failed checks:"
printf '  - %s\n' "${failed[@]}"
exit 1
