#!/usr/bin/env bash
set -eu

root=$(git rev-parse --show-toplevel)
cd "$root"
status=0

check() {
  name=$1
  shift
  if "$@"; then
    printf 'OK: %s\n' "$name"
  else
    printf 'FAIL: %s\n' "$name"
    status=1
  fi
}

check "project CI checks" bash -c 'ruff check . && ruff format --check . && mypy && OLLAMA_HOST=http://127.0.0.1:9 pytest && python -m bench --no-ollama --repeats 1 --latency 0.02 --out /tmp/results.json --plot /tmp/bench.png'
check "tracked secrets and .env" bash -c '! git grep -n -I -E "sk-|AKIA|ghp_|BEGIN PRIVATE KEY" -- . && ! git ls-files | grep -E "(^|/)\.env($|\.)"'
check "README required sections" bash -c 'grep -Eiq "^#{1,6}[[:space:]]+Prova([[:space:]]|$)" README.md && grep -Eiq "^#{1,6}[[:space:]]+(Numeri|Valutazione)([[:space:]]|$)" README.md && grep -Eiq "^#{1,6}[[:space:]]+Limiti([[:space:]]|$)" README.md'
check "declared research command" bash -c 'grep -Fq "python -m research article" README.md'

printf 'Exit code: %s\n' "$status"
exit "$status"
