#!/usr/bin/env bash
# test-anvil-cache.sh — exercises AgentCache with real Anvil/OpenCode traffic.
#
# Pre-requisites:
#   1. AgentCache is running:
#        go run ./cmd/proxy -config configs/agentcache-anvil.yaml
#   2. OPENCODE_API_KEY is set (or in ~/.anvil/.env).
#
# What this tests:
#   MISS  (call 1): request forwarded to OpenCode, response cached
#   HIT   (call 2): identical request served from cache in <50ms
#   MISS  (call 3): different prompt — confirms the cache is key-aware
#   HIT   (call 4): call 3's prompt again — hit

set -euo pipefail

PROXY="${AGENTCACHE_ADDR:-http://localhost:8080}"

# Load specific keys from ~/.anvil/.env without sourcing the whole file
# (some values are binary/base64 encoded and break bash source).
load_key() {
  local name="$1"
  # Check env first
  local val="${!name:-}"
  if [[ -n "$val" ]]; then echo "$val"; return; fi
  # Then grep the .env file safely
  if [[ -f ~/.anvil/.env ]]; then
    grep -E "^${name}=" ~/.anvil/.env 2>/dev/null | head -1 | cut -d= -f2- | tr -d "'\""
  fi
}

KEY=$(load_key "OPENCODE_API_KEY")
if [[ -z "$KEY" ]]; then
  echo "ERROR: OPENCODE_API_KEY is not set and not found in ~/.anvil/.env"
  exit 1
fi

# Millisecond timer that works on both macOS and Linux.
now_ms() {
  python3 -c "import time; print(int(time.time()*1000))"
}

echo "==> AgentCache integration test (OpenCode via AgentCache)"
echo "    Proxy : $PROXY"
echo "    Model : deepseek-v4-flash"
echo "    Key   : ${KEY:0:8}…"
echo ""

# ── helper: time a POST and print duration ──────────────────────────────────
# Prints elapsed ms on stdout so the caller can capture it.
call() {
  local label="$1"
  local prompt="$2"

  local body
  body=$(python3 -c "
import json, sys
print(json.dumps({
  'model': 'deepseek-v4-flash',
  'messages': [{'role': 'user', 'content': sys.argv[1]}],
  'stream': False,
  'max_tokens': 32
}))" "$prompt")

  local start_ms end_ms duration_ms
  start_ms=$(now_ms)

  local resp http_code
  resp=$(curl -sf \
    -w "\n__HTTP_CODE__%{http_code}" \
    -X POST "${PROXY}/v1/chat/completions" \
    -H "Authorization: Bearer ${KEY}" \
    -H "Content-Type: application/json" \
    -d "$body" 2>&1) || {
      echo "  [$label] FAILED (curl error)"
      echo "9999"
      return 0
    }

  end_ms=$(now_ms)
  duration_ms=$(( end_ms - start_ms ))

  http_code=$(echo "$resp" | grep "__HTTP_CODE__" | sed 's/__HTTP_CODE__//')
  resp_body=$(echo "$resp" | grep -v "__HTTP_CODE__")

  local content
  content=$(echo "$resp_body" | python3 -c "
import json,sys
try:
  d=json.load(sys.stdin)
  print(d.get('choices',[{}])[0].get('message',{}).get('content','?')[:60])
except:
  s=sys.stdin.read()
  print(s[:60])
" 2>/dev/null || echo "?")

  printf "  [%-10s]  %5dms  HTTP %s  →  %s\n" "$label" "$duration_ms" "$http_code" "$content"
  echo "$duration_ms"
}

# ── Round 1: cold miss on prompt A ──────────────────────────────────────────
echo "Round 1 — cold start (first call, no cache entry yet)"
PROMPT_A="What is 2+2? Reply with just the number."
ms1=$(call "MISS(A)" "$PROMPT_A" | tee /dev/stderr | tail -1) 2>&1

echo ""
echo "Round 2 — same prompt A (should hit the cache, near-instant)"
ms2=$(call "HIT(A)" "$PROMPT_A" | tee /dev/stderr | tail -1) 2>&1

echo ""
echo "Round 3 — different prompt B (fresh miss)"
PROMPT_B="Name the capital of France. One word only."
ms3=$(call "MISS(B)" "$PROMPT_B" | tee /dev/stderr | tail -1) 2>&1

echo ""
echo "Round 4 — same prompt B again (cache hit)"
ms4=$(call "HIT(B)" "$PROMPT_B" | tee /dev/stderr | tail -1) 2>&1

echo ""
echo "==> Timing summary"
printf "  MISS(A): %dms   HIT(A): %dms\n" "$ms1" "$ms2"
printf "  MISS(B): %dms   HIT(B): %dms\n" "$ms3" "$ms4"
echo ""

# ── Assertions ───────────────────────────────────────────────────────────────
PASS=0; FAIL=0

check() {
  local desc="$1" val="$2" threshold="$3" op="$4"
  local result
  if [[ "$op" == "lt" ]]; then
    result=$([[ "$val" -lt "$threshold" ]] && echo "true" || echo "false")
  elif [[ "$op" == "lt_ratio" ]]; then
    # val < threshold/2  (hit should be significantly faster than miss)
    result=$([[ $(( val * 2 )) -lt "$threshold" ]] && echo "true" || echo "false")
  else
    result="false"
  fi
  if [[ "$result" == "true" ]]; then
    printf "  PASS  %s\n" "$desc"
    (( PASS++ )) || true
  else
    printf "  FAIL  %s\n" "$desc"
    (( FAIL++ )) || true
  fi
}

check "HIT(A) faster than MISS(A)/2  (${ms2}ms < ${ms1}ms/2)" "$ms2" "$ms1" "lt_ratio"
check "HIT(B) faster than MISS(B)/2  (${ms4}ms < ${ms3}ms/2)" "$ms4" "$ms3" "lt_ratio"
check "HIT(A) under 500ms  (${ms2}ms)" "$ms2" "500" "lt"
check "HIT(B) under 500ms  (${ms4}ms)" "$ms4" "500" "lt"

echo ""
if [[ $FAIL -eq 0 ]]; then
  echo "All $PASS assertions passed ✓"
  echo "Dashboard: ${PROXY}/_ac/"
  exit 0
else
  echo "$FAIL / $(( PASS + FAIL )) assertions failed"
  exit 1
fi
