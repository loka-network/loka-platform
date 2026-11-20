#!/usr/bin/env bash
# Issue, list and revoke keys for the model gateway. Run on the host the gateway runs on.
#
#   infra/deploy/gateway-key.sh new <name> [requests-per-minute] [parallel]
#   infra/deploy/gateway-key.sh list
#   infra/deploy/gateway-key.sh revoke <name>
#
# <name> is who the key is for (zhangsan, twin, org...). The key itself is printed once, by
# "new", and is not shown again: hand it over then. Lost keys are revoked and reissued.
#
# Defaults: 60 requests a minute, 4 at a time -- enough for a person or a tool, not enough for
# one batch job to take the GPU from everyone else. Give services more:
#   gateway-key.sh new twin 600 16
#
# The master key is read from infra/gateway.env and never printed.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
env_file="$here/gateway.env"
url="${GATEWAY_URL:-http://127.0.0.1:4000}"

[[ -f "$env_file" ]] || { echo "missing $env_file (copy gateway.env.example)" >&2; exit 1; }
master="$(grep -E '^LITELLM_MASTER_KEY=' "$env_file" | head -1 | cut -d= -f2-)"
[[ -n "$master" ]] || { echo "LITELLM_MASTER_KEY is empty in $env_file" >&2; exit 1; }

call() {  # call METHOD PATH [JSON]
  curl -sS --fail-with-body -X "$1" "$url$2" \
    -H "Authorization: Bearer $master" -H "Content-Type: application/json" \
    ${3:+-d "$3"}
}

usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

case "${1:-}" in
  new)
    name="${2:-}"; [[ -n "$name" ]] || usage
    rpm="${3:-60}"; parallel="${4:-4}"
    body=$(python3 -c 'import json,sys; print(json.dumps({"key_alias": sys.argv[1],
      "models": ["qwen3.5-9b"], "rpm_limit": int(sys.argv[2]),
      "max_parallel_requests": int(sys.argv[3]), "metadata": {"owner": sys.argv[1]}}))' \
      "$name" "$rpm" "$parallel")
    call POST /key/generate "$body" | python3 -c 'import json,sys
r = json.load(sys.stdin)
print("key for %s (shown once):" % r.get("key_alias"))
print(r["key"])'
    ;;
  list)
    call GET "/key/list?return_full_object=true&size=100" | python3 -c 'import json,sys
r = json.load(sys.stdin)
rows = r.get("keys", []) if isinstance(r, dict) else r
print("%-20s %8s %8s  %s" % ("name", "rpm", "parallel", "created"))
for k in rows:
    if not isinstance(k, dict):
        continue
    print("%-20s %8s %8s  %s" % (k.get("key_alias") or "-", k.get("rpm_limit") or "-",
          k.get("max_parallel_requests") or "-", str(k.get("created_at") or "")[:19]))
print("usage per key (requests, tokens): the Usage page at /ui")'
    ;;
  revoke)
    name="${2:-}"; [[ -n "$name" ]] || usage
    body=$(python3 -c 'import json,sys; print(json.dumps({"key_aliases": [sys.argv[1]]}))' "$name")
    call POST /key/delete "$body" >/dev/null && echo "revoked: $name"
    ;;
  *) usage ;;
esac
