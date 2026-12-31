# Loka Twin Open Platform — OAuth 2.0 & Partner Integration Guide

This guide explains how external apps (starting with **LokaWorld**, and future ecosystem apps like **LokaLab**) connect a user's Loka Twin even when both apps use completely independent Privy / user accounts.

## 1. Pre-Registered Client Config (Server `twin.env`)
Set these environment variables on the Twin server (`~/loka-platform/infra/twin.env`):
```env
LOKA_OPEN_LOKAWORLD_SECRET=<strong-shared-secret>
# Optional comma-separated extra callback URLs:
LOKA_OPEN_LOKAWORLD_REDIRECT_URIS=https://lokaworld.vercel.app/api/auth/twin/callback,https://world.loka.global/api/auth/twin/callback
```
Additional apps can be registered dynamically without code changes via `LOKA_OPEN_CLIENTS_JSON`.

## 2. OAuth 2.0 Authorization Flow

### Step A — Redirect User to LokaChat Consent Page
```text
https://chat.loka.global/oauth/authorize
  ?client_id=lokaworld
  &redirect_uri=https%3A%2F%2Flokaworld.vercel.app%2Fapi%2Fauth%2Ftwin%2Fcallback
  &scope=twin:profile+twin:context:read+twin:events:write
  &state=<csrf-random-state>
```
- If the user has no Loka Twin account yet, they sign in with Privy (Google / GitHub / Email), a Twin is auto-provisioned, and a 10-second optional intro box is shown before approving.
- On approval, LokaChat redirects back to:
  `redirect_uri?code=loka_code_...&state=<csrf-random-state>`

### Step B — Exchange `code` for Tokens (Server-to-Server)
```bash
curl -X POST https://chat.loka.global/api/twin/v1/open/oauth/token \
  -H "Content-Type: application/json" \
  -d '{
    "grant_type": "authorization_code",
    "client_id": "lokaworld",
    "client_secret": "<LOKA_OPEN_LOKAWORLD_SECRET>",
    "code": "loka_code_...",
    "redirect_uri": "https://lokaworld.vercel.app/api/auth/twin/callback"
  }'
```
Response:
```json
{
  "token_type": "Bearer",
  "access_token": "loka_at_...",
  "refresh_token": "loka_rt_...",
  "expires_in": 3600,
  "scope": "twin:profile twin:context:read twin:events:write",
  "twin_id": "twin_...",
  "grant_id": "gr_..."
}
```
Store `access_token`, `refresh_token`, and `twin_id` on the partner user record (e.g. LokaWorld `users.meta.loka_twin`).

### Step C — Refresh Expired Access Token
```bash
curl -X POST https://chat.loka.global/api/twin/v1/open/oauth/token \
  -H "Content-Type: application/json" \
  -d '{
    "grant_type": "refresh_token",
    "client_id": "lokaworld",
    "client_secret": "<LOKA_OPEN_LOKAWORLD_SECRET>",
    "refresh_token": "loka_rt_..."
  }'
```

## 3. Scoped Twin APIs

### 1) Public Twin Profile (`scope: twin:profile`)
```bash
curl https://chat.loka.global/api/twin/v1/open/twin/profile \
  -H "Authorization: Bearer loka_at_..."
```

### 2) Topic-Scoped Persona & 15D Memory Summary (`scope: twin:context:read`)
Use this before starting a LokaWorld simulation to inject the user's Twin as `#0` anchor agent. Raw private emails and contact details are **never** exposed.
```bash
curl -X POST https://chat.loka.global/api/twin/v1/open/twin/context \
  -H "Authorization: Bearer loka_at_..." \
  -H "Content-Type: application/json" \
  -d '{"topic": "FP8 inference marketplace launch and institutional buyer reaction", "max_memories": 8}'
```
Returns `display_name`, `role`, `about`, `memory_snippets[]`, `boundaries[]`, and a ready-to-use `persona_prompt`.

### 3) Write Simulation Insights Back to 15D Memory (`scope: twin:events:write`)
Call when a LokaWorld simulation finishes so the user's Twin remembers the outcome:
```bash
curl -X POST https://chat.loka.global/api/twin/v1/open/twin/events \
  -H "Authorization: Bearer loka_at_..." \
  -H "Content-Type: application/json" \
  -d '{
    "event_type": "simulation_report",
    "title": "FP8 PoUW Market Simulation",
    "summary": "Simulated 120 agents across buyers, investors, and competitors...",
    "takeaways": ["Buyers demanded audited latency benchmarks first", "Seed VCs preferred usage-based pricing"],
    "source_url": "https://lokaworld.vercel.app/project/proj_123"
  }'
```

### 4) Revoke Access
```bash
curl -X POST https://chat.loka.global/api/twin/v1/open/oauth/revoke \
  -H "Content-Type: application/json" \
  -d '{"client_id": "lokaworld", "client_secret": "<LOKA_OPEN_LOKAWORLD_SECRET>", "token": "loka_rt_..."}'
```
Users can also revoke access anytime in **LokaChat → Personalize → Authorized external apps**.

## 4. Repeated Events
Put a stable id in `metadata.event_id` when an event may be sent again after a lost answer. The same app and Twin can store one id only once; a repeat returns `"duplicate": true`.

## 5. Loka Exchange (`twin:trade:read`, `twin:trade:order`)
Only the exchange client is given these scopes. They are not part of the defaults.
- The Twin's chat tools `exchange_portfolio` and `exchange_order` call the exchange with `LOKA_EXCHANGE_SERVICE_KEY` and the id of the grant the user gave the exchange.
- The exchange decides whether an order waits for the user or fits the automatic limits the user set there. LokaChat cannot confirm orders or change limits.
- Trading records from the exchange are not written to the 15D memory, so `twin:context:read` never returns them to other apps.
