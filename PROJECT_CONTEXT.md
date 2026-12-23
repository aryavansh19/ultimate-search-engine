# Collection suggestion handoff — 2026-11-03

Work belongs to `deploy/render`, based on `9ef14cb`. The user explicitly selected this
Render deployment branch; do not move this change to `main` or merge branches implicitly.

The LinQ HTTP entry point is `src/linq_server/main.py`, with response contracts in
`models.py`. Optional `suggest_collection: true` requests now read the verified Supabase
user's existing collection IDs/names using their JWT and the matching project's public
key. `collections.py` performs the bounded owner-scoped lookup and a separate Gemini
text classification of the enrichment. It returns an existing ID/name or an explicit
no-match/unavailable state. It never creates collections or writes to Supabase.

Keep personal collection choices outside the shared content enrichment cache. Reuse
the current enrichment models/quota governor, but do not re-upload or reanalyze media
just to choose a collection. Shared development tokens cannot request personal data.

Configure `LINQ_SUPABASE_PUBLISHABLE_KEYS` in Render as documented in README. No key
values, browser sessions, cookies, or local `.env` files should be committed. Existing
clients remain compatible and do not invoke classification until they send the flag.

Outstanding client integration: decode `collection_suggestion`, persist/apply an Auto
assignment through normal sync, and preserve manual choices, account boundaries, and
bookmark/collection deletion checks. Durable server jobs are not included; the existing
HTTP endpoint remains synchronous. No iOS source or database schema was modified.

Verification: all 57 tests in the repository's offline unittest suite passed, including
21 collection lookup/selection/endpoint checks with mocked Supabase/Gemini transports.
Python compilation and whitespace checks passed. No live user session, paid model
invocation, live database change, or deployed
Render verification is part of these checks. The current checkout is isolated from the
older local backend checkout and its independent worktree.

## 2026-12-22 — Optional LinQ MCP backend

Branch `codex/linq-mcp` starts at `deploy/render` commit `4809f57`. Only the
lowercase `/mcp` route is supported. See [the pilot guide](deploy/mcp/README.md).
The opt-in build uses `requirements-mcp.txt` and `src/linq_server/mcp_api/`.
Existing Render settings and the default requirements file are unchanged.
The MCP flag is off by default. The SQL is a manual staging prerequisite
with a separate database read switch that also defaults off.

Local checks cover the default suite in both environments, the five tool
contracts, OAuth access-token validation, disposable Postgres isolation,
revocation, paging and mixed mocked enrichment requests. No live deployment,
database setup or account linking was performed. Before real users, verify
the issuer and consent integration, grant lifecycle, permanent removal of
shared mappings, sync parity, gateway limits, live client behavior and load.

## 2026-12-22 — Isolated MCP staging

The `codex/linq-mcp-staging` worktree is based on the MCP branch at `85c8847`.
See [the staging guide](deploy/mcp/staging/README.md). The staging entry point
uses the official MCP OAuth SDK with pre-registered public clients, Supabase
Auth email codes, explicit consent and separate, single-worker opaque tokens.
The Docker lab uses a local-only mail catcher, a synthetic account and 10,000
example saves. Local credentials and service state must stay outside Git.
The private view expands each collection's member list once per query.

Both client registrations passed the full local OAuth flow including cancellation,
PKCE, token rotation and revocation. The official MCP client also completed all
five tools against the running HTTP endpoint. No hosted client connection or
production database access is implied by those checks. Keep this staging entry
point separate from the existing Render enrichment application.

## 2026-12-22 — Named MCP test endpoint

The `codex/linq-mcp-domain` branch includes the staging source above and
the isolated `https://mcp.trylinq.tech/mcp` endpoint. See the
[tunnel runbook](deploy/mcp/staging/README.md#named-https-tunnel). The worker
binds to 127.0.0.1:55493. The separate loopback worker remains on 55492.
Both use the same sample library. The LinQWebsite branch `codex/linq-mcp-page`
has a static examples page at `/mcp` without sign-in or server calls.

Both test registrations passed discovery, consent, the five SDK tool calls
and revocation through the HTTPS tunnel. The test left zero active grants
and zero Auth sessions. Actual ChatGPT and Claude UI connections, production
data access and general availability remain outside this verification.

## 2026-12-22 — Isolated production connector

Branch `codex/linq-mcp-production` starts from `deploy/render` at `2aa7535`.
The standalone factory, consent and OAuth provider are in
`src/linq_server/connector/`. See [the release guide](deploy/mcp/PRODUCTION.md)
for the disabled-by-default migration, account boundaries and rollback.
The package defers importing enrichment until its public export is requested.
The enrichment build, credentials, API routes and service configuration stay
unchanged. The separate connector uses only `requirements-connector.txt`.

An isolated PostgreSQL test verified the five tools with two accounts and both
client registrations, including access denial across users and after sharing,
revocation, and restart. Supabase sign-in responses in that test were simulated.
Live sign-in and hosted client consent need their own verification.

## Browser login origin

The production MCP service uses https://mcp.trylinq.tech/mcp on its own
Render service. Edge sent a null Origin on form submission when the login
page used no-referrer. The connector now sets same-origin on successful
/connect pages and keeps no-referrer on redirects and all other routes.
The exact Origin and CSRF checks remain mandatory. The connector suite
covers the policies and rejected origins. A loopback Edge test exercised
both clients through cancellation and consent with simulated Supabase
sign-in. Real email delivery and account linking need a user sign-in.

## Independent MCP connections

The connector now issues an independent grant per authorization and keeps
older consent limited to Personal. New approvals cover eligible private
spaces. See deploy/mcp/PRODUCTION.md for migration and revocation behavior.
The five tools retain their inputs. Paged outputs include total_count.
Local PostgreSQL and Edge tests use simulated sign-in. Verify live client
connections separately. The enrichment branch needs no changes.

## Codex desktop sign-in

The standalone connector allows the pinned Codex metadata client alongside
the two existing web clients. See deploy/mcp/PRODUCTION.md for setup and
migration order. Pending flows and codes bind the exact native callback.
Codex CLI 0.153.4 completed local OAuth and discovered all five tools with
synthetic sign-in. The three-client isolation suite covers callback changes,
issuers, token rotation and revocation. No iOS or enrichment changes.

## MCP browser sign-in

The standalone connector serves the sign-in and permission screens from
`src/linq_server/connector/consent.py` at `/connect`. Its stylesheet, Geist font,
meadow background and client icons are local to `/connect/assets`. Start a
connection from a supported client to preview it. A direct visit without
a pending flow shows the expired screen. The local PostgreSQL isolation suite
and Edge browser checks use synthetic accounts and simulated Supabase Auth.
