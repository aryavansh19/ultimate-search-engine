# LinQ MCP pilot

This is an optional OAuth resource server in the existing FastAPI application. Its only MCP endpoint is **`POST /mcp`**. The uppercase path is unsupported. The normal Render build, health check and existing enrichment routes stay unchanged. There is no automatic database migration, new listener, enrichment request, model call or hosted login UI in this branch.

| Tool | Input | Output |
| --- | --- | --- |
| `search_bookmarks` | `query` and optional filters | Ranked title or domain matches |
| `get_bookmark` | `bookmark_id` | One bookmark and up to ten personal collection references |
| `list_bookmarks` | Optional filters | Most recent saves first |
| `list_collections` | Optional `name_prefix` | Personal collections in name order |
| `get_collection` | `collection_id` | One collection and its most recent bookmarks |

Browse and search support `starred`, `domain`, `collection_id`, `saved_from` inclusive and `saved_before` exclusive. Send ISO timestamps with a timezone. Pages default to 10 and allow up to 25 items. Reuse the same filters with `next_cursor` for the next page. Cursors expire after 15 minutes and are bound to the subject, client, grant, tool and filters. Results can change as records are edited.

Only synced personal bookmarks are eligible. Collection membership requires agreement between the bookmark and collection sync fields. One-sided links are omitted. No notes, enrichment fields, tags, thumbnails or shared spaces are queried. Incomplete enrichment never blocks a result. Links are filtered and stripped of query strings except for approved YouTube video IDs. The server never fetches a link. Titles and URLs remain user content, which can contain sensitive information. Include that in consent and review destination filtering before allowing real libraries.

## Reproduce locally

Use Python 3.11 with two isolated virtual environments. Run these commands from the backend root, with `src` on `PYTHONPATH`. The optional test suite starts a temporary loopback PostgreSQL cluster with synthetic data. No live credentials are required.

| Environment | Install | Checks |
| --- | --- | --- |
| Production defaults | `python -m pip install -r requirements.txt` | `python -m unittest discover -s tests` |
| Optional build | `python -m pip install -r requirements-mcp.txt` then `python -m pip install pgserver==0.1.4` for testing only | Run the default suite and `python -m unittest discover -s tests/mcp -v` |

The [official Python SDK](https://github.com/modelcontextprotocol/python-sdk/releases/tag/v2.4.0) needs a newer Pydantic. Only the optional build selects that version. Do not install both manifests into the same environment. Revalidate SDK security patches, the dependency check and both suites before any rollout. The endpoint uses SDK-managed stateless Streamable HTTP with JSON responses. It advertises tools only. Tests cover both the 2025-11-25 handshake and 2026-07-28 request envelope.

## Private staging setup

1. Use a disposable database clone with **synthetic rows** and a separately authorized staging deployment. Confirm the database conventions for ownership, soft deletion, UTC dates and synced collection IDs. Review existing grants, functions executable by `PUBLIC` and RLS in the target database. Never point a test harness at production.
2. Review `001_private_library.sql`. It creates an initially disabled private schema, an unprivileged role with login disabled, private grant and space mappings, and security-barrier views. Views run under the migration owner's privileges. Their explicit predicates are part of the authorization boundary. Use a trusted owner, keep this schema out of PostgREST and verify direct access to base tables and privileged functions is denied for `linq_mcp_login`. Default-deny any additional permissions. Provision this dedicated login using the staging secret manager and verified TLS.
3. Provision only verified personal space IDs. Never infer these from a name, owner or member count. Current additional members block reads immediately. Before allowing real accounts, integrate permanent mapping removal with the share transition so a previously shared space cannot silently regain eligibility. Deleting its mapping cascades to the corresponding grants. Validate collection move, delete, restore and mixed-device parity for the pilot.
4. Connect a trusted [OAuth issuer](https://modelcontextprotocol.io/specification/latest/basic/authorization) using existing LinQ identity, exact redirects, authorization code with PKCE, per-client consent and revocation. Configure its trusted grant writer to create a unique `linq_mcp.grants` row with the verified user, OAuth client, permission, consent version and random grant UUID. Revoke the old row before reapproval. Set `revoked_at` when disconnected and revoke refresh tokens at the issuer. The read role cannot manage these records.
5. Require short-lived signed access tokens with `kid`, RS256 or ES256, exact `iss`, a single `aud` equal to the public HTTPS URL ending in `/mcp`, `sub` as the existing LinQ UUID, `client_id`, `grant_id`, `scope` containing `library.read`, `iat` and `exp` within ten minutes of issuance. Standard Supabase app tokens and the existing API token cannot authorize this endpoint. Verify MCP tokens are rejected by other APIs. The external issuer, web consent, refresh and trusted grant writer must be provisioned before connecting real clients.
6. Use the optional install manifest with the existing start command. Set the variables below only in staging. Explicitly enable the private `linq_mcp.control` row after the data and grant checks pass. Verify discovery at `/.well-known/oauth-protected-resource/mcp`. Test [ChatGPT](https://developers.openai.com/plugins/deploy/connect-chatgpt) and [Claude](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) with separate approved accounts. Confirm all five tools, denial, reconnect and revocation on both.

| Setting | Value |
| --- | --- |
| `LINQ_MCP_ENABLED` | Exactly `1` to mount the routes. Defaults off. |
| `LINQ_MCP_ORIGIN` | Public HTTPS origin without a trailing slash or path |
| `LINQ_MCP_ISSUER` and `LINQ_MCP_JWKS_URL` | Fixed trusted HTTPS issuer and signing-key endpoint |
| `LINQ_MCP_CLIENT_IDS` | Comma-separated allowed OAuth client identifiers |
| `LINQ_MCP_DATABASE_URL` | Private PostgreSQL URI with `linq_mcp_login`, verified TLS and no query parameters |
| `LINQ_MCP_CURSOR_KEY` | Secret Fernet key shared by replicas. Rotation invalidates outstanding cursors. |
| `LINQ_MCP_ORIGINS` | Optional comma-separated approved browser origins. Server clients omit Origin. Existing browser CORS rules are unchanged. |

## Capacity and rollback

- Each worker allows four database connections, up to two concurrent requests per grant and 60 authenticated requests per user per minute. Limits are per worker. Enforce shared quotas and unauthenticated request limits at the gateway before scaling to multiple workers. Reserve connection capacity for enrichment and sync. Measure pool waits and cold TLS setup separately.
- The query ranks exact, substring, multi-term text and domain matches. Inspect staging plans and existing indexes before adding any index. Start by checking visible rows ordered by user, space, creation time and ID. Benchmark common and rare terms, the two-sided membership check and high-cardinality libraries with concurrent enrichment. No production latency guarantee follows from local fixtures.
- For an immediate stop set `linq_mcp.control.enabled` false with a privileged operator connection. Subsequent library reads fail closed across workers. In-flight reads use their existing transaction snapshot. Revoke affected grants and remove `LINQ_MCP_ENABLED` to unmount the endpoint on restart. Restore the default dependency manifest if necessary. Preserve application data.
- Never log bearer tokens, request bodies, library content or query arguments. This module logs tool name, coarse outcome, duration and exception class only. Verify platform access logs, trace collection and database logging before launch.
