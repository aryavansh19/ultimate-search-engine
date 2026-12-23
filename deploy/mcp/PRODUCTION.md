# LinQ production connector

This ASGI service runs on its own Render web service. It has no enrichment keys,
shared API tokens, Supabase admin key, or direct access to the app's tables.
It does not import the production enrichment service. The local example server
and its credentials must never be used in this deployment.

## Connect an account

Use the HTTPS origin advertised by the service and append `/mcp`, in lowercase.
The example page at `https://trylinq.tech/mcp` is separate from the server.
Use OAuth with a public client, no client secret, PKCE S256 and `library.read`.
Check the issuer and match the callback selected for each authorization.

In Codex, add `linq-bookmark` under Settings → MCP servers. Select Streamable
HTTP, use `https://mcp.trylinq.tech/mcp`, leave tokens and headers empty,
save and select Authenticate. Keep the default callback settings. Codex uses
its [official public client metadata](https://chatgpt.com/oauth/codex/client.json).
The connector pins that client ID and accepts only HTTP loopback callbacks
on 127.0.0.1 or localhost with an explicit port and the exact `/callback` path.
It does not fetch user-supplied metadata or enable open registration.

For ChatGPT and Claude, use the following pre-registered clients.

| Client | Client ID | Redirect |
| --- | --- | --- |
| ChatGPT | `linq-chatgpt` | `https://chatgpt.com/connector_platform_oauth_redirect` |
| Claude | `linq-claude` | `https://claude.ai/api/mcp/auth_callback` |

1. In [ChatGPT](https://developers.openai.com/plugins/deploy/connect-chatgpt), create a custom app with the server URL and predefined OAuth client.
   In [Claude](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp), add a custom connector and choose **Your own OAuth client**.
   Host plans and workspace settings can limit these options.
2. Sign in to the existing LinQ account on the connector origin. Passwordless
   sign-in requires a Supabase mail template including the one-time code.
   Accounts with a LinQ password can also use that password. Do not enter a
   Google or Apple password. Additional authentication factors are unsupported
   and fail closed. The connector does not create accounts or retain passwords,
   OTP values, or Supabase sessions. It ends only the session used to sign in.
3. Check the displayed account and the assistant requesting access. Approve
   read access or cancel. Sign in again to disconnect all connections for
   this assistant. The revocation endpoint revokes only the presented grant.
4. Try finding a starred link, opening its details, listing recent saves,
   listing collections, then opening one collection. Disconnect and verify
   that subsequent access prompts for approval. Previously returned results
   can remain in the assistant's chat history.

## Operating boundaries

Each read requires a live grant, the matching user and client, and the global
switch. Each installation has an independent grant. Old approvals remain
limited to Personal. A new approval includes eligible named private spaces.
The user must be the creator and sole owner, with no other members, invitations,
invite links or recorded membership changes. A membership trigger permanently
blocks a mapped space if another member joins. The views recheck these rules
on reads. Bookmarks must match the user as both owner and author. Hidden saves,
trash, notes, shared content and unsynced data are excluded.

Paged results include total_count for all matches before the cursor and limit.
Each request counts and reads the same visible rows. Newer saves are excluded
by the cursor timestamp. Deletions and changes in access can reduce later totals.
Access lasts at most ten minutes, refresh is single-use, and reapproval is
required within 90 days. Refresh and authorization codes are stored as hashes.

## Deployment

- Apply pending files from `supabase/migrations/` once in timestamp order after verifying
  the production project. Do not apply the local staging migrations or seed.
  Apply the Codex callback migration after independent connections and before
  deploying the Codex revision. Never recreate the old unique index
  while multiple grants exist. To pause, use the emergency switch below.
  Keep this schema outside the Data API. The initial migration creates non-login
  roles and a disabled switch. Provision distinct login credentials for
  `linq_mcp_login` and `linq_mcp_oauth` in a secret manager. Check their
  effective privileges and TLS connections before activation.
- Set `LINQ_CONNECTOR_CONFIG` privately to JSON containing `reader` and
  `writer` PostgreSQL URLs, `publishable` for Supabase Auth, and `key` for
  Fernet cursors and keyed fingerprints. Never print this variable.
- Use `pip install -r requirements-connector.txt` and
  `uvicorn linq_server.connector.app:create_app --factory --app-dir src --host 0.0.0.0 --port $PORT --no-access-log --no-proxy-headers`.
  Check `/health`, both OAuth metadata routes, anonymous 401, cancellation
  and rejection of an invalid redirect before allowing real account access.
- The origin defaults to Render's assigned HTTPS hostname. Only switch
  `LINQ_CONNECTOR_HOST` to `mcp.trylinq.tech` after custom DNS and TLS are
  verified. Revoke outstanding grants and require new consent at cutover.
  Never forward real credentials through the sample tunnel.
- Emergency shutdown uses `update linq_mcp.control set enabled=false` from
  the trusted SQL editor. Stop only this service if necessary. Revoke grants
  before resuming after an incident. Leave the database intact.
- The free Render service shares its workspace's free hours and can cold start.
  Monitor capacity and auth mail delivery. Timeouts and account restrictions
  should return errors without exposing backend diagnostics or client content.

## Isolated verification

Use an empty loopback-only PostgreSQL 16 container named
`linq-mcp-connector-test` with the label `linq.disposable=connector-integration`.
Map only `127.0.0.1:55495` to port 5432. Set a fresh POSTGRES_PASSWORD in the
ignored `.venv/connector-lab.env` file and start with that env file.
With `PYTHONPATH=src` run `python tests/connector/check_isolation.py`.
The script uses real PostgreSQL and simulated Auth responses. It exercises two
accounts and three registrations, including the emergency switch, revocation,
cross-account ID and cursor rejection, OTP and password consent, and restart.
It never connects to the production database or follows assistant callbacks.

## LinQ Bookmarks public release

Apply the app settings migration `supabase/migrations/20261223054000_connector_settings.sql`
after the previous connector migrations. It adds two authenticated RPCs in
`public` and keeps `linq_mcp` private. Both bind the expected account to
`auth.uid()`. The list returns distinct client IDs with unexpired grants.
Disconnect cancels identified pending flows, outstanding codes and all grants
for the selected assistant on that account. Already delivered results stay in
the host. Recheck the list after disconnect. Roll out the website before iOS.

In the isolated environment above, run `PYTHONPATH=src python tests/connector/check_scale.py`
to exercise 100, 1,000 and 10,000 synthetic rows. Each output line gives the
added row count, query, result count and elapsed milliseconds. Use a fresh
disposable database after changing migrations. The login responses are mocked.

From `deploy/mcp/distribution` run `python3 preflight.py` after deployment.
It checks public URLs and metadata without a token. It cannot verify delivery
of mail or real host consent. Use `python3 package.py /path/to/new.zip` for
the OpenAI remote plugin. The package excludes the registry descriptor,
reviewer credentials, private code, database files and service configuration.
Submit `server.json` separately after verifying the domain. The Claude single
connector uses the remote URL directly. Confirm the publisher name, privacy
effective date, availability, review recording and callback addresses at launch.

Roll back connector code independently. To withdraw iOS management, first
withdraw the affected app build, then revoke execute on both functions from
`authenticated`. The existing consent page can still revoke access. Keep
authorization records and the original migrations intact.

To inspect a bounded log window locally, pipe it to `python3 distribution/metrics.py`
from this directory. Uvicorn’s info-level application logger carries the tool
name, fixed outcome and milliseconds. Keep access logs disabled. The report
counts validated calls and rate-limited requests separately. It excludes connection
setup and transport failures. Use provider monitoring for uptime, database
capacity and HTTP errors. It does not count people or measure retention.
