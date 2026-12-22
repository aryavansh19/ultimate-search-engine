# LinQ private staging

This entry point runs a separate single-worker staging service. It does not import
the production application or register analysis, embedding, shared-token or
administrative endpoints. Use this only for synthetic test libraries.

## Connect

The local endpoint is `http://127.0.0.1:55492/mcp`. The HTTPS test endpoint is
`https://mcp.trylinq.tech/mcp`. Paste the latter into the client's MCP server field.
The website's `/mcp` page only illustrates the tools. A browser GET to the server
is not an MCP connection. Keep the inbox, database and Auth API on loopback.

| Client | Pre-registered public client ID | Exact registered callback |
| --- | --- | --- |
| ChatGPT | `linq-stage-chatgpt` | `https://chatgpt.com/connector_platform_oauth_redirect` |
| Claude | `linq-stage-claude` | `https://claude.ai/api/mcp/auth_callback` |

Choose OAuth with a predefined client in [ChatGPT](https://developers.openai.com/plugins/deploy/connect-chatgpt)
or **Your own OAuth client** in [Claude](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp).
Use the corresponding ID above, no client secret, `library.read`, and PKCE S256.
Verify the displayed redirect URI matches exactly. The service advertises and
returns the issuer identifier per [OpenAI OAuth guidance](https://developers.openai.com/plugins/build/auth).
Do not add a wildcard or disable callback checks. Other client registration
methods are disabled. Account or workspace controls may restrict custom connectors.

Use the synthetic address `linq-tester@example.com` for the local sandbox.
Open [the local inbox](http://127.0.0.1:55490) on this computer for the newest
one-time code. No mail is delivered to the public internet. Enter it only on
the staging consent form and choose **Allow read access**. Connect the two
clients separately. This test identity has 10,000 sample bookmarks and two
collections. The addresses are sample URLs.

| Prompt | Tool to check |
| --- | --- |
| Find three starred design references in LinQ. | `search_bookmarks` |
| Show details and collection membership for the first result. | `get_bookmark` |
| Show the ten most recent saves, then the next page. | `list_bookmarks` |
| List my collections in LinQ. | `list_collections` |
| Open Reading and show its newest bookmarks. | `get_collection` |

## Test architecture

- Supabase Auth verifies one pre-provisioned email and immutable user ID via OTP.
  The app never takes a LinQ password. It closes the Supabase session after
  verification. The consent page discloses access before the user submits.
- The official MCP SDK handles discovery, authorization code validation, PKCE,
  token exchange and revocation. The staging adapter uses short-lived opaque
  credentials. It supports only two pre-registered clients. Tokens and pending
  sessions live in memory and are invalidated by process restart. Access tokens
  last up to ten minutes and rotating refresh tokens have a 24-hour absolute
  deadline. A new consent replaces the previous grant for that client.
- Each tool still reads through `linq_mcp_login` and verifies active grants.
  A separate role can issue and revoke staging grants only. Removing the
  personal-space mapping or disabling `linq_mcp.control` blocks data reads.
  The production resource-server JWT verifier is unchanged.
- Local Docker publishes ports only to `127.0.0.1`. PostgreSQL uses 55489,
  Mailpit uses 55490 and Supabase Auth uses 55491. The SDK server runs on
  55492. Do not use multiple workers, live data, production credentials or
  general-purpose accounts in this sandbox. Anyone with local access to the
  test mailbox can complete a login.

## Reproduce from the backend root

Use Python 3.11 with `requirements-mcp.txt` in an isolated environment.
Keep local secrets in the ignored `.venv` directory. Generate unique random
hex values for `LOCAL_DB_SECRET` and `LOCAL_AUTH_SECRET` in `.venv/local-stage.env`
before the first start. Do not keep copies in source control.

1. Start the test stack with `docker compose --env-file .venv/local-stage.env -f deploy/mcp/staging/compose.yaml up -d`.
2. For a new empty local stack only, run `python deploy/mcp/staging/local_setup.py`.
   It creates a confirmed synthetic tester, creates the isolated tables, runs
   the private-library migration, seeds samples and writes an ignored service
   configuration. The setup script targets literal loopback endpoints.
3. Set `PYTHONPATH` to `src` and run `python tests/staging/check_local.py`.
   This uses the actual local Supabase Auth server, a private mail catcher and
   Postgres. It simulates the two client registrations, without contacting
   ChatGPT or Claude. It rotates and revokes the test tokens. Avoid running it
   while another test session is active as it replaces existing test grants.
4. Start one worker with `python -m uvicorn linq_server.staging.app:create_app --factory --app-dir src --host 127.0.0.1 --port 55492 --env-file .venv/staging-service.env --no-access-log --no-proxy-headers`.
5. Run `python tests/staging/check_running.py` to exercise the running server
   with the official MCP client. This replaces and then revokes the test grants.
   Verify `/health`, `/.well-known/oauth-authorization-server` and
   `/.well-known/oauth-protected-resource/mcp`. An anonymous POST to `/mcp`
   should return 401. The uppercase route and `/v1/analyze` should return 404.
6. To suspend the lab, stop the dedicated Uvicorn process and run
   `docker compose --env-file .venv/local-stage.env -f deploy/mcp/staging/compose.yaml stop`.
   This keeps the local data for the next test.

## Named HTTPS tunnel

The existing `linq-mcp-preview` tunnel routes only the explicit paths in
[cloudflared.yml](cloudflared.yml). Keep the credentials and account certificate
in the Cloudflare directory outside Git. Use the existing tunnel and DNS record.
Do not recreate them, replace the zone's web records or expose the other ports.

To restart after the lab has been initialized, start Docker and the existing
stage containers first. Run the commands below from the backend root with the
MCP virtual environment active. Each process needs its own PowerShell window.
If using another checkout's existing lab, pass its ignored service env file by
absolute path. The origin override applies only to this worker.

```powershell
$env:STAGE_ORIGIN = 'https://mcp.trylinq.tech'
python -m uvicorn linq_server.staging.app:create_app --factory --app-dir src --host 127.0.0.1 --port 55493 --env-file .venv/staging-service.env --no-access-log --no-proxy-headers
```

```powershell
cloudflared tunnel --config deploy/mcp/staging/cloudflared.yml ingress validate
cloudflared tunnel --config deploy/mcp/staging/cloudflared.yml --no-autoupdate --protocol http2 run linq-mcp-preview
```

The public origin accepts only the local synthetic account and limits code
requests to one per minute. From this machine with `PYTHONPATH=src`, run
`python tests/staging/check_domain.py` while no client is using the lab.
It uses the local test inbox, simulates both OAuth clients over HTTPS, calls the
five tools with the MCP SDK and revokes each grant. It never follows callbacks
to the hosted clients. Testing replaces any existing grants for those clients.

Availability depends on the PC, Docker, the worker and the tunnel staying up.
To take the preview offline, stop only this tunnel process first, then the
worker bound to 55493. Stopping the processes leaves the DNS entry intact.
Do not reuse this single-user setup for public access.

## Hosted staging prerequisites

Only provision a **fresh** staging Supabase project and a **separate** Render
web service, with zero production secrets, no shared environment groups, no
database clone and no auto-deployment to any existing service. Budget approval
and authenticated access must be verified separately. The committed deployment
Blueprint and production build command are not used for staging.

- Configure Supabase email OTP with the `{{ .Token }}` template and create a
  verified, dedicated staging tester. No ordinary user signup occurs in the app.
- With a trusted staging migration owner, confirm an empty target and set the
  session values `linq.stage_confirmation` to `empty-library-only` and
  `linq.stage_subject` to the confirmed staging UUID. Run `000_empty_library.sql`,
  `../001_private_library.sql` and `002_seed.sql` in that order. Use the same
  session. Grant login to the two dedicated roles with separate generated
  passwords in a secret manager. Audit effective grants before testing.
- Set `STAGE_MODE=isolated`, `STAGE_ORIGIN` to the dedicated HTTPS
  `linq-mcp-staging…onrender.com` origin, `STAGE_SUPABASE_REF` to the new
  project reference, `STAGE_PUBLISHABLE_KEY`, `STAGE_TESTER`, `STAGE_SUBJECT`,
  and the private `STAGE_READER` and `STAGE_WRITER` PostgreSQL URIs for
  `linq_mcp_login` and `linq_stage_writer` respectively. The service validates
  the project reference against both database hosts. Verified TLS is required.
- Install `requirements-mcp.txt` and launch only the dedicated staging factory
  on Render's assigned port with access logging disabled. Check the registered
  callback and issuer on each actual client. A successful local simulation
  alone cannot establish that either hosted client is linked.
