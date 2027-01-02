"""Consent for existing accounts only. Supabase sessions never leave this service."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import logging
import re
import secrets
from urllib.parse import urlencode
from uuid import UUID

import httpx
from starlette.responses import HTMLResponse, RedirectResponse, Response

from .provider import CLIENTS, callback_for, digest

log = logging.getLogger("linq.connector.consent")
COOKIE = "__Host-linq-flow"


def page(title, body="", status=200, *, client=None):
    title = html.escape(title)
    pair = ""
    icons = {"Claude": "claude.ico", "ChatGPT": "openai.png", "Codex": "openai.png"}
    if client and client in icons:
        icon = icons[client]
        pair = f"""
        <span class="bridge">
          <svg viewBox="0 0 24 24"><path d="M9 15l6-6M7.5 10.5 5 13a4.24 4.24 0 0 0 6 6l2.5-2.5m-3-9L13 5a4.24 4.24 0 0 1 6 6l-2.5 2.5"/></svg>
        </span>
        <span class="partner"><img src="/connect/assets/{icon}" width="32" height="32" alt=""></span>"""
    cancel = (
        '<button form="connection" name="action" value="cancel" formnovalidate>Cancel</button>'
        if client
        else "<span>LinQ</span>"
    )
    if not body and status >= 400:
        body = "<p>Return to your assistant and start the connection again.</p>"
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · LinQ</title>
<link rel="icon" href="/connect/assets/linq-icon.png">
<link rel="stylesheet" href="/connect/assets/connect.css">
</head><body>
<main>
  <div class="content">
    <div class="identity" aria-hidden="true">
      <img class="logo" src="/connect/assets/linq-icon.png" width="52" height="52" alt="">{pair}
    </div>
    <h1>{title}</h1>{body}
  </div>
  <footer>{cancel}
    <nav aria-label="LinQ resources">
      <a href="https://trylinq.tech/privacy/" target="_blank" rel="noopener noreferrer">Privacy policy</a>
      <a href="https://trylinq.tech/support/" target="_blank" rel="noopener noreferrer">Support</a>
    </nav>
  </footer>
</main>
</body></html>""",
        status_code=status,
    )


def keyed(state, value):
    return hmac.digest(state.key, value.encode(), "sha256")


async def allowed(pool, bucket, count, seconds):
    value = await pool.fetchval(
        """insert into linq_mcp.limits as l(bucket,hits,until_at)
           values ($1,1,now()+$2*interval '1 second')
           on conflict (bucket) do update set hits=case when l.until_at<=now() then 1 else l.hits+1 end,
             until_at=case when l.until_at<=now() then excluded.until_at else l.until_at end
           returning hits""",
        bucket,
        float(seconds),
    )
    return value <= count


def finish(flow, **params):
    url = callback_for(flow)
    reply = RedirectResponse(
        url + "?" + urlencode(dict(params, state=flow["state"])), 303
    )
    reply.delete_cookie(COOKIE, path="/", secure=True, httponly=True, samesite="lax")
    return reply


def expired():
    return page("Connection expired", "<p>Start again from your assistant.</p>", 400)


def form(flow, csrf, message="", email="", *, password_mode=False, premium_allowed=True):
    name = html.escape(CLIENTS[flow["client_id"]][0])
    address = html.escape(email, quote=True)
    email_field = f"""
        <label for="email">LinQ email</label>
        <div class="field">
          <svg aria-hidden="true" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="3"/>
            <path d="m4 7 7 5a1.8 1.8 0 0 0 2 0l7-5"/></svg>
          <input id="email" type="email" name="email" value="{address}" autocomplete="email"
            required maxlength="254" placeholder="you@example.com">
        </div>"""
    if flow["email_hash"] is None:
        title = f"Connect {name} to LinQ"
        intro = f"Sign in to review {name}’s request for read-only access to your bookmarks."
        body = f"""<details class="help">
          <summary>Signed up with Google or Apple?</summary>
          <p>Enter your Google or Apple email to receive a sign-in code. If you chose Hide My Email with Apple, use the relay address shown in LinQ.</p>
        </details>{email_field}"""
        if password_mode:
            body += """
            <label for="password">Password</label>
            <input id="password" type="password" name="password" autocomplete="current-password"
                placeholder="Your LinQ password" maxlength="256" required>
            <button name="action" value="password">Sign in</button>
            <button class="secondary" name="action" value="show_code" formnovalidate>Use a sign-in code instead</button>"""
        else:
            body += """
            <button name="action" value="send">Send a sign-in code
              <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M4 12h16m-6-6 6 6-6 6"/></svg>
            </button>
            <button class="secondary" name="action" value="google" formnovalidate>
              <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M21 12.2c0-.7-.1-1.4-.2-2H12v3.8h5a4.3 4.3 0 0 1-1.9 2.8v2.3h3.1c1.8-1.7 2.8-4.1 2.8-6.9z"/><path d="M12 21c2.5 0 4.6-.8 6.2-2.2l-3.1-2.3c-.8.6-1.9.9-3.1.9-2.4 0-4.4-1.6-5.1-3.8H3.7v2.4A9 9 0 0 0 12 21z"/><path d="M6.9 13.6a5.4 5.4 0 0 1 0-3.2V8H3.7a9 9 0 0 0 0 8l3.2-2.4z"/><path d="M12 6.6c1.4 0 2.6.5 3.6 1.4l2.7-2.7A9 9 0 0 0 3.7 8l3.2 2.4c.7-2.2 2.7-3.8 5.1-3.8z"/></svg>
              Continue with Google
            </button>
            <button class="secondary" name="action" value="apple" formnovalidate>
              <svg aria-hidden="true" viewBox="0 0 24 24"><path fill="currentColor" stroke="none" d="M16.4 12.7c0-2.1 1.7-3.1 1.8-3.2-1-1.4-2.5-1.6-3-1.7-1.3-.1-2.5.8-3.2.8s-1.7-.8-2.7-.7c-1.4 0-2.7.8-3.4 2.1-1.5 2.5-.4 6.2 1 8.2.7 1 1.5 2.1 2.6 2 1 0 1.4-.7 2.7-.7s1.6.7 2.7.7c1.1 0 1.8-1 2.5-2 .8-1.1 1.1-2.2 1.1-2.3-.1 0-2.1-.8-2.1-3.2zM14.3 6.3c.6-.7 1-1.7.9-2.7-.9 0-1.9.6-2.5 1.3-.6.6-1 1.6-.9 2.6 1 .1 1.9-.5 2.5-1.2z"/></svg>
              Continue with Apple
            </button>
            <button class="secondary" name="action" value="show_password" formnovalidate>
              <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M14 14a5.5 5.5 0 1 0-4-4l-7 7v4h4v-3h3v-2z"/>
                <circle cx="16" cy="8" r="1"/></svg>
              Use a password instead
            </button>"""
    elif flow["user_id"] is None:
        title = "Check your email"
        intro = "If your email is registered with LinQ, you’ll receive a sign-in code."
        body = f"""{email_field}
        <label for="code">One-time code</label>
        <input id="code" name="code" inputmode="numeric" autocomplete="one-time-code"
          aria-describedby="code-help" maxlength="10" pattern="[0-9]{{6,10}}" required>
        <p id="code-help">Never share this code with {name} or anyone else.</p>
        <button name="action" value="verify">Verify email</button>"""
    elif not premium_allowed:
        title = "LinQ Premium required"
        intro = (
            f"Signed in as <strong>{address}</strong>" if email else "Signed in to LinQ"
        )
        body = f"""
        <div class="permissions">
          <h2>AI assistant access is included in LinQ Premium</h2>
          <p>Upgrade in the LinQ app to let {name} search and read your private bookmarks.
          No access has been granted.</p>
        </div>
        <button class="secondary" name="action" value="cancel" formnovalidate>Back to {name}</button>
        <details class="manage"><summary>Manage existing connections</summary>
          <p>Your other connections stay active. Disconnecting ends all {name} connections.
          Previous conversations may retain results.</p>
          <button name="action" value="disconnect">Disconnect all {name} connections</button>
        </details>"""
    else:
        title = f"Allow {name} to read your bookmarks?"
        intro = (
            f"Signed in as <strong>{address}</strong>" if email else "Signed in to LinQ"
        )
        body = f"""
        <div class="permissions">
          <h2>Read-only access for up to 90 days</h2>
          <p>{name} can read titles, AI summaries, tags, links, dates, stars and collections in eligible private spaces
          you created and own alone, including custom spaces.</p>
          <p>Notes, hidden saves, trash and spaces with invitations or a history of sharing stay private.</p>
        </div>
        <button name="action" value="allow_private">Allow read access</button>
        <details class="manage"><summary>Manage existing connections</summary>
          <p>Your other connections stay active. Disconnecting ends all {name} connections.
          Previous conversations may retain results.</p>
          <button name="action" value="disconnect">Disconnect all {name} connections</button>
        </details>"""
    notice = f'<p role="alert">{html.escape(message)}</p>' if message else ""
    return page(
        title,
        f"""<p class="intro">{intro}</p>
        <form id="connection" method="post" action="/connect">
          <input type="hidden" name="csrf" value="{csrf}">{notice}{body}
        </form>""",
        client=name,
    )


async def identity(auth, email, code=None, password=None):
    if password:
        result = await auth.post(
            "token?grant_type=password", json={"email": email, "password": password}
        )
    else:
        result = await auth.post(
            "verify", json={"type": "email", "email": email, "token": code}
        )
    if result.status_code in (400, 401, 403, 422):
        return None
    result.raise_for_status()
    session = result.json()
    user = session["user"]
    # End only the short-lived connector login; never fail sign-in on transient /logout errors.
    try:
        logout = await auth.post(
            "logout?scope=local",
            headers={"Authorization": "Bearer " + session["access_token"]},
        )
        if logout.status_code >= 400:
            log.warning("connector temporary session logout returned status=%s", logout.status_code)
    except httpx.HTTPError as exc:
        log.warning("connector temporary session logout failed: %s", type(exc).__name__)
    if (
        not user.get("email_confirmed_at")
        or user.get("is_anonymous")
        or user["email"].strip().lower() != email
        or user.get("factors")
    ):
        return None
    return UUID(user["id"])


async def connect(request):
    state = request.app.state
    handle = request.cookies.get(COOKIE, "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", handle):
        return expired()
    key = digest(handle)
    csrf = keyed(state, "form:" + handle).hex()
    db = state.writer
    flow = await db.fetchrow(
        "select * from linq_mcp.pending where handle=$1 and expires_at>now()", key
    )
    if not flow:
        return expired()
    enabled = bool(await db.fetchval("select coalesce((select enabled from linq_mcp.control), false)"))
    if request.method == "GET":
        if not enabled:
            return page(
                "Temporarily paused",
                "<p>LinQ assistant access is temporarily paused for maintenance. Please try again later.</p>",
                503,
            )
        premium_ok = True
        if flow["user_id"]:
            premium_ok = bool(await db.fetchval("select linq_mcp.can_use_mcp($1)", flow["user_id"]))
        return form(flow, csrf, premium_allowed=premium_ok)
    if request.headers.get("origin") != state.origin:
        return page("Invalid origin", status=403)
    fields = await request.form()
    if not secrets.compare_digest(str(fields.get("csrf", "")).encode(), csrf.encode()):
        return page("Invalid request", status=403)
    action = fields.get("action")
    if action == "cancel":
        await db.execute("delete from linq_mcp.pending where handle=$1", key)
        return finish(flow, error="access_denied")
    if not enabled:
        return page(
            "Temporarily paused",
            "<p>LinQ assistant access is temporarily paused for maintenance. Please try again later.</p>",
            503,
        )
    if (
        action in ("google", "apple")
        and flow["email_hash"] is None
        and not flow["user_id"]
    ):
        client_ip = getattr(request.state, "client_ip", None) or (
            request.client.host if request.client else "unknown"
        )[:64]
        if not await allowed(db, keyed(state, f"oauth_login:{client_ip}"), 20, 60) or not await allowed(db, keyed(state, "oauth_login"), 120, 60):
            return page("Too many requests", "<p>Try again later.</p>", 429)
        verifier = secrets.token_urlsafe(48)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        saved = await db.fetchval(
            """update linq_mcp.pending set oauth_verifier=$1
               where handle=$2 and email_hash is null and user_id is null
                 and expires_at>now() returning true""",
            verifier,
            key,
        )
        if not saved:
            return expired()
        auth_base = str(state.auth.base_url).rstrip("/")
        target = f"{auth_base}/authorize?" + urlencode(
            {
                "provider": action,
                "redirect_to": f"{state.origin}/connect/callback",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        return RedirectResponse(target, 303)
    email = str(fields.get("email", "")).strip().lower()
    if (
        action in ("show_password", "show_code")
        and flow["email_hash"] is None
        and not flow["user_id"]
    ):
        return form(
            flow, csrf, email=email[:254], password_mode=action == "show_password"
        )
    fingerprint = keyed(state, "email:" + email)
    if action in ("send", "password", "verify") and not flow["user_id"]:
        if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return form(
                flow,
                csrf,
                "Check your email address.",
                email[:254],
                password_mode=action == "password",
            )
        if action == "send" and flow["email_hash"] is None:
            client_ip = getattr(request.state, "client_ip", None) or (
                request.client.host if request.client else "unknown"
            )[:64]
            if (
                not await allowed(db, fingerprint, 1, 60)
                or not await allowed(db, keyed(state, f"mail:{client_ip}"), 5, 60)
                or not await allowed(db, keyed(state, "mail"), 15, 60)
            ):
                return form(
                    flow, csrf, "Please wait a minute before requesting another code."
                )
            flow = await db.fetchrow(
                """update linq_mcp.pending set email_hash=$1 where handle=$2 and email_hash is null
                   and expires_at>now() returning *""",
                fingerprint,
                key,
            )
            if not flow:
                return expired()
            try:
                sent = await state.auth.post(
                    "otp", json={"email": email, "create_user": False}
                )
            except httpx.HTTPError:
                await db.execute("update linq_mcp.pending set email_hash=null where handle=$1 and email_hash=$2 and user_id is null", key, fingerprint)
                return page("Sign-in unavailable", "<p>Start again in a few minutes.</p>", 503)
            if sent.status_code == 429:
                await db.execute("update linq_mcp.pending set email_hash=null where handle=$1 and email_hash=$2 and user_id is null", key, fingerprint)
                return page("Too many requests", "<p>Try again later.</p>", 429)
            if sent.status_code not in (400, 422):
                try:
                    sent.raise_for_status()
                except httpx.HTTPError:
                    await db.execute("update linq_mcp.pending set email_hash=null where handle=$1 and email_hash=$2 and user_id is null", key, fingerprint)
                    return page("Sign-in unavailable", "<p>Start again in a few minutes.</p>", 503)
            return form(flow, csrf, email=email)
        code = str(fields.get("code", "")).strip()
        password = str(fields.get("password", "")) if action == "password" else ""
        if action == "verify":
            if flow["email_hash"] != fingerprint or not re.fullmatch(
                "[0-9]{6,10}", code
            ):
                return form(flow, csrf, "Check the email address and code.", email)
        elif not password or len(password) > 256 or flow["email_hash"] is not None:
            return form(
                flow,
                csrf,
                "Check the sign-in method.",
                email,
                password_mode=action == "password",
            )
        if not await allowed(db, keyed(state, "attempts:" + email), 6, 300):
            return page("Too many attempts", "<p>Try again in five minutes.</p>", 429)
        claimed = await db.fetchval(
            """update linq_mcp.pending set attempts=attempts+1 where handle=$1 and attempts<5
               and user_id is null and expires_at>now() returning true""",
            key,
        )
        if not claimed:
            return expired()
        try:
            subject = await identity(state.auth, email, code, password)
        except (httpx.HTTPError, KeyError, ValueError):
            return page(
                "Sign-in unavailable", "<p>Start again in a few minutes.</p>", 503
            )
        if not subject:
            return form(
                flow,
                csrf,
                "Sign-in failed. Check your credentials or sign-in method.",
                email,
                password_mode=action == "password",
            )
        flow = await db.fetchrow(
            """update linq_mcp.pending set user_id=$1,email_hash=$2 where handle=$3 and user_id is null
               and expires_at>now() returning *""",
            subject,
            fingerprint,
            key,
        )
        if not flow:
            return expired()
        premium_ok = bool(await db.fetchval("select linq_mcp.can_use_mcp($1)", subject))
        return form(flow, csrf, email=email, premium_allowed=premium_ok)
    if action not in ("allow_private", "disconnect") or not flow["user_id"]:
        return expired()
    async with db.acquire() as conn, conn.transaction():
        flow = await conn.fetchrow(
            """delete from linq_mcp.pending where handle=$1 and user_id is not null
               and expires_at>now() returning *""",
            key,
        )
        if not flow:
            return expired()
        subject, client = flow["user_id"], flow["client_id"]
        if action == "disconnect":
            await conn.execute(
                "delete from linq_mcp.codes where user_id=$1 and client_id=$2",
                subject,
                client,
            )
            await conn.execute(
                """update linq_mcp.grants set revoked_at=now()
                   where user_id=$1 and client_id=$2 and revoked_at is null""",
                subject,
                client,
            )
            return page(
                "Disconnected",
                "<p>All connections for this assistant have been revoked. You may close this tab.</p>",
            )
        if not await conn.fetchval("select linq_mcp.can_use_mcp($1)", subject):
            return finish(flow, error="access_denied")
        if not await conn.fetchval("select linq_mcp.bind_personal($1)", subject):
            return page(
                "No eligible private space",
                "<p>Check your private spaces in LinQ or contact support.</p>",
                403,
            )
        code = secrets.token_urlsafe(40)
        await conn.execute(
            """insert into linq_mcp.codes (code_hash,user_id,client_id,challenge,consent_version,redirect_uri)
               values($1,$2,$3,$4,'private-v2',$5)""",
            digest(code),
            subject,
            client,
            flow["challenge"],
            flow["redirect_uri"],
        )
        return finish(flow, code=code)


async def connect_callback(request):
    if request.method == "HEAD":
        return Response(status_code=200)
    state = request.app.state
    handle = request.cookies.get(COOKIE, "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", handle):
        return expired()
    key = digest(handle)
    csrf = keyed(state, "form:" + handle).hex()
    db = state.writer
    flow = await db.fetchrow(
        "select * from linq_mcp.pending where handle=$1 and user_id is null and expires_at>now()",
        key,
    )
    if not flow:
        return expired()
    if request.query_params.get("error"):
        await db.execute(
            "update linq_mcp.pending set oauth_verifier=null where handle=$1", key
        )
        return form(flow, csrf, "Sign-in was canceled or failed. Try again.")
    code = str(request.query_params.get("code", "")).strip()
    verifier = flow["oauth_verifier"]
    if not code or not verifier:
        return form(flow, csrf, "Sign-in could not be verified. Try again.")
    try:
        result = await state.auth.post(
            "token?grant_type=pkce",
            json={"auth_code": code, "code_verifier": verifier},
        )
    except httpx.HTTPError:
        return page("Sign-in unavailable", "<p>Start again in a few minutes.</p>", 503)
    if result.status_code in (400, 401, 403, 422):
        await db.execute(
            "update linq_mcp.pending set oauth_verifier=null where handle=$1", key
        )
        return form(flow, csrf, "Sign-in failed. Check your LinQ account.")
    try:
        result.raise_for_status()
        session = result.json()
        user = session["user"]
        # End only the short-lived connector login; never fail sign-in on transient /logout errors.
        try:
            logout = await state.auth.post(
                "logout?scope=local",
                headers={"Authorization": "Bearer " + session["access_token"]},
            )
            if logout.status_code >= 400:
                log.warning("connector oauth logout returned status=%s", logout.status_code)
        except httpx.HTTPError as exc:
            log.warning("connector oauth logout failed: %s", type(exc).__name__)
    except (httpx.HTTPError, KeyError, ValueError):
        return page("Sign-in unavailable", "<p>Start again in a few minutes.</p>", 503)
    email = (user.get("email") or "").strip().lower()
    if (
        not email
        or not user.get("email_confirmed_at")
        or user.get("is_anonymous")
        or user.get("factors")
    ):
        return form(flow, csrf, "This account cannot be used for LinQ MCP sign-in.")
    updated = await db.fetchrow(
        """update linq_mcp.pending set user_id=$1, email_hash=$2, oauth_verifier=null
           where handle=$3 and user_id is null and expires_at>now() returning *""",
        UUID(user["id"]),
        keyed(state, "email:" + email),
        key,
    )
    if not updated:
        return expired()
    return RedirectResponse(state.origin + "/connect", 303)
