"""Consent for existing accounts only. Supabase sessions never leave this service."""

from __future__ import annotations

import hmac
import html
import re
import secrets
from urllib.parse import urlencode
from uuid import UUID

import httpx
from starlette.responses import HTMLResponse, RedirectResponse

from .provider import CLIENTS, callback_for, digest

COOKIE = "__Host-linq-flow"


def page(title, body="", status=200):
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · LinQ</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;color:#182034;background:#f2f6fd;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:29rem;margin:8vh auto;padding:1.5rem}}
h1{{letter-spacing:-.04em;font-size:2rem;line-height:1.15}}
b{{color:#1b58be}}p{{overflow-wrap:anywhere}}a{{color:#174ca6}}
label{{font-weight:600}}input,button{{display:block;width:100%;font:inherit;
border-radius:.8rem;border:1px solid #7e8ba3;padding:.8rem;margin:.55rem 0}}
input{{background:white}}button{{cursor:pointer;background:#1654bf;color:white;
border-color:transparent;font-weight:600}}button[value=cancel]{{color:inherit;background:transparent}}
:focus-visible{{outline:3px solid #935c02;outline-offset:3px}}
</style></head><body><main><b>LinQ</b><h1>{html.escape(title)}</h1>{body}
<p><small><a href="https://trylinq.tech/privacy/">Privacy policy</a> ·
<a href="https://trylinq.tech/support/">Support</a></small></p></main></body></html>""",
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


def form(flow, csrf, message="", email=""):
    name = CLIENTS[flow["client_id"]][0]
    if flow["email_hash"] is None:
        body = """<p>Use your existing LinQ email. For Apple Hide My Email, enter the relay address shown in LinQ.</p>
        <label for="email">LinQ email</label>
        <input id="email" type="email" autocomplete="email" name="email" required maxlength="254">
        <button name="action" value="send">Send a sign-in code</button>
        <details><summary>Use your LinQ password instead</summary>
        <label for="password">Password</label>
        <input type="password" id="password" name="password" autocomplete="current-password" maxlength="256">
        <button name="action" value="password">Sign in</button></details>"""
    elif flow["user_id"] is None:
        body = f"""<p>If that address is registered, check your inbox. Enter the code here only.
        Never share it with an assistant.</p>
        <label for="email">LinQ email</label>
        <input id="email" type="email" name="email" value="{html.escape(email, quote=True)}"
          autocomplete="email" required maxlength="254">
        <label for="code">One-time code</label>
        <input id="code" name="code" inputmode="numeric" autocomplete="one-time-code"
          pattern="[0-9]{{6,10}}" required>
        <button name="action" value="verify">Verify email</button>"""
    else:
        account = (
            f"<p>Signed in as <strong>{html.escape(email)}</strong></p>"
            if email
            else ""
        )
        body = f"""{account}<p>{name} can read titles, links, dates, stars and collections from
        all eligible private LinQ spaces you created and own alone, including custom spaces.
        Spaces with invitations or a history of sharing are excluded.
        Access is read-only and excludes notes, hidden saves and trash.</p>
        <p>This connection lasts up to 90 days. Your other connections stay active.
        You can disconnect all {name} connections here. Previous conversations may retain results.</p>
        <button name="action" value="allow_private">Allow read access</button>
        <button name="action" value="disconnect">Disconnect all {name} connections</button>"""
    return page(
        f"Connect {name} to LinQ?",
        f"""<p role="status">{html.escape(message)}</p>
        <form method="post" action="/connect">
        <input type="hidden" name="csrf" value="{csrf}">{body}
        <button name="action" value="cancel" formnovalidate>Cancel</button></form>""",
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
    # End only the short-lived connector login. Never revoke another device's session.
    logout = await auth.post(
        "logout?scope=local",
        headers={"Authorization": "Bearer " + session["access_token"]},
    )
    logout.raise_for_status()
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
    if request.method == "GET":
        return form(flow, csrf)
    if request.headers.get("origin") != state.origin:
        return page("Invalid origin", status=403)
    fields = await request.form()
    if not secrets.compare_digest(str(fields.get("csrf", "")).encode(), csrf.encode()):
        return page("Invalid request", status=403)
    action = fields.get("action")
    if action == "cancel":
        await db.execute("delete from linq_mcp.pending where handle=$1", key)
        return finish(flow, error="access_denied")
    email = str(fields.get("email", "")).strip().lower()
    fingerprint = keyed(state, "email:" + email)
    if action in ("send", "password", "verify") and not flow["user_id"]:
        if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return form(flow, csrf, "Check your email address.")
        if action == "send" and flow["email_hash"] is None:
            if not await allowed(db, fingerprint, 1, 60) or not await allowed(
                db, keyed(state, "mail"), 12, 60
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
            sent = await state.auth.post(
                "otp", json={"email": email, "create_user": False}
            )
            if sent.status_code == 429:
                return page("Too many requests", "<p>Try again later.</p>", 429)
            if sent.status_code not in (400, 422):
                sent.raise_for_status()
            return form(flow, csrf, email=email)
        code = str(fields.get("code", "")).strip()
        password = str(fields.get("password", "")) if action == "password" else ""
        if action == "verify":
            if flow["email_hash"] != fingerprint or not re.fullmatch(
                "[0-9]{6,10}", code
            ):
                return form(flow, csrf, "Check the email address and code.", email)
        elif not password or len(password) > 256 or flow["email_hash"] is not None:
            return form(flow, csrf, "Check the sign-in method.")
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
            )
        flow = await db.fetchrow(
            """update linq_mcp.pending set user_id=$1,email_hash=$2 where handle=$3 and user_id is null
               and expires_at>now() returning *""",
            subject,
            fingerprint,
            key,
        )
        return form(flow, csrf, email=email) if flow else expired()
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
