"""Consent for one allowlisted staging account. Supabase owns OTP issuance and verification."""

from __future__ import annotations

import html
import secrets
import time
from urllib.parse import urlencode

import httpx
from starlette.responses import HTMLResponse, RedirectResponse

from .provider import CALLBACKS

COOKIE = "linq_stage_flow"


def page(body, status=200):
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Connect to LinQ staging</title>
<style>
:root{{color-scheme:light dark;font:17px/1.52 system-ui,sans-serif}}
main{{max-width:26rem;margin:9vh auto;padding:1.5rem}}
small{{letter-spacing:.12em;font-size:.78rem;font-weight:650;color:#6571e9}}
h1{{letter-spacing:-.04em;line-height:1.14;font-size:2rem}}
label{{font-weight:600}}
input,button{{display:block;padding:.84rem;border-radius:.75rem;font:inherit;
width:100%;margin:.5rem 0;box-sizing:border-box;border:1px solid #9997}}
button{{background:#4640cd;color:white;font-weight:600;cursor:pointer}}
button[value=cancel]{{background:none;color:inherit}}
</style>
<main><small>LINQ &nbsp; / &nbsp; STAGING</small>{body}</main></html>""",
        status_code=status,
    )


def form(flow, message=""):
    client = CALLBACKS[flow.client_id][0]
    if flow.sent:
        controls = """<p>Enter the sign-in code from the staging inbox.</p>
          <label for="code">One-time code</label>
          <input id="code" name="code" inputmode="numeric" pattern="[0-9]{6,10}"
            autocomplete="one-time-code" required>
          <button name="action" value="allow">Allow read access</button>"""
    else:
        controls = """<label for="email">Staging account email</label>
          <input type="email" id="email" name="email" autocomplete="email" required>
          <button name="action" value="send">Send a sign-in code</button>"""
    return page(f"""<h1>Connect {client} to LinQ?</h1>
        <p>{client} will be able to search and read the sample library, including titles,
        links, dates, stars and collections.</p>
        <p>Read only. No production data, shared spaces or notes. Access expires within 24 hours.
        Disconnect in {client} to stop access. Prior conversations may retain results.</p>
        <p role="status">{html.escape(message)}</p>
        <form method="post" action="/connect">
        <input type="hidden" name="csrf" value="{flow.csrf}">
        {controls}<button name="action" value="cancel" formnovalidate>Cancel</button></form>""")


def redirect(flow, **params):
    query = urlencode(dict(params, state=flow.params.state))
    response = RedirectResponse(f"{CALLBACKS[flow.client_id][1]}?{query}", status_code=303)
    response.delete_cookie(COOKIE, path="/connect")
    return response


async def connect(request):
    state = request.app.state
    provider = state.provider
    handle = request.cookies.get(COOKIE, "")
    flow = provider.flows.get(handle)
    if not flow or flow.deadline <= time.time():
        return page("<h1>Connection expired</h1><p>Start again in your assistant.</p>", 400)
    if request.method == "GET":
        return form(flow)
    if (
        request.headers.get("origin") != provider.settings.origin
        or request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded"
    ):
        return page("<h1>Invalid request</h1>", 403)
    fields = await request.form()
    if not secrets.compare_digest(str(fields.get("csrf", "")).encode(), flow.csrf.encode()):
        return page("<h1>Invalid request</h1>", 403)

    action = fields.get("action")
    if action == "cancel":
        provider.flows.pop(handle, None)
        return redirect(flow, error="access_denied")
    try:
        if action == "send" and not flow.sent:
            email = str(fields.get("email", "")).strip().lower()
            if email != state.email:
                return form(flow, "Use the designated staging email.")
            if time.time() - provider.last_send < state.cooldown:
                return form(flow, "Please wait before requesting another code.")
            provider.last_send = time.time()
            response = await state.auth.post("otp", json={"email": email, "create_user": False})
            response.raise_for_status()
            flow.sent = True
            return form(flow)
        if action != "allow" or not flow.sent or flow.attempts >= 5:
            return page("<h1>Start again in your assistant</h1>", 400)
        flow.attempts += 1
        code = str(fields.get("code", "")).strip()
        if not code.isascii() or not code.isdecimal() or not 6 <= len(code) <= 10:
            return form(flow, "Check your sign-in code.")
        response = await state.auth.post(
            "verify",
            json={
                "type": "email",
                "email": state.email,
                "token": code,
            },
        )
        if response.status_code in (400, 401, 403, 422):
            return form(flow, "That code is invalid or expired.")
        response.raise_for_status()
        session = response.json()
        user = session["user"]
        # Immediately end the staging sign-in session. Neither the browser nor
        # the assistant is given any Supabase credentials.
        closed = await state.auth.post(
            "logout?scope=local", headers={"Authorization": "Bearer " + session["access_token"]}
        )
        closed.raise_for_status()
        if (
            user["id"] != str(provider.subject)
            or user["email"].lower() != state.email
            or not user.get("email_confirmed_at")
            or provider.flows.pop(handle, None) is not flow
            or flow.deadline <= time.time()
        ):
            return page("<h1>Access denied</h1>", 403)
        return redirect(flow, code=provider.approve(flow))
    except (httpx.HTTPError, KeyError, ValueError):
        return page("<h1>Sign-in unavailable</h1><p>Try connecting again shortly.</p>", 503)
