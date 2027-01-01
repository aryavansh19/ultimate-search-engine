"""Bounded queries over the private, grant-scoped LinQ views."""

from __future__ import annotations

import ipaddress
import json
import re
from datetime import UTC, datetime
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit
from uuid import UUID

import asyncpg
from cryptography.fernet import InvalidToken

from .contracts import TOOLS, BookmarkID, Collections, Page, Search
from .identity import Cursors, Principal


class LibraryError(Exception):
    pass


def public_link(raw):
    """Return displayable public links only. Never fetch or resolve a saved URL."""
    if not raw or len(raw) > 2048 or re.search(r"[\x00-\x20\\\x7f]", raw):
        return None, None
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname
        if (
            parsed.scheme not in ("http", "https")
            or not host
            or "." not in host
            or parsed.netloc.lower() != host
            or len(host) > 253
            or host.endswith((".local", ".internal", ".localhost", ".lan"))
            or not re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,63}", host)
        ):
            return None, None
        try:
            ipaddress.ip_address(host)
            return None, None
        except ValueError:
            pass
        base = f"{parsed.scheme}://{host}"
        if host in ("youtube.com", "www.youtube.com", "m.youtube.com") and parsed.path == "/watch":
            video = parse_qs(parsed.query).get("v", [""])[0]
            if re.fullmatch(r"[\w-]{11}", video, re.ASCII):
                return host, f"{base}/watch?v={video}"
            return host, None
        reddit_share = host in (
            "reddit.com",
            "www.reddit.com",
            "old.reddit.com",
            "m.reddit.com",
        )
        path_guard = (
            r"(?i)/(?:auth|invite|token|reset|private|verify|magic|share)(?:/|$)"
            if reddit_share
            else r"(?i)/(?:auth|invite|token|reset|private|verify|magic|share|s)(?:/|$)"
        )
        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        sensitive_param = re.compile(
            r"(?i)(?:^|[_.-])(?:token|authToken|key|apikey|auth|sig|signature|credential|expires|code|password|secret|session|jwt)$"
        )
        if (
            len(parsed.path) > 512
            or re.search(r"(?i)%(?:00|2e|2f|5c)", parsed.path)
            or re.search(path_guard, parsed.path)
            or re.search(r"[A-Za-z0-9]{32,}", parsed.path)
            or any(sensitive_param.search(k) for k, _ in query_pairs)
        ):
            return host, None
        safe_params = {
            k: v[0]
            for k, v in parse_qs(parsed.query).items()
            if k in ("id", "v", "q", "page", "variant")
            and len(v) == 1
            and re.fullmatch(r"[\w.-]{1,128}", v[0], re.ASCII)
        }
        suffix = f"?{urlencode(safe_params)}" if safe_params else ""
        return host, base + parsed.path + suffix
    except ValueError:
        return None, None


async def bind(conn: asyncpg.Connection, principal: Principal) -> str:
    # The outer read-only transaction and local settings must end before reuse.
    await conn.execute(
        """select set_config('linq.subject', $1, true), set_config('linq.client_id', $2, true),
                  set_config('linq.grant_id', $3, true), set_config('TimeZone', '0', true),
                  set_config('statement_timeout', '1500ms', true)""",
        str(principal.subject),
        principal.client,
        str(principal.grant),
    )
    return await conn.fetchval("select linq_mcp.library_status()") or "access_denied"


LIST_COLLECTIONS = """
    with matches as materialized (
        select id, name, lower(name) as sort_name from linq_mcp.collections
        where created_at <= $1 and ($2::text is null or starts_with(lower(name),lower($2)))
    ), page as (
        select * from matches where $3::text is null or (sort_name, id) > ($3, $4::uuid)
        order by sort_name, id limit $5
    )
    select page.*, totals.total_count from (select count(*) as total_count from matches) totals
    left join page on true order by sort_name, id
"""

# Evaluate each field once. Only a multi-word search without a higher-ranked
# match needs the combined document. Both totals and paging reuse the ranking.
LIST_BOOKMARKS = """
    with terms as materialized (
        select plainto_tsquery('simple', $6) as simple_query,
               plainto_tsquery('english', $6) as english_query
    ), candidates as (
        select b.*,
               lower(substring(b.url from '(?i)^https?://([a-z0-9.-]+)(?:[/?#]|$)')) as host,
               coalesce(b.summary, '') as summary_text,
               array_to_string(coalesce(b.tags, '{}'::text[]), ' ') as tags_text
        from linq_mcp.bookmarks b
        where saved_at <= $1 and ($2::boolean is null or starred = $2)
          and ($3::timestamptz is null or saved_at >= $3)
          and ($4::timestamptz is null or saved_at < $4)
          and ($5::uuid is null or exists (
              select from linq_mcp.memberships m where m.bookmark_id = b.id and m.collection_id = $5))
    ), evaluated as materialized (
        select c.*,
               case when $6::text is null then false else (
                   lower(title) = lower($6)
                   or strpos(lower(title), lower($6)) > 0
                   or to_tsvector('simple', title) @@ simple_query
                   or (numnode(english_query) > 0
                       and to_tsvector('english', title) @@ english_query)
               ) end as hit_title,
               case when $6::text is null then false else (
                   (strpos($6, '.') > 0 and host = lower($6))
                   or strpos(coalesce(host, ''), lower($6)) > 0
               ) end as hit_domain,
               case when $6::text is null then false else (
                   strpos(lower(tags_text), lower($6)) > 0
                   or to_tsvector('simple', tags_text) @@ simple_query
                   or (numnode(english_query) > 0
                       and to_tsvector('english', tags_text) @@ english_query)
               ) end as hit_tags,
               case when $6::text is null then false else (
                   strpos(lower(summary_text), lower($6)) > 0
                   or to_tsvector('simple', summary_text) @@ simple_query
                   or (numnode(english_query) > 0
                       and to_tsvector('english', summary_text) @@ english_query)
               ) end as hit_summary,
               simple_query, english_query
        from candidates c cross join terms where ($7::text is null or host = $7)
    ), ranked as materialized (
        select id, title, url, saved_at, starred, summary, tags,
               hit_title, hit_domain, hit_tags, hit_summary,
          case when $6::text is null then 0
               when lower(title) = lower($6) or (strpos($6, '.') > 0 and host = lower($6)) then 5
               when hit_title then 4
               when hit_tags then 3
               when hit_summary then 2
               when strpos($6, ' ') > 0 and (
                   to_tsvector('simple', title || ' ' || tags_text || ' ' || summary_text)
                       @@ simple_query
                   or (numnode(english_query) > 0
                       and to_tsvector('english', title || ' ' || tags_text || ' ' || summary_text)
                           @@ english_query)
               ) then 2
               when hit_domain then 1 else 0 end as score
        from evaluated
    ), matches as (
        select *, score = 2 and not hit_summary as hit_combined from ranked where $6 is null or score > 0
    ), page as (
        select * from matches
        where $8::integer is null or (score, saved_at, id) < ($8, $9::timestamptz, $10::uuid)
        order by score desc, saved_at desc, id desc limit $11
    )
    select page.*, totals.total_count from (select count(*) as total_count from matches) totals
    left join page on true order by score desc, saved_at desc, id desc
"""


def bookmark(row):
    domain, url = public_link(row["url"])
    return {
        "id": row["id"],
        "title": row["title"],
        "url": url,
        "domain": domain,
        "saved_at": row["saved_at"],
        "starred": row["starred"],
        "summary": row["summary"],
        "tags": list(row["tags"] or []),
    }


async def read(conn, cipher, principal, name, args):
    output = TOOLS[name][1]
    if isinstance(args, BookmarkID):
        row = await conn.fetchrow("select * from linq_mcp.bookmarks where id=$1", args.bookmark_id)
        if not row:
            raise LibraryError("not_found")
        refs = await conn.fetch(
            """
            select c.id, c.name from linq_mcp.collections c join linq_mcp.memberships m
              on m.collection_id=c.id where m.bookmark_id=$1 order by lower(c.name), c.id limit 11
        """,
            args.bookmark_id,
        )
        return output(
            **bookmark(row),
            collections=[dict(c) for c in refs[:10]],
            collections_truncated=len(refs) > 10,
        )

    assert isinstance(args, Page)
    pager = Cursors(cipher, principal, name, args)
    anchor, position = datetime.now(UTC), None
    if args.cursor:
        try:
            stamp, position = pager.decode(args.cursor)
            anchor = datetime.fromisoformat(stamp)
        except (InvalidToken, ValueError):
            raise LibraryError("invalid_cursor") from None

    extra = {}
    if isinstance(args, Collections):
        rows = await conn.fetch(
            LIST_COLLECTIONS,
            anchor,
            args.name_prefix,
            position[0] if position else None,
            UUID(position[1]) if position else None,
            args.limit + 1,
        )
    else:
        if args.collection_id:
            ref = await conn.fetchrow(
                "select id, name from linq_mcp.collections where id=$1", args.collection_id
            )
            if not ref:
                raise LibraryError("not_found")
            if name == "get_collection":
                extra["collection"] = dict(ref)
        rows = await conn.fetch(
            LIST_BOOKMARKS,
            anchor,
            getattr(args, "starred", None),
            getattr(args, "saved_from", None),
            getattr(args, "saved_before", None),
            args.collection_id,
            getattr(args, "query", None),
            getattr(args, "domain", None),
            position[0] if position else None,
            datetime.fromisoformat(position[1]) if position else None,
            UUID(position[2]) if position else None,
            args.limit + 1,
        )

    # The left join preserves the filtered total even when a cursor is past the last row.
    extra["total_count"] = rows[0]["total_count"]
    if rows[0]["id"] is None:
        rows = []
    items = []
    size = 0
    for row in rows[: args.limit]:
        if isinstance(args, Collections):
            item = {"id": row["id"], "name": row["name"]}
        else:
            item = bookmark(row)
            if isinstance(args, Search):
                matched = [
                    field
                    for field, flag in (
                        ("title", row["hit_title"]),
                        ("domain", row["hit_domain"]),
                        ("tags", row["hit_tags"]),
                        ("summary", row["hit_summary"]),
                    )
                    if flag
                ]
                if not matched and row["hit_combined"]:
                    terms = [t.lower() for t in args.query.split() if t]
                    haystacks = (
                        ("title", (item["title"] or "").lower()),
                        ("domain", (item["domain"] or "").lower()),
                        ("tags", " ".join(item["tags"]).lower()),
                        ("summary", (item["summary"] or "").lower()),
                    )
                    matched = [f for f, h in haystacks if any(t in h for t in terms)] or ["summary"]
                item["matched_on"] = matched or ["title"]
        # Leave room for both structured and text content and the continuation token.
        size += len(json.dumps(item, default=str).encode())
        if size > 24000:
            break
        items.append(item)

    more = len(rows) > len(items) and bool(items)
    cursor = None
    if more:
        last = rows[len(items) - 1]
        if isinstance(args, Collections):
            key = [last["sort_name"], str(last["id"])]
        else:
            key = [last["score"], last["saved_at"].isoformat(), str(last["id"])]
        cursor = pager.encode(anchor.isoformat(), key)
    return output(items=items, has_more=more, next_cursor=cursor, **extra)
