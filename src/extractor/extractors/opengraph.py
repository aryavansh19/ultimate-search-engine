"""Tier 4 -- plain HTTP: oEmbed, OpenGraph tags, and readable article text.

The last tier before degraded, and the one that carries the whole generic web. Three
sources, tried cheapest first and merged:

1. oEmbed. Several platforms expose an unauthenticated endpoint that hands over
   title, author and thumbnail with no scraping at all -- TikTok and YouTube both do.
   Free, stable, and rude not to use. Instagram's equivalent now requires an app
   token and a review process, so it is deliberately absent.
2. Reddit's `.json`. Append it to any post URL and you get structured JSON including
   the self-text and top comments. Genuinely free and stable, which makes Reddit the
   right platform to build the rest of the pipeline against first.
3. Direct fetch, then OpenGraph / Twitter Card / JSON-LD tags plus naive main-content
   extraction.

This tier will not get past a JavaScript challenge or a login wall -- that is what
tier 3 is for.
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from ..http_client import get_shared_client

from ..base import Extractor
from ..envelope import (
    ContentEnvelope,
    ExtractionTarget,
    ExtractionTier,
    MediaKind,
    Platform,
)
from ..html_parse import (
    clean_text,
    extract_article_text,
    extract_hashtags,
    parse_meta,
)
from ..net_guard import UnsafeUrl, assert_public_url
from ..normalize import to_datetime, to_float, to_int, to_str, to_tags

_OEMBED_ENDPOINTS: dict[Platform, str] = {
    Platform.YOUTUBE: "https://www.youtube.com/oembed",
    Platform.TIKTOK: "https://www.tiktok.com/oembed",
    Platform.TWITTER: "https://publish.twitter.com/oembed",
    Platform.REDDIT: "https://www.reddit.com/oembed",
}

_MAX_BYTES = 3_000_000  # a 3 MB page is already pathological; stop reading
_INSTAGRAM_CONTEXT_JSON = re.compile(r'"contextJSON"\s*:\s*')
_INSTAGRAM_EMBED_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 26_2 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.2 "
    "Mobile/15E148 Safari/604.1"
)

# A blocked or JS-shell page still returns HTTP 200 with a title. Left unchecked,
# that title becomes a "successful" extraction, poisons your telemetry and hides the
# fact that the URL needs a better tier. Verified live: a Reddit post fetched
# server-side returns 200 with an 8 KB shell whose only metadata is `<title>Reddit`.
_JUNK_TITLES = {
    "reddit", "reddit - the heart of the internet", "instagram", "tiktok", "tiktok - make your day", "x", "twitter", "linkedin", "facebook",
    "youtube", "login", "log in", "sign in", "just a moment", "just a moment...",
    "access denied", "attention required!", "are you a robot?", "robot check",
    "security check", "page not found", "error", "forbidden", "captcha",
    "bot verification", "verify you are human", "verify you're not a robot",
    "not a robot", "human verification", "robot verification", "blocked",
    "one moment, please", "one moment, please...",
}

_BLOCK_MARKERS = (
    "cf-browser-verification",
    "challenge-platform",
    "captcha-delivery",
    "px-captcha",
    "please enable javascript and cookies",
    "javascript is disabled",
    "enable javascript and then reload",
    "enable javascript to view",
    "requires javascript to work",
    "verify that you're not a robot",
    "verify that you are not a robot",
    "anti-bot verification",
    "checking if the site connection is secure",
    "you've been blocked by network security",
    "access to this page has been denied",
    "awswaf",
    "aws-waf-token",
    "challenge.js",
    "or use your developer token",
)

_META_REFRESH_TAG = re.compile(r"<meta\b[^>]*http-equiv\s*=\s*['\"]?refresh['\"]?[^>]*>", re.I)
_META_REFRESH_CONTENT = re.compile(
    r"content\s*=\s*['\"]?\s*(\d+)\s*;\s*url\s*=\s*['\"]?([^'\">\s]+)",
    re.I,
)


# Medium's article pages sit behind Cloudflare and answer a server-side fetch with 403 and
# an "Attention Required!" interstitial -- verified live, and the reason a Medium essay was
# saved with a completely empty envelope. Its RSS feed is not guarded and returns 200 with
# the whole post in `content:encoded`, so the feed is the way in.
_MEDIUM_NS = {
    "content": "http://purl.org/rss/1.0/modules/content/",
    "dc": "http://purl.org/dc/elements/1.1/",
}
# Trailing hex id on a Medium slug, which also appears in the item's guid
# (`https://medium.com/p/900ce1f65ece`) and is the reliable way to match the two.
_MEDIUM_POST_ID = re.compile(r"-([0-9a-f]{6,20})/?$")


def _medium_feed_url(canonical_url: str) -> str | None:
    """The author or publication feed that should contain this post, if it is a Medium URL."""
    parsed = urlparse(canonical_url)
    netloc = parsed.netloc.lower()
    if not (netloc == "medium.com" or netloc.endswith(".medium.com")):
        return None

    # Custom-domain Medium blogs are indistinguishable from any other site without
    # fetching first, so they are left to the normal HTML path.
    if netloc.endswith(".medium.com"):
        subdomain = netloc[: -len(".medium.com")]
        if subdomain and subdomain != "www":
            return f"https://{netloc}/feed"

    segments = [s for s in (parsed.path or "").split("/") if s]
    if not segments:
        return None
    if segments[0].startswith("@"):
        return f"https://medium.com/feed/{segments[0]}"
    # `medium.com/<publication>/<slug>` -- a bare `/<slug>` has no feed to consult.
    if len(segments) >= 2:
        return f"https://medium.com/feed/{segments[0]}"
    return None


def _extract_reddit_post_id(url: str) -> str | None:
    match = re.search(r"/comments/([a-z0-9]+)/?", urlparse(url).path, re.I)
    return match.group(1) if match else None


def _looks_blocked(html: str, title: str | None) -> bool:
    if title and title.strip().lower().strip(" .|-") in _JUNK_TITLES:
        return True
    lowered = html.lower()
    return any(marker in lowered for marker in _BLOCK_MARKERS)


def _extract_meta_refresh_url(html: str, base_url: str) -> str | None:
    """Resolve short HTML `<meta http-equiv="refresh">` redirects safely."""
    from html import unescape as _unescape

    if not html:
        return None
    tag_match = _META_REFRESH_TAG.search(html)
    if not tag_match:
        return None
    content_match = _META_REFRESH_CONTENT.search(tag_match.group(0))
    if not content_match:
        return None
    delay = int(content_match.group(1))
    if delay > 5:
        return None
    raw_target = _unescape(content_match.group(2)).strip()
    if not raw_target:
        return None
    resolved = urljoin(base_url, raw_target)
    if resolved == base_url:
        return None
    try:
        assert_public_url(resolved)
    except UnsafeUrl:
        return None
    return resolved


def _looks_empty_shell(meta: dict[str, Any], html: str) -> bool:
    """Detect HTTP 200 pages that lack both OG description and extracted article prose."""
    if not html:
        return True
    caption = (to_str(meta.get("caption")) or "").strip()
    if len(caption) >= 40:
        return False
    article = (meta.get("article_text") or extract_article_text(html, 400) or "").strip()
    return len(article) < 80


class OpenGraphExtractor(Extractor):
    tier = ExtractionTier.OPEN_GRAPH
    name = "open-graph"

    def extract(self, target: ExtractionTarget) -> ContentEnvelope | None:
        envelope: ContentEnvelope | None = None
        notes: list[str] = []

        if target.platform is Platform.REDDIT:
            post_id = _extract_reddit_post_id(target.canonical_url)
            if post_id:
                monid_fields = self._fetch_monid_reddit_fields(post_id)
                if monid_fields:
                    envelope = target.envelope(self.tier, **monid_fields)
                    envelope.tier = self.tier
                    envelope.extractor_note = "monid reddit"
                    if envelope.media_kind is MediaKind.UNKNOWN:
                        envelope.media_kind = MediaKind.TEXT
                    return envelope
            envelope = self._from_reddit_json(target)
            if envelope:
                notes.append("reddit .json")

        medium_fields = self._from_medium_feed(target)
        if medium_fields:
            notes.append("medium rss")
            candidate = target.envelope(self.tier, **medium_fields)
            envelope = candidate if envelope is None else envelope.merged_with(candidate)

        oembed_fields = self._from_oembed(target)
        if oembed_fields:
            notes.append("oembed")
            candidate = target.envelope(self.tier, **oembed_fields)
            envelope = candidate if envelope is None else envelope.merged_with(candidate)

        instagram_fields = self._from_instagram_embed(target)
        if instagram_fields:
            notes.append("instagram embed")
            candidate = target.envelope(self.tier, **instagram_fields)
            envelope = candidate if envelope is None else envelope.merged_with(candidate)

        html_fields = self._from_html(target)
        if html_fields:
            notes.append("og/html")
            candidate = target.envelope(self.tier, **html_fields)
            envelope = candidate if envelope is None else envelope.merged_with(candidate)

        if envelope is None or not envelope.is_usable():
            return None

        envelope.tier = self.tier
        envelope.extractor_note = " + ".join(notes) or "og/html"
        if envelope.media_kind is MediaKind.UNKNOWN:
            envelope.media_kind = _guess_kind(envelope, target.platform)
        return envelope

    # ------------------------------------------------------------------ oEmbed
    def _resolve_reddit_short_url(self, url: str) -> str:
        """Resolve Reddit mobile share links (`/r/.../s/...`) to their canonical post URL.

        Reddit's oEmbed endpoint rejects unresolved `/s/` URLs with HTTP 400, and
        bare `reddit.com` `/s/` links can take two hops (`reddit.com` -> `www.reddit.com` -> `/comments/`).
        """
        if "/s/" not in urlparse(url).path:
            return url
        try:
            headers = {"User-Agent": "LinQ-Bookmark-App/1.0"}
            current = url
            with httpx.Client(follow_redirects=False, timeout=self.config.http_timeout) as client:
                for _ in range(5):
                    if "/s/" not in urlparse(current).path:
                        break
                    response = client.head(current, headers=headers)
                    if response.status_code not in (301, 302, 303, 307, 308):
                        response = client.get(current, headers=headers)
                    location = response.headers.get("location")
                    if not location:
                        break
                    nxt = urljoin(current, location).split("?", 1)[0]
                    assert_public_url(nxt)
                    current = nxt
            return current
        except Exception:
            return url

    def _from_oembed(self, target: ExtractionTarget) -> dict[str, Any]:
        endpoint = _OEMBED_ENDPOINTS.get(target.platform)
        if not endpoint:
            return {}
        oembed_url = (
            self._resolve_reddit_short_url(target.canonical_url)
            if target.platform is Platform.REDDIT
            else target.canonical_url
        )
        try:
            client = get_shared_client()
            response = client.get(
                endpoint,
                params={"url": oembed_url, "format": "json"},
                headers={"User-Agent": self.config.user_agent},
                timeout=self.config.http_timeout,
            )
            if response.status_code != 200:
                return {}
            data = response.json()
        except Exception:
            return {}

        if not isinstance(data, dict):
            return {}

        fields: dict[str, Any] = {
            "title": clean_text(to_str(data.get("title"))),
            "author": to_str(data.get("author_name")),
            "author_url": to_str(data.get("author_url")),
            "thumbnail_url": to_str(data.get("thumbnail_url")),
        }
        # X/Twitter & Reddit oEmbed return text inside an HTML blockquote.
        if (target.platform in (Platform.TWITTER, Platform.REDDIT)) and data.get("html"):
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(str(data["html"]), "html.parser")
            block = soup.find("blockquote")
            text = clean_text(block.get_text(" ", strip=True)) if block else None
            if text:
                fields["caption"] = text
        return {k: v for k, v in fields.items() if v}

    # ---------------------------------------------------------- Instagram embed
    def _from_instagram_embed(self, target: ExtractionTarget) -> dict[str, Any]:
        """Recover public Reel/Post data from Instagram's unauthenticated embed page.

        Instagram's normal page is frequently a login shell when fetched from a
        datacenter, and its internal JSON endpoint can reject even fresh yt-dlp
        cookies.  The public embed page still carries a JSON-encoded ``contextJSON``
        payload with the caption, author, thumbnail and, for Reels, a signed video
        URL.  This is a free fallback and is only attempted for Instagram targets.
        """
        if target.platform is not Platform.INSTAGRAM:
            return {}

        embed_url = f"{target.canonical_url.rstrip('/')}/embed/"
        try:
            assert_public_url(embed_url)
        except UnsafeUrl:
            return {}

        try:
            client = get_shared_client()
            response = client.get(
                embed_url,
                headers={
                    "User-Agent": _INSTAGRAM_EMBED_UA,
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "en-US,en;q=0.9",
                },
                timeout=self.config.http_timeout,
            )
            if response.status_code != 200:
                return {}
            return _parse_instagram_embed(response.text[:_MAX_BYTES])
        except Exception:
            return {}

    # ------------------------------------------------------------------ Medium
    def _from_medium_feed(self, target: ExtractionTarget) -> dict[str, Any]:
        """Recover a Medium post from its author/publication RSS feed.

        The feed carries only the most recent posts -- 7 for the account this was verified
        against -- so an older article still falls through to the HTML path and degrades.
        That is a real limit, not an oversight: there is no free, unauthenticated route to
        Medium's archive, and a partial win on recently-shared links is the common case.
        """
        feed_url = _medium_feed_url(target.canonical_url)
        if not feed_url:
            return {}

        match = _MEDIUM_POST_ID.search(urlparse(target.canonical_url).path)
        post_id = match.group(1) if match else None

        try:
            assert_public_url(feed_url)
        except UnsafeUrl:
            return {}

        try:
            client = get_shared_client()
            response = client.get(
                feed_url,
                timeout=self.config.http_timeout,
                headers={"User-Agent": self.config.user_agent},
            )
            if response.status_code != 200:
                return {}
            root = ET.fromstring(response.content)
        except Exception:
            # Malformed XML, network failure, or a feed that does not exist for this path.
            return {}

        item = self._match_medium_item(root, post_id, target.canonical_url)
        if item is None:
            return {}

        def text_of(tag: str) -> str | None:
            node = item.find(tag, _MEDIUM_NS)
            return to_str(node.text) if node is not None else None

        fields: dict[str, Any] = {}
        title = clean_text(text_of("title"))
        if title:
            fields["title"] = title
        author = to_str(text_of("dc:creator"))
        if author:
            fields["author"] = author

        published = to_datetime(text_of("pubDate"))
        if published:
            fields["published_at"] = published

        body_html = text_of("content:encoded")
        if body_html:
            article = extract_article_text(body_html, self.config.max_article_chars)
            # `content:encoded` is a bare HTML fragment with no <article> wrapper, so the
            # main-content heuristic can come back empty. Falling back to the fragment's own
            # text is correct here: unlike a full page there is no chrome to strip out.
            if not article:
                from bs4 import BeautifulSoup

                article = clean_text(
                    BeautifulSoup(body_html, "html.parser").get_text(" ", strip=True)
                )
            if article:
                fields["article_text"] = article[: self.config.max_article_chars]
            thumbnail = self._first_image(body_html)
            if thumbnail:
                fields["thumbnail_url"] = thumbnail

        tags = to_tags(
            [to_str(node.text) for node in item.findall("category") if node.text]
        )
        if tags:
            fields["platform_tags"] = tags
        return fields

    @staticmethod
    def _match_medium_item(
        root: ET.Element, post_id: str | None, canonical_url: str
    ) -> ET.Element | None:
        """Find the feed entry for this specific post.

        Matched on post id first, exact path second, and base slug (without trailing hex id)
        third for when Medium regenerates the hex ID upon edits.
        """
        items = root.findall("./channel/item")
        wanted_path = urlparse(canonical_url).path.rstrip("/").lower()
        base_slug = re.sub(r"-[0-9a-f]{6,20}$", "", wanted_path.split("/")[-1]) if wanted_path else None
        for item in items:
            for tag in ("guid", "link"):
                node = item.find(tag)
                value = (node.text or "").lower() if node is not None else ""
                if not value:
                    continue
                if post_id and post_id in value:
                    return item
                if wanted_path and urlparse(value).path.rstrip("/").lower() == wanted_path:
                    return item
                if base_slug and len(base_slug) > 5 and base_slug in value:
                    return item
        return None

    @staticmethod
    def _first_image(html_fragment: str) -> str | None:
        from bs4 import BeautifulSoup

        img = BeautifulSoup(html_fragment, "html.parser").find("img")
        if img is None:
            return None
        src = img.get("src")
        return to_str(src) if isinstance(src, str) and src.startswith("http") else None

    # ------------------------------------------------------------------ Reddit
    def _from_reddit_json(self, target: ExtractionTarget) -> ContentEnvelope | None:
        """Fetch a post via Reddit's `.json`, preferring the `old.` host.

        Verified against live Reddit: `www.reddit.com/<path>/.json` now returns 403
        for every User-Agent tried, including a polite descriptive one, while
        `old.reddit.com/<path>/.json` still returns the same JSON with 200. So the
        old host is tried first and www is kept only as a fallback in case that
        flips back.
        """
        path = target.canonical_url.split("reddit.com", 1)[-1].rstrip("/")
        candidates = [
            f"https://old.reddit.com{path}/.json",
            f"https://www.reddit.com{path}/.json",
        ]

        data: Any = None
        client = get_shared_client()
        for url in candidates:
            try:
                response = client.get(
                    url,
                    params={"limit": 10, "raw_json": 1},
                    headers={
                        "User-Agent": self.config.user_agent,
                        "Accept": "application/json",
                    },
                    timeout=self.config.http_timeout,
                )
                if response.status_code != 200:
                    continue
                data = response.json()
            except Exception:
                continue
            if isinstance(data, list) and data:
                break
            data = None

        if not isinstance(data, list) or not data:
            return None

        try:
            post = data[0]["data"]["children"][0]["data"]
        except (KeyError, IndexError, TypeError):
            return None

        selftext = clean_text(to_str(post.get("selftext")))
        comments = _reddit_top_comments(data[1] if len(data) > 1 else None)

        body_parts = []
        if selftext:
            body_parts.append(selftext)
        if comments:
            # Top comments are high-signal for recall -- often how someone remembers
            # a thread ("the one where someone explained X").
            body_parts.append("Top comments:\n" + "\n".join(f"- {c}" for c in comments))
        article_text = "\n\n".join(body_parts) or None

        thumbnail = to_str(post.get("thumbnail"))
        if thumbnail in {"self", "default", "nsfw", "spoiler", "image"}:
            thumbnail = None
        if not thumbnail:
            try:
                thumbnail = to_str(
                    post["preview"]["images"][0]["source"]["url"]
                )
            except (KeyError, IndexError, TypeError):
                thumbnail = None

        subreddit = to_str(post.get("subreddit"))
        tags = to_tags([subreddit] if subreddit else [])
        flair = to_str(post.get("link_flair_text"))
        if flair:
            tags += to_tags(flair)

        fields: dict[str, Any] = {
            "title": clean_text(to_str(post.get("title"))),
            "author": to_str(post.get("author")),
            "author_url": (
                f"https://www.reddit.com/user/{post['author']}"
                if post.get("author")
                else None
            ),
            "caption": selftext[:500] if selftext else None,
            "article_text": article_text,
            "thumbnail_url": thumbnail,
            "published_at": to_datetime(post.get("created_utc")),
            "like_count": to_int(post.get("ups")),
            "comment_count": to_int(post.get("num_comments")),
            "platform_tags": tags,
            "media_kind": MediaKind.VIDEO if post.get("is_video") else MediaKind.TEXT,
        }
        if post.get("is_video"):
            try:
                fields["media_url"] = to_str(
                    post["media"]["reddit_video"]["fallback_url"]
                )
                fields["duration_s"] = to_float(
                    post["media"]["reddit_video"].get("duration")
                )
            except (KeyError, TypeError):
                pass
        # A link post points somewhere else; keep the destination as media_url so a
        # later pass can follow it.
        outbound = to_str(post.get("url_overridden_by_dest"))
        if outbound and not fields.get("media_url"):
            fields["media_url"] = outbound

        fields = {k: v for k, v in fields.items() if v not in (None, "", [])}
        envelope = target.envelope(self.tier, **fields)
        return envelope if envelope.is_usable() else None

    def _fetch_monid_reddit_fields(self, post_id: str) -> dict[str, Any]:
        """Fetch structured Reddit post data (including full body) via Monid's free sft endpoint."""
        api_key = os.getenv("MONID_API_KEY", "").strip()
        if not api_key or not post_id:
            return {}
        clean_id = post_id.removeprefix("t3_")
        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.post(
                    "https://api.monid.ai/v1/run",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "provider": "sft",
                        "endpoint": "/free/reddit/post",
                        "input": {"post": clean_id},
                    },
                )
            if response.status_code != 200:
                return {}
            data = (response.json() or {}).get("output") or {}
            if not isinstance(data, dict):
                return {}
            author_obj = data.get("author")
            author = to_str(author_obj.get("handle")) if isinstance(author_obj, dict) else to_str(author_obj)
            sub = to_str(data.get("subreddit"))
            title = clean_text(to_str(data.get("title")))
            body = clean_text(to_str(data.get("text")))
            fields: dict[str, Any] = {
                "title": title,
                "author": author,
                "article_text": body,
                "thumbnail_url": to_str(data.get("thumbnailUrl")),
                "like_count": to_int(data.get("likes")),
                "comment_count": to_int(data.get("comments")),
                "published_at": to_datetime(data.get("postedAt")),
            }
            if sub:
                fields["platform_tags"] = [sub.lower()]
            parts = [p for p in [f"Reddit post in r/{sub}" if sub else None, f"by u/{author}" if author else None, title] if p]
            if parts:
                fields["caption"] = " — ".join(parts)
            return {k: v for k, v in fields.items() if v not in (None, "", [])}
        except Exception:
            return {}

    def _fetch_via_zenrows(self, url: str) -> str:
        """Fetch anti-bot-protected pages (e.g. Reddit) via ZenRows when free tiers are blocked."""
        api_key = os.getenv("ZENROWS_API_KEY", "").strip()
        if not api_key:
            return ""
        try:
            assert_public_url(url)
            with httpx.Client(timeout=35.0) as client:
                response = client.get(
                    "https://api.zenrows.com/v1/",
                    params={"url": url, "apikey": api_key, "mode": "auto"},
                )
            if response.status_code == 200 and response.text:
                return response.text[:_MAX_BYTES]
        except Exception:
            pass
        return ""

    # -------------------------------------------------------------------- HTML
    def _from_html(self, target: ExtractionTarget) -> dict[str, Any]:
        try:
            assert_public_url(target.canonical_url)
        except UnsafeUrl:
            # Refuse to fetch internal addresses on behalf of a caller-supplied URL.
            return {}

        html = ""
        final_url = target.canonical_url
        current_url = target.canonical_url
        try:
            client = get_shared_client()
            for hop in range(3):
                response = client.get(
                    current_url,
                    headers={
                        "User-Agent": self.config.user_agent,
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                    timeout=self.config.http_timeout,
                )
                if response.status_code >= 400:
                    break
                content_type = response.headers.get("content-type", "")
                if "html" not in content_type and "xml" not in content_type:
                    break
                html = response.text[:_MAX_BYTES]
                final_url = str(response.url)
                # Follow up to 2 HTML meta-refresh hops (e.g. docs.swift.org/swift-book/).
                refresh_url = _extract_meta_refresh_url(html, final_url) if hop < 2 else None
                if not refresh_url:
                    break
                current_url = refresh_url
                final_url = refresh_url
                html = ""
        except Exception:
            pass

        meta = parse_meta(html, base_url=final_url) if html else {}
        blocked = (
            not html
            or _looks_blocked(html, to_str(meta.get("title")))
            or _looks_empty_shell(meta, html)
        )

        # Stage 1 anti-bot rescue: Chrome TLS/JA3 impersonation via curl_cffi
        if blocked:
            html_curl = self._fetch_via_curl_cffi(final_url)
            if html_curl:
                refresh_url = _extract_meta_refresh_url(html_curl, final_url)
                if refresh_url:
                    refreshed = self._fetch_via_curl_cffi(refresh_url)
                    if refreshed:
                        html_curl = refreshed
                        final_url = refresh_url
                meta_curl = parse_meta(html_curl, base_url=final_url)
                if (
                    not _looks_blocked(html_curl, to_str(meta_curl.get("title")))
                    and not _looks_empty_shell(meta_curl, html_curl)
                ):
                    html = html_curl
                    meta = meta_curl
                    blocked = False

        # Stage 2 anti-bot rescue: Stealth headless reader proxy with DOM wait selector
        if blocked:
            reader_data = self._from_reader_proxy(final_url)
            reader_text = (reader_data or {}).get("article_text") or ""
            reader_title = to_str((reader_data or {}).get("title"))
            if (
                reader_data
                and reader_text
                and not _looks_blocked(reader_text, reader_title)
            ):
                return {
                    "title": reader_data.get("title"),
                    "caption": reader_data.get("caption"),
                    "article_text": reader_text,
                }

        # Stage 3 anti-bot rescue: ZenRows (only runs when all free tiers are blocked)
        if blocked:
            html_zenrows = self._fetch_via_zenrows(final_url)
            if html_zenrows:
                meta_zenrows = parse_meta(html_zenrows, base_url=final_url)
                has_shreddit_post = "<shreddit-post" in html_zenrows.lower()
                if has_shreddit_post or (
                    not _looks_blocked(html_zenrows, to_str(meta_zenrows.get("title")))
                    and not _looks_empty_shell(meta_zenrows, html_zenrows)
                ):
                    html = html_zenrows
                    meta = meta_zenrows
                    blocked = False

        if blocked:
            return {}

        fields: dict[str, Any] = {
            key: meta[key]
            for key in ("title", "caption", "author", "thumbnail_url", "media_url")
            if meta.get(key)
        }
        if meta.get("duration_s"):
            fields["duration_s"] = to_float(meta["duration_s"])
        if meta.get("published_at_raw"):
            published = to_datetime(meta["published_at_raw"])
            if published:
                fields["published_at"] = published

        article = meta.get("article_text") or extract_article_text(
            html, self.config.max_article_chars
        )

        # Fallback to headless reader proxy for pure JavaScript SPAs
        # where the body has no extracted prose or is an empty client mount root.
        if (not article or len(article.strip()) < 80) and _looks_like_spa(html):
            reader_data = self._from_reader_proxy(final_url)
            reader_text = (reader_data or {}).get("article_text") or ""
            reader_title = to_str((reader_data or {}).get("title"))
            if reader_data and not _looks_blocked(reader_text, reader_title):
                article = reader_text or article
                if not fields.get("title") and reader_data.get("title"):
                    fields["title"] = reader_data["title"]
                if not fields.get("caption") and reader_data.get("caption"):
                    fields["caption"] = reader_data["caption"]

        if target.platform is Platform.REDDIT and html and "<shreddit-post" in html.lower():
            from html import unescape as _unescape

            sh_match = re.search(r"<shreddit-post\b([^>]*)>", html, re.I | re.S)
            if sh_match:
                attrs = sh_match.group(1)
                def _attr(name: str) -> str | None:
                    m = re.search(rf'{name}="([^"]+)"', attrs, re.I)
                    return clean_text(_unescape(m.group(1))) if m else None
                sh_title = _attr("post-title")
                sh_author = _attr("author")
                sh_sub = _attr("subreddit-prefixed-name")
                sh_href = _attr("content-href")
                sh_permalink = _attr("permalink") or ""
                sh_post_id = _attr("id") or _extract_reddit_post_id(sh_permalink)
                if sh_title:
                    fields["title"] = sh_title
                if sh_author:
                    fields["author"] = sh_author
                if sh_href and sh_href.startswith(("http://", "https://")) and "reddit.com" not in sh_href:
                    fields["media_url"] = sh_href
                parts = [p for p in [f"Reddit post in {sh_sub}" if sh_sub else None, f"by u/{sh_author}" if sh_author else None, sh_title] if p]
                if parts:
                    fields["caption"] = " — ".join(parts) if sh_title else " ".join(parts)
                # Upgrade /s/ links with Monid's free structured post body once ID is resolved.
                if sh_post_id:
                    monid_fields = self._fetch_monid_reddit_fields(sh_post_id)
                    if monid_fields:
                        fields.update(monid_fields)

        if article:
            fields["article_text"] = article

        tags = to_tags(extract_hashtags(fields.get("caption"), fields.get("title")))
        if tags:
            fields["platform_tags"] = tags

        return fields

    def _fetch_via_curl_cffi(self, url: str) -> str | None:
        """Bypass TLS/JA3 bot blocks by impersonating a real Chrome browser."""
        try:
            from curl_cffi import requests as curl_requests

            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Upgrade-Insecure-Requests": "1",
            }
            r = curl_requests.get(
                url,
                impersonate="chrome124",
                headers=headers,
                timeout=int(self.config.http_timeout),
            )
            if r.status_code == 200 and r.text:
                return r.text[:_MAX_BYTES]
        except Exception:
            pass
        return None

    def _from_reader_proxy(self, url: str) -> dict[str, Any] | None:
        """Fetch rendered DOM content via high-fidelity headless reader proxy (Jina Reader)."""
        try:
            assert_public_url(url)
            client = get_shared_client()
            for candidate_url in ([url, f"{url}/"] if not url.endswith("/") else [url]):
                reader_url = f"https://r.jina.ai/{candidate_url}"
                resp = client.get(
                    reader_url,
                    headers={
                        "Accept": "application/json",
                        "User-Agent": self.config.user_agent,
                        "X-Wait-For-Selector": "body",
                    },
                    timeout=14.0,
                )
                if resp.status_code == 200:
                    data = resp.json().get("data", {})
                    content = clean_text(to_str(data.get("content")))
                    title = clean_text(to_str(data.get("title")))
                    desc = clean_text(to_str(data.get("description")))
                    if content and len(content.split()) >= 5:
                        return {
                            "article_text": content[: self.config.max_article_chars],
                            "title": title or None,
                            "caption": desc or None,
                        }
        except Exception:
            pass
        return None


def _reddit_top_comments(listing: Any, limit: int = 5) -> list[str]:
    if not isinstance(listing, dict):
        return []
    children = (listing.get("data") or {}).get("children") or []
    comments: list[str] = []
    for child in children:
        if not isinstance(child, dict) or child.get("kind") != "t1":
            continue
        body = clean_text(to_str((child.get("data") or {}).get("body")))
        if not body or body in {"[deleted]", "[removed]"}:
            continue
        comments.append(body[:600])
        if len(comments) >= limit:
            break
    return comments


def _guess_kind(envelope: ContentEnvelope, platform: Platform) -> MediaKind:
    if envelope.media_url or envelope.duration_s:
        return MediaKind.VIDEO
    if platform in {Platform.INSTAGRAM, Platform.TIKTOK, Platform.YOUTUBE}:
        return MediaKind.VIDEO
    if envelope.article_text:
        return MediaKind.ARTICLE
    if envelope.thumbnail_url:
        return MediaKind.IMAGE
    return MediaKind.UNKNOWN


def _parse_instagram_embed(html: str) -> dict[str, Any]:
    """Parse Instagram's JSON string literal without executing page JavaScript."""
    decoder = json.JSONDecoder()
    for match in _INSTAGRAM_CONTEXT_JSON.finditer(html):
        try:
            context_json, _ = decoder.raw_decode(html, match.end())
            if not isinstance(context_json, str):
                continue
            payload = json.loads(context_json)
            media = payload["gql_data"]["shortcode_media"]
            if not isinstance(media, dict):
                continue
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue

        caption: str | None = None
        try:
            caption = clean_text(
                to_str(media["edge_media_to_caption"]["edges"][0]["node"]["text"])
            )
        except (KeyError, IndexError, TypeError):
            pass

        owner = media.get("owner") if isinstance(media.get("owner"), dict) else {}
        username = to_str(owner.get("username"))
        is_video = bool(media.get("is_video"))

        fields: dict[str, Any] = {
            "title": f"{username} on Instagram" if username else None,
            "caption": caption,
            "author": username,
            "author_url": f"https://www.instagram.com/{username}/" if username else None,
            "thumbnail_url": to_str(media.get("display_url") or media.get("thumbnail_src")),
            "media_url": to_str(media.get("video_url")),
            "duration_s": to_float(media.get("video_duration")),
            "platform_tags": extract_hashtags(caption),
            "like_count": to_int(
                (media.get("edge_liked_by") or {}).get("count")
                if isinstance(media.get("edge_liked_by"), dict)
                else None
            ),
            "view_count": to_int(media.get("video_view_count")),
            "comment_count": to_int(
                (media.get("edge_media_to_comment") or {}).get("count")
                if isinstance(media.get("edge_media_to_comment"), dict)
                else None
            ),
            "media_kind": MediaKind.VIDEO if is_video else MediaKind.IMAGE,
        }
        return {key: value for key, value in fields.items() if value not in (None, "", [])}
    return {}


def _looks_like_spa(html: str) -> bool:
    """Detect whether an HTML document is a pure client-side SPA with minimal initial DOM."""
    if not html:
        return False
    spa_markers = (
        'id="root"',
        'id="app"',
        'id="__next"',
        'id="render-target"',
        'data-reactroot',
        'ng-version',
        'data-v-',
        'class="todoapp"',
    )
    if any(marker in html for marker in spa_markers):
        return True

    body_match = re.search(r"<body[^>]*>(.*?)</body>", html, re.DOTALL | re.IGNORECASE)
    if body_match:
        body_content = body_match.group(1)
        clean_body = re.sub(
            r"<(script|style|noscript)[^>]*>.*?</\1>",
            "",
            body_content,
            flags=re.DOTALL | re.IGNORECASE,
        )
        clean_body = re.sub(r"<[^>]+>", " ", clean_body)
        if len(clean_body.split()) < 25 and ("<script" in body_content or "<script" in html):
            return True
    return False

