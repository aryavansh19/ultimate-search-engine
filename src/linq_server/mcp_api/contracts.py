"""Schema shared by discovery, validation, and the SQL adapter."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Page(Contract):
    limit: Annotated[StrictInt, Field(ge=1, le=25)] = 10
    cursor: Annotated[StrictStr, Field(min_length=1, max_length=8192)] | None = None


class Browse(Page):
    collection_id: UUID | None = None
    starred: StrictBool | None = None
    domain: Annotated[StrictStr, StringConstraints(to_lower=True, max_length=253)] | None = None
    saved_from: AwareDatetime | None = None
    saved_before: AwareDatetime | None = None

    @field_validator("domain")
    @classmethod
    def host_name(cls, value: str | None) -> str | None:
        if value is not None:
            parts = value.split(".")
            if len(parts) < 2 or any(
                not (1 <= len(p) <= 63 and p.isascii() and p.replace("-", "").isalnum())
                or p.startswith("-")
                or p.endswith("-")
                for p in parts
            ):
                raise ValueError("Use a domain without a URL path")
        return value

    @field_validator("saved_from", "saved_before", mode="before")
    @classmethod
    def require_instant(cls, value):
        if value is not None and (not isinstance(value, str) or "T" not in value):
            raise ValueError("Use a timestamp with an offset")
        return value

    @model_validator(mode="after")
    def valid_window(self):
        if self.saved_from and self.saved_before and self.saved_from >= self.saved_before:
            raise ValueError("Invalid date range")
        return self


class Search(Browse):
    query: Annotated[StrictStr, Field(min_length=1, max_length=160)]

    @field_validator("query")
    @classmethod
    def terms(cls, value: str) -> str:
        if len(value.split()) > 12 or not any(c.isalnum() for c in value) or "\x00" in value:
            raise ValueError("Use 1–12 search terms")
        return value


class BookmarkID(Contract):
    bookmark_id: UUID


class Collections(Page):
    name_prefix: (
        Annotated[StrictStr, Field(min_length=1, max_length=80, pattern=r"^[^\x00]+$")] | None
    ) = None


class CollectionID(Page):
    collection_id: UUID


class Reference(Contract):
    id: UUID
    name: str


class Bookmark(Contract):
    id: UUID
    title: str
    domain: str | None
    url: str | None
    saved_at: AwareDatetime
    starred: bool
    summary: str | None = None
    tags: list[str] = Field(default_factory=list)


class Match(Bookmark):
    matched_on: list[Literal["title", "domain", "tags", "summary"]]


class Detail(Bookmark):
    collections: list[Reference]
    collections_truncated: bool


class ResultPage(Contract):
    total_count: int = Field(ge=0, description="All visible matches before pagination.")
    has_more: bool
    next_cursor: str | None


class BookmarksPage(ResultPage):
    items: list[Bookmark]


class MatchesPage(ResultPage):
    items: list[Match]


class CollectionsPage(ResultPage):
    items: list[Reference]


class Contents(BookmarksPage):
    collection: Reference


TOOLS = {
    "search_bookmarks": (
        Search,
        MatchesPage,
        "Find saved bookmarks by keyword across titles, AI summaries, tags, and domains, optionally filtered.",
    ),
    "get_bookmark": (
        BookmarkID,
        Detail,
        "Read a saved bookmark and its private collections by bookmark ID.",
    ),
    "list_bookmarks": (
        Browse,
        BookmarksPage,
        "Browse recent private bookmarks, optionally filtered, newest first.",
    ),
    "list_collections": (
        Collections,
        CollectionsPage,
        "Browse private collections alphabetically or by name prefix.",
    ),
    "get_collection": (
        CollectionID,
        Contents,
        "Read a private collection by ID with its newest bookmarks first.",
    ),
}
