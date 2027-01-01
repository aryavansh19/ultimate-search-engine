-- Staging prerequisite. Run once as a trusted migration owner after verifying
-- the live schema. This file is deliberately outside any auto-migration path.
begin;

create role linq_mcp_login nologin nosuperuser nocreatedb nocreaterole noinherit nobypassrls;
alter role linq_mcp_login set default_transaction_read_only = on;
alter role linq_mcp_login set statement_timeout = '800ms';
create schema linq_mcp;
revoke all on schema linq_mcp from public;
grant usage on schema linq_mcp to linq_mcp_login;

create table linq_mcp.control (
    singleton boolean primary key default true check (singleton),
    enabled boolean not null default false
);
insert into linq_mcp.control default values;

-- Provision from independently verified signup provenance, never a name lookup.
-- A newly shared space must permanently lose its mapping (including on unshare).
create table linq_mcp.personal_spaces (
    user_id uuid primary key references auth.users(id) on delete cascade,
    space_id uuid unique not null references public.spaces(id) on delete cascade
);
create table linq_mcp.grants (
    grant_id uuid primary key,
    user_id uuid not null references linq_mcp.personal_spaces(user_id) on delete cascade,
    client_id text not null,
    permission text not null check (permission = 'library.read'),
    consent_version text not null,
    issued_at timestamptz not null default now(),
    revoked_at timestamptz
);
create unique index one_active_connection on linq_mcp.grants (user_id, client_id)
    where revoked_at is null;
revoke all on all tables in schema linq_mcp from public, linq_mcp_login;

-- The login cannot read the mappings or enumerate grants. At most one library
-- can match the three verified, transaction-local identifiers.
create view linq_mcp.active_library with (security_barrier = true) as
select g.user_id, p.space_id
from linq_mcp.grants g
join linq_mcp.personal_spaces p using (user_id)
join public.spaces s on s.id = p.space_id and s.created_by = g.user_id
where (select enabled from linq_mcp.control)
  and g.user_id = nullif(current_setting('linq.subject', true), '')::uuid
  and g.grant_id = nullif(current_setting('linq.grant_id', true), '')::uuid
  and g.client_id = current_setting('linq.client_id', true)
  and g.permission = 'library.read' and g.revoked_at is null
  and exists (select from public.space_members m where m.space_id = p.space_id
              and m.user_id = g.user_id and m.role = 'owner')
  and not exists (select from public.space_members m where m.space_id = p.space_id
                  and m.user_id is distinct from g.user_id);

create view linq_mcp.bookmarks with (security_barrier = true) as
select b.id, left(coalesce(b.title, ''), 512) as title,
       left(b.url, 4097) as url, b.created_at::timestamptz as saved_at,
       coalesce(b.starred, false) as starred,
       null::text as summary, '{}'::text[] as tags
from public.bookmarks b join linq_mcp.active_library a
    on a.user_id = b.user_id and a.space_id = b.space_id
where b.created_by = a.user_id and b.is_trashed is false and b.created_at is not null;

create view linq_mcp.collections with (security_barrier = true) as
select c.id, left(coalesce(c.name, ''), 160) as name, c.created_at::timestamptz as created_at
from public.collections c join linq_mcp.active_library a
    on a.user_id = c.user_id and a.space_id = c.space_id
where c.created_at is not null;

-- Sync writes both CSV lists. A stale or malformed reference on either side
-- cannot resurrect a removed relationship. Both rows must independently qualify.
create view linq_mcp.memberships with (security_barrier = true) as
with links as materialized (
    select distinct c.id, member.bookmark
    from linq_mcp.active_library a
    join public.collections c on c.user_id = a.user_id and c.space_id = a.space_id
    cross join lateral unnest(string_to_array(lower(c.content_ids), ',')) member(bookmark)
    where c.created_at is not null
)
select b.id as bookmark_id, c.id as collection_id
from linq_mcp.active_library a
join public.bookmarks b on b.user_id = a.user_id and b.space_id = a.space_id
join links c on c.bookmark = b.id::text
where b.created_by = a.user_id and b.is_trashed is false
  and b.created_at is not null
  and c.id::text = any(string_to_array(lower(b.collection_ids), ','));

grant select on linq_mcp.active_library, linq_mcp.bookmarks,
    linq_mcp.collections, linq_mcp.memberships to linq_mcp_login;

create or replace function linq_mcp.library_status() returns text
language sql stable security definer set search_path = '' as $$
    select case
        when exists (select 1 from linq_mcp.active_library) then 'ok'
        else 'access_denied'
    end;
$$;
revoke all on function linq_mcp.library_status() from public;
grant execute on function linq_mcp.library_status() to linq_mcp_login;
commit;
