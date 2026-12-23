-- Standalone production migration. Do not install the staging schema or seed.
begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

create role linq_mcp_login nologin nosuperuser nocreatedb nocreaterole noinherit nobypassrls;
create role linq_mcp_oauth nologin nosuperuser nocreatedb nocreaterole noinherit nobypassrls;
alter role linq_mcp_login set default_transaction_read_only = on;
alter role linq_mcp_login set statement_timeout = '800ms';
alter role linq_mcp_oauth set statement_timeout = '1500ms';
create schema linq_mcp;
revoke all on schema linq_mcp from public, anon, authenticated, service_role;
grant usage on schema linq_mcp to linq_mcp_login, linq_mcp_oauth;

create table linq_mcp.control (
    singleton boolean primary key default true check (singleton),
    enabled boolean not null default false
);
insert into linq_mcp.control default values;

create table linq_mcp.personal_spaces (
    user_id uuid not null references auth.users(id) on delete cascade,
    space_id uuid primary key references public.spaces(id) on delete cascade,
    bound_at timestamptz not null default now(),
    blocked boolean not null default false
);

create index personal_owner on linq_mcp.personal_spaces(user_id);

create table linq_mcp.grants (
    grant_id uuid primary key,
    user_id uuid not null references auth.users(id) on delete cascade,
    client_id text not null check (client_id in ('linq-chatgpt','linq-claude')),
    permission text not null default 'library.read' check (permission = 'library.read'),
    consent_version text not null default 'library-v1',
    issued_at timestamptz not null default now(),
    expires_at timestamptz not null default now() + interval '90 days',
    revoked_at timestamptz,
    access_hash bytea not null unique,
    refresh_hash bytea not null unique,
    access_expiry timestamptz not null default now() + interval '10 minutes'
);
create unique index one_active_connection on linq_mcp.grants (user_id,client_id)
    where revoked_at is null;
create index grant_cleanup on linq_mcp.grants (expires_at);
create table linq_mcp.pending (
    handle bytea primary key,
    client_id text not null,
    state text not null,
    challenge text not null,
    email_hash bytea,
    attempts smallint not null default 0,
    user_id uuid references auth.users(id) on delete cascade,
    expires_at timestamptz not null default now() + interval '10 minutes'
);
create index pending_cleanup on linq_mcp.pending (expires_at);
create table linq_mcp.codes (
    code_hash bytea primary key,
    user_id uuid not null references auth.users(id) on delete cascade,
    client_id text not null,
    challenge text not null,
    expires_at timestamptz not null default now() + interval '90 seconds'
);
create index code_cleanup on linq_mcp.codes (expires_at);
create table linq_mcp.limits (
    bucket bytea primary key,
    hits int not null,
    until_at timestamptz not null
);
create index limits_cleanup on linq_mcp.limits (until_at);

-- Only the auth worker can write OAuth state. Neither service role can
-- scan account records, modify a library, or change the emergency switch.
revoke all on all tables in schema linq_mcp from public, anon, authenticated, service_role;
grant select, insert, update, delete on linq_mcp.pending, linq_mcp.limits to linq_mcp_oauth;
grant select, insert, delete on linq_mcp.codes to linq_mcp_oauth;
grant select,insert(grant_id,user_id,client_id,access_hash,refresh_hash),
    update(access_hash,refresh_hash,access_expiry,revoked_at) on linq_mcp.grants to linq_mcp_oauth;
grant select on linq_mcp.control to linq_mcp_oauth;

alter table linq_mcp.control enable row level security;
alter table linq_mcp.personal_spaces enable row level security;
alter table linq_mcp.grants enable row level security;
alter table linq_mcp.pending enable row level security;
alter table linq_mcp.codes enable row level security;
alter table linq_mcp.limits enable row level security;
create policy read_switch on linq_mcp.control for select to linq_mcp_oauth using (true);
create policy server_grants on linq_mcp.grants to linq_mcp_oauth using (true) with check (true);
create policy server_flows on linq_mcp.pending to linq_mcp_oauth using (true) with check (true);
create policy server_codes on linq_mcp.codes to linq_mcp_oauth using (true) with check (true);
create policy server_limits on linq_mcp.limits to linq_mcp_oauth using (true) with check (true);

-- LinQ may sync personal spaces well after signup, including more than one
-- per account. Every space must independently pass all ownership checks.
create view linq_mcp.eligible with (security_barrier = true) as
select u.id as user_id, s.id as space_id
from auth.users u
join public.spaces s on s.created_by = u.id and s.name = 'Personal'
join public.space_members mine on mine.space_id = s.id and mine.user_id = u.id and mine.role = 'owner'
where u.email_confirmed_at is not null and u.deleted_at is null
  and (u.banned_until is null or u.banned_until <= now())
  and not exists (select from public.space_members m where m.space_id = s.id and m.user_id is distinct from u.id)
  and not exists (select from public.space_invites i where i.space_id = s.id)
  and not exists (select from public.space_invitations i where i.space_id = s.id);

-- The caller cannot supply a space ID. Lock the mapping before exchanging a
-- code so competing authorizations replace, rather than duplicate, a grant.
create function linq_mcp.bind_personal(subject uuid) returns boolean
language plpgsql security definer set search_path = '' as $$
begin
    if not exists (select from linq_mcp.control where enabled) then return false; end if;
    insert into linq_mcp.personal_spaces (user_id, space_id)
        select user_id, space_id from linq_mcp.eligible where user_id = subject
        on conflict do nothing;
    perform 1 from linq_mcp.personal_spaces p join linq_mcp.eligible e using (user_id,space_id)
        where p.user_id = subject and not p.blocked order by p.space_id for update of p;
    return found;
end;
$$;
revoke all on function linq_mcp.bind_personal(uuid) from public, anon, authenticated, service_role;
grant execute on function linq_mcp.bind_personal(uuid) to linq_mcp_oauth;

-- Remember a share even after the extra member leaves. Never write to the app's tables.
create function linq_mcp.block_shared() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
    update linq_mcp.personal_spaces set blocked = true
        where space_id = new.space_id and user_id is distinct from new.user_id and not blocked;
    return new;
end;
$$;
revoke all on function linq_mcp.block_shared() from public, anon, authenticated, service_role;
create trigger linq_mcp_block_shared after insert or update of space_id,user_id
    on public.space_members for each row execute function linq_mcp.block_shared();

create view linq_mcp.active_library with (security_barrier = true) as
select g.user_id, p.space_id from linq_mcp.grants g
join linq_mcp.personal_spaces p using (user_id)
join linq_mcp.eligible e using (user_id,space_id)
where (select enabled from linq_mcp.control)
  and g.user_id = nullif(current_setting('linq.subject', true), '')::uuid
  and g.grant_id = nullif(current_setting('linq.grant_id', true), '')::uuid
  and g.client_id = current_setting('linq.client_id', true)
  and p.bound_at <= g.issued_at and not p.blocked and g.revoked_at is null and g.expires_at > now()
  and g.permission = 'library.read' and g.consent_version = 'library-v1';

create view linq_mcp.bookmarks with (security_barrier = true) as
select b.id, left(coalesce(b.title, ''), 512) as title,
       left(b.url, 4097) as url, b.created_at at time zone 'UTC' as saved_at,
       coalesce(b.starred, false) as starred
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
    select distinct c.id, c.space_id, member.bookmark
    from linq_mcp.active_library a
    join public.collections c on c.user_id = a.user_id and c.space_id = a.space_id
    cross join lateral unnest(string_to_array(lower(c.content_ids), ',')) member(bookmark)
    where c.created_at is not null
)
select b.id as bookmark_id, c.id as collection_id
from linq_mcp.active_library a
join public.bookmarks b on b.user_id = a.user_id and b.space_id = a.space_id
join links c on c.bookmark = b.id::text and c.space_id=b.space_id
where b.created_by = a.user_id and b.is_trashed is false
  and b.created_at is not null
  and c.id::text = any(string_to_array(lower(b.collection_ids), ','));

revoke all on all tables in schema linq_mcp from public, anon, authenticated, service_role;
grant select on linq_mcp.active_library, linq_mcp.bookmarks,
    linq_mcp.collections, linq_mcp.memberships to linq_mcp_login;
commit;
