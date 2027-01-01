-- Disposable PostgreSQL only. These roles and tables mimic the production column types.
create role anon;
create role authenticated;
create role service_role;
create schema auth;
create table auth.users(
    id uuid primary key, email_confirmed_at timestamptz default now(), deleted_at timestamptz,
    banned_until timestamptz, created_at timestamptz default now() - interval '30 days'
);
create table public.spaces(
    id uuid primary key, created_by uuid, name text default 'Personal', created_at timestamp default now()
);
create table public.space_members(
    space_id uuid, user_id uuid, role text default 'owner', created_at timestamp default now(),
    primary key (space_id,user_id)
);
create table public.space_invites(space_id uuid);
create table public.space_invitations(space_id uuid);
create table public.space_events(space_id uuid, event_type text);
create table public.space_bookmark_user_states(
    user_id uuid, space_id uuid, bookmark_id uuid, is_hidden boolean
);
create table public.bookmarks(
    id uuid primary key, user_id uuid, created_by uuid, space_id uuid, title text, url text,
    created_at timestamp default now(), starred bool default false, is_trashed bool default false,
    collection_ids text, notes text
);
create table public.collections(
    id uuid primary key, user_id uuid, space_id uuid, name text, content_ids text,
    created_at timestamptz default now()
);
create table public.search_enrichments(
    bookmark_id uuid primary key, user_id uuid not null, summary text not null default '',
    tags jsonb not null default '[]'::jsonb, analysis_status text not null default 'enriched',
    updated_at timestamptz not null default now()
);

create function auth.uid() returns uuid language sql stable as $$
    select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid
$$;

-- Default non-enforced in disposable connector tests; migrations create user_can_use_mcp on top.
create function public.is_subscription_enforced_for_user(p_user_id uuid) returns boolean
language sql stable security definer set search_path = '' as $$
    select false;
$$;

create function public.user_has_premium_entitlement(p_user_id uuid) returns boolean
language sql stable security definer set search_path = '' as $$
    select false;
$$;

create function public.user_can_use_mcp(p_user_id uuid) returns boolean
language sql stable security definer set search_path = '' as $$
    select p_user_id is not null;
$$;
