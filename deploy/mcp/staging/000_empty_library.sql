-- For a brand new staging database only. Refuse any existing LinQ tables.
begin;
set local search_path = public;
do $$
begin
    if current_setting('linq.stage_confirmation', true) is distinct from 'empty-library-only'
       or to_regclass('public.bookmarks') is not null or to_regclass('public.spaces') is not null
       or to_regclass('public.collections') is not null or to_regnamespace('linq_mcp') is not null then
        raise exception 'Expected a new, explicitly confirmed staging database';
    end if;
end;
$$;
create table public.spaces(id uuid primary key, created_by uuid not null references auth.users(id));
create table public.space_members(space_id uuid references public.spaces, user_id uuid references auth.users,
    role text not null, primary key (space_id, user_id));
create table public.collections(id uuid primary key, user_id uuid references auth.users,
    space_id uuid references public.spaces, name text, content_ids text, created_at timestamptz default now());
create table public.bookmarks(id uuid primary key, user_id uuid references auth.users,
    space_id uuid references public.spaces, created_by uuid references auth.users,
    title text, url text, collection_ids text, starred boolean, is_trashed boolean, created_at timestamptz);
alter table public.bookmarks enable row level security;
alter table public.collections enable row level security;
alter table public.spaces enable row level security;
alter table public.space_members enable row level security;
create index stage_recents on public.bookmarks(user_id,space_id,created_at desc,id desc)
    where is_trashed is false;
commit;
