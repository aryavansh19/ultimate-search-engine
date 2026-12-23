begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

-- Each completed PKCE exchange owns a distinct grant. Existing tokens stay valid.
create index grants_by_client on linq_mcp.grants(user_id,client_id) where revoked_at is null;
drop index linq_mcp.one_active_connection;

-- Preserve the narrower consent of codes issued during a rolling deployment.
alter table linq_mcp.codes add column consent_version text not null default 'library-v1'
    check (consent_version in ('library-v1','private-v2'));
grant insert(consent_version) on linq_mcp.grants to linq_mcp_oauth;

-- A sole remaining member is not evidence that a space has always been private.
create or replace view linq_mcp.eligible with (security_barrier = true) as
select u.id as user_id, s.id as space_id
from auth.users u
join public.spaces s on s.created_by = u.id
join public.space_members mine on mine.space_id = s.id and mine.user_id = u.id and mine.role = 'owner'
where u.email_confirmed_at is not null and u.deleted_at is null
  and (u.banned_until is null or u.banned_until <= now())
  and not exists (select from public.space_members m where m.space_id = s.id and m.user_id is distinct from u.id)
  and not exists (select from public.space_invites i where i.space_id = s.id)
  and not exists (select from public.space_invitations i where i.space_id = s.id)
  and not exists (
      select from public.space_events ev
      where ev.space_id = s.id and ev.event_type in ('member_joined','member_left','member_removed')
  );

-- Old approvals never gain access to a differently named private space.
create or replace view linq_mcp.active_library with (security_barrier = true) as
select g.user_id, p.space_id from linq_mcp.grants g
join linq_mcp.personal_spaces p using (user_id)
join linq_mcp.eligible e using (user_id,space_id)
where (select enabled from linq_mcp.control)
  and g.user_id = nullif(current_setting('linq.subject', true), '')::uuid
  and g.grant_id = nullif(current_setting('linq.grant_id', true), '')::uuid
  and g.client_id = current_setting('linq.client_id', true)
  and p.bound_at <= g.issued_at and not p.blocked and g.revoked_at is null and g.expires_at > now()
  and g.permission = 'library.read' and (
      g.consent_version = 'private-v2'
      or (g.consent_version = 'library-v1' and exists (
          select from public.spaces s where s.id = p.space_id and s.name = 'Personal'
      ))
  );

create or replace view linq_mcp.bookmarks with (security_barrier = true) as
select b.id, left(coalesce(b.title, ''), 512) as title,
       left(b.url, 4097) as url, b.created_at at time zone 'UTC' as saved_at,
       coalesce(b.starred, false) as starred
from public.bookmarks b join linq_mcp.active_library a
    on a.user_id = b.user_id and a.space_id = b.space_id
where b.created_by = a.user_id and b.is_trashed is false and b.created_at is not null
  and not exists (
      select from public.space_bookmark_user_states h
      where h.bookmark_id = b.id and h.space_id = b.space_id
        and h.user_id = a.user_id and h.is_hidden
  );

create or replace view linq_mcp.memberships with (security_barrier = true) as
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
  and c.id::text = any(string_to_array(lower(b.collection_ids), ','))
  and not exists (
      select from public.space_bookmark_user_states h
      where h.bookmark_id = b.id and h.space_id = b.space_id
        and h.user_id = a.user_id and h.is_hidden
  );

commit;
