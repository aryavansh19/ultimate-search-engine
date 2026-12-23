begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

-- Append bounded AI summary and tag arrays from search_enrichments without
-- granting linq_mcp_login direct table access or altering existing column order.
create or replace view linq_mcp.bookmarks with (security_barrier = true) as
select b.id, left(coalesce(b.title, ''), 512) as title,
       left(b.url, 4097) as url, b.created_at at time zone 'UTC' as saved_at,
       coalesce(b.starred, false) as starred,
       nullif(left(trim(coalesce(se.summary, '')), 400), '') as summary,
       coalesce(
           array(
               select left(trim(elem), 64)
               from jsonb_array_elements_text(
                   case when jsonb_typeof(se.tags) = 'array' then se.tags else '[]'::jsonb end
               ) with ordinality as t(elem, ord)
               where trim(elem) <> '' and ord <= 15
           ),
           '{}'::text[]
       ) as tags
from public.bookmarks b
join linq_mcp.active_library a
    on a.user_id = b.user_id and a.space_id = b.space_id
left join public.search_enrichments se
    on se.bookmark_id = b.id
   and se.user_id = a.user_id
   and se.analysis_status = 'enriched'
where b.created_by = a.user_id and b.is_trashed is false and b.created_at is not null
  and not exists (
      select from public.space_bookmark_user_states h
      where h.bookmark_id = b.id and h.space_id = b.space_id
        and h.user_id = a.user_id and h.is_hidden
  );

-- Prune long-expired or long-revoked grants without granting raw DELETE on
-- linq_mcp.grants to the request-handling OAuth worker role.
create or replace function linq_mcp.prune_grants() returns void
language sql security definer set search_path = '' as $$
    delete from linq_mcp.grants
    where expires_at < now() - interval '7 days'
       or (revoked_at is not null and revoked_at < now() - interval '30 days');
$$;
revoke all on function linq_mcp.prune_grants() from public, anon, authenticated, service_role;
grant execute on function linq_mcp.prune_grants() to linq_mcp_oauth;

commit;
