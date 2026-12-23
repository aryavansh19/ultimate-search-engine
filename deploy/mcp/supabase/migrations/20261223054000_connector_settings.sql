begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

-- The app can see the names of its own authorized clients, never token or grant data.
create function public.linq_connected_assistants(expected_user uuid)
returns setof text language sql stable security definer set search_path = '' as $$
    select distinct client_id from linq_mcp.grants
    where user_id = (select auth.uid()) and user_id = expected_user
      and revoked_at is null and expires_at > now()
$$;

-- Match the consent screen's "all connections for this assistant" behavior.
-- A stale confirmation must not apply to a subsequently signed-in account.
create function public.linq_disconnect_assistant(expected_user uuid, assistant text)
returns boolean language plpgsql security definer set search_path = '' as $$
begin
    if expected_user is null or auth.uid() is distinct from expected_user then
        return false;
    end if;
    delete from linq_mcp.pending where user_id = expected_user and client_id = assistant;
    delete from linq_mcp.codes where user_id = expected_user and client_id = assistant;
    update linq_mcp.grants set revoked_at = now()
    where user_id = expected_user and client_id = assistant and revoked_at is null;
    return true;
end;
$$;

revoke all on function public.linq_connected_assistants(uuid),
    public.linq_disconnect_assistant(uuid, text) from public, anon, service_role;
grant execute on function public.linq_connected_assistants(uuid),
    public.linq_disconnect_assistant(uuid, text) to authenticated;
commit;
