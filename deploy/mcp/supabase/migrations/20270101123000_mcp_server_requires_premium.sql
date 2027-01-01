-- Forward migration: Gate LinQ MCP server access behind LinQ Premium while
-- keeping non-enforced existing users unaffected under `testers_only` rollout.
--
-- Rollback:
--   1. Restore linq_mcp.bind_personal(uuid) without the public.user_can_use_mcp(subject) check.
--   2. Restore linq_mcp.active_library view without `AND public.user_can_use_mcp(g.user_id)`.
--   3. DROP FUNCTION IF EXISTS public.user_can_use_mcp(uuid);

CREATE OR REPLACE FUNCTION public.user_can_use_mcp(p_user_id uuid)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
    SELECT p_user_id IS NOT NULL
       AND (auth.uid() IS NULL OR p_user_id = auth.uid())
       AND (
           NOT public.is_subscription_enforced_for_user(p_user_id)
           OR public.user_has_premium_entitlement(p_user_id)
       );
$$;

REVOKE ALL ON FUNCTION public.user_can_use_mcp(uuid) FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION public.user_can_use_mcp(uuid) TO authenticated, service_role;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'linq_mcp_login') THEN
        GRANT EXECUTE ON FUNCTION public.user_can_use_mcp(uuid) TO linq_mcp_login;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'linq_mcp_oauth') THEN
        GRANT EXECUTE ON FUNCTION public.user_can_use_mcp(uuid) TO linq_mcp_oauth;
    END IF;
END
$$;

CREATE OR REPLACE FUNCTION linq_mcp.bind_personal(subject uuid)
RETURNS boolean
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $function$
begin
    if not exists (select from linq_mcp.control where enabled) then return false; end if;
    if not public.user_can_use_mcp(subject) then return false; end if;
    insert into linq_mcp.personal_spaces (user_id, space_id)
        select user_id, space_id from linq_mcp.eligible where user_id = subject
        on conflict do nothing;
    perform 1 from linq_mcp.personal_spaces p join linq_mcp.eligible e using (user_id,space_id)
        where p.user_id = subject and not p.blocked order by p.space_id for update of p;
    return found;
end;
$function$;

CREATE OR REPLACE VIEW linq_mcp.active_library AS
SELECT g.user_id,
       p.space_id
FROM linq_mcp.grants g
JOIN linq_mcp.personal_spaces p USING (user_id)
JOIN linq_mcp.eligible e USING (user_id, space_id)
WHERE (SELECT control.enabled FROM linq_mcp.control)
  AND g.user_id = (NULLIF(current_setting('linq.subject', true), ''))::uuid
  AND g.grant_id = (NULLIF(current_setting('linq.grant_id', true), ''))::uuid
  AND g.client_id = current_setting('linq.client_id', true)
  AND p.bound_at <= g.issued_at
  AND NOT p.blocked
  AND g.revoked_at IS NULL
  AND g.expires_at > now()
  AND g.permission = 'library.read'
  AND (
      g.consent_version = 'private-v2'
      OR (
          g.consent_version = 'library-v1'
          AND EXISTS (
              SELECT 1 FROM public.spaces s
              WHERE s.id = p.space_id AND s.name = 'Personal'
          )
      )
  )
  AND public.user_can_use_mcp(g.user_id);
