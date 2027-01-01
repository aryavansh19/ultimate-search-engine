-- Restore security_barrier=true on linq_mcp.active_library (reset by 20270101123000)
-- and harden linq_mcp.library_status() so banned/deleted/unconfirmed/blocked/invalid-consent
-- callers always receive 'access_denied' rather than learning entitlement state.
--
-- Rollback:
--   Restore previous linq_mcp.library_status() definition from 20270101161000.
--   (Do not remove security_barrier = true on linq_mcp.active_library.)

ALTER VIEW linq_mcp.active_library SET (security_barrier = true);

CREATE OR REPLACE FUNCTION linq_mcp.library_status()
RETURNS text
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
DECLARE
    v_user_id uuid;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM linq_mcp.control WHERE enabled) THEN
        RETURN 'access_denied';
    END IF;

    SELECT g.user_id
      INTO v_user_id
    FROM linq_mcp.grants g
    JOIN linq_mcp.personal_spaces p ON p.user_id = g.user_id
    JOIN linq_mcp.eligible e ON e.user_id = g.user_id AND e.space_id = p.space_id
    WHERE g.user_id = nullif(current_setting('linq.subject', true), '')::uuid
      AND g.grant_id = nullif(current_setting('linq.grant_id', true), '')::uuid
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
    LIMIT 1;

    IF v_user_id IS NULL THEN
        RETURN 'access_denied';
    END IF;

    IF NOT COALESCE(public.user_can_use_mcp(v_user_id), false) THEN
        RETURN 'premium_required';
    END IF;

    IF EXISTS (SELECT 1 FROM linq_mcp.active_library) THEN
        RETURN 'ok';
    END IF;

    RETURN 'access_denied';
END;
$$;

REVOKE ALL ON FUNCTION linq_mcp.library_status() FROM PUBLIC, anon, authenticated, service_role;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'linq_mcp_login') THEN
        GRANT EXECUTE ON FUNCTION linq_mcp.library_status() TO linq_mcp_login;
    END IF;
END;
$$;
