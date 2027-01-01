-- Additive MCP Premium status RPCs (fail-closed, zero table privilege expansion).
-- Apply BEFORE deploying Python connector changes that call linq_mcp.can_use_mcp / library_status.
--
-- Rollback:
--   DROP FUNCTION IF EXISTS linq_mcp.library_status();
--   DROP FUNCTION IF EXISTS linq_mcp.can_use_mcp(uuid);

CREATE OR REPLACE FUNCTION linq_mcp.can_use_mcp(subject uuid)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
    SELECT COALESCE(public.user_can_use_mcp(subject), false);
$$;

REVOKE ALL ON FUNCTION linq_mcp.can_use_mcp(uuid) FROM PUBLIC, anon, authenticated, service_role;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'linq_mcp_oauth') THEN
        GRANT EXECUTE ON FUNCTION linq_mcp.can_use_mcp(uuid) TO linq_mcp_oauth;
    END IF;
END;
$$;

-- Returns 'ok', 'premium_required', or 'access_denied'.
-- Grant validity and kill-switch checks run first so revoked/expired callers never learn entitlement state.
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
    WHERE g.user_id = nullif(current_setting('linq.subject', true), '')::uuid
      AND g.grant_id = nullif(current_setting('linq.grant_id', true), '')::uuid
      AND g.client_id = current_setting('linq.client_id', true)
      AND g.revoked_at IS NULL
      AND g.expires_at > now()
      AND g.permission = 'library.read'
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
