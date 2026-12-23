begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

-- Store short-lived Supabase Auth PKCE verifier on the cookie-bound pending flow.
alter table linq_mcp.pending add column oauth_verifier text;

commit;
