begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

-- Native clients choose a new loopback port per login. Keep it only until
-- the code is exchanged. Existing web flows retain their fixed callbacks.
alter table linq_mcp.pending add column redirect_uri text;
alter table linq_mcp.codes add column redirect_uri text;
alter table linq_mcp.grants
    drop constraint grants_client_id_check,
    add constraint grants_client_id_check check (
        client_id in ('linq-chatgpt', 'linq-claude', 'https://chatgpt.com/oauth/codex/client.json')
    );

commit;
