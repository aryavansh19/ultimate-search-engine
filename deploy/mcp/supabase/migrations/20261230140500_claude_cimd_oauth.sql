begin;
set local lock_timeout = '2s';
set local statement_timeout = '15s';

-- Pin Claude's CIMD client_id alongside existing clients.
alter table linq_mcp.grants
    drop constraint grants_client_id_check,
    add constraint grants_client_id_check check (
        client_id in (
            'linq-chatgpt',
            'linq-claude',
            'https://chatgpt.com/oauth/codex/client.json',
            'https://glama.ai/mcp/inspector/oauth/client-metadata.json',
            'https://glama.ai/api/app/mcp/oauth/client-metadata.json',
            'https://claude.ai/oauth/mcp-oauth-client-metadata'
        )
    );

commit;
