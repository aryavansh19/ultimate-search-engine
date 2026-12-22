-- Run after the private library migration. Supply the independent Supabase Auth user UUID.
begin;
set local search_path = public;
create role linq_stage_writer nologin noinherit nobypassrls;
grant usage on schema linq_mcp to linq_stage_writer;
grant select,insert,update(revoked_at) on linq_mcp.grants to linq_stage_writer;

do $$
declare
    tester uuid := current_setting('linq.stage_subject')::uuid;
    personal uuid := gen_random_uuid();
    design uuid := gen_random_uuid();
    reading uuid := gen_random_uuid();
begin
    if current_setting('linq.stage_confirmation', true) is distinct from 'empty-library-only'
        or exists(select from public.bookmarks) or exists(select from linq_mcp.personal_spaces)
        or not exists(select from auth.users where id=tester and email_confirmed_at is not null) then
        raise exception 'Expected a confirmed staging tester and empty sample library';
    end if;
    insert into public.spaces values (personal,tester);
    insert into public.space_members values (personal,tester,'owner');
    insert into linq_mcp.personal_spaces values (tester,personal);
    insert into public.bookmarks
    select gen_random_uuid(),tester,personal,tester,
        (case when n%2=0 then 'Design reference ' else 'Reading list article ' end)||n,
        'https://example.org/library/'||n, (case when n%2=0 then design else reading end)::text,
        n%7=0, false,now()-n*interval '1 minute'
    from generate_series(1,10000) n;
    insert into public.collections(id,user_id,space_id,name,content_ids)
        select collection_ids::uuid,tester,personal,
            case when collection_ids=design::text then 'Design' else 'Reading' end,
            string_agg(id::text,',') from public.bookmarks where user_id=tester group by collection_ids;
end;
$$;
update linq_mcp.control set enabled=true;
commit;
