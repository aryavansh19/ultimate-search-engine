"""Opt-in connector benchmark on the disposable database used by check_isolation."""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import check_isolation as lab


async def seed(size):
    db = await lab.local_db()
    try:
        async with db.transaction():
            await db.execute("set local time zone 'UTC'")
            await db.execute(
                """delete from public.search_enrichments where user_id = $1 and bookmark_id in
                   (select id from public.bookmarks where user_id = $1 and title like 'Fixture %')""",
                lab.A,
            )
            await db.execute(
                "delete from public.bookmarks where user_id=$1 and title like 'Fixture %'", lab.A
            )
            await db.execute(
                """with seed as (
                   insert into public.bookmarks(id,user_id,created_by,space_id,title,url)
                   select gen_random_uuid(),$1,$1,$2,'Fixture '||i,'https://example.org/guide/'||i
                   from generate_series(1,$3::integer) i returning id,user_id)
                   insert into public.search_enrichments(bookmark_id,user_id,summary,tags)
                   select id,user_id,
                     'Guide to battery health and charging, लंबी बैटरी लाइफ. Read the checklist for your laptop.',
                     '["macbook","battery"]' from seed""",
                lab.A, lab.SA, size,
            )
        await db.execute("analyze public.bookmarks; analyze public.search_enrichments")
    finally:
        await db.close()


def run():
    app = lab.build(lab.CONF, lab.ORIGIN, lab.httpx.MockTransport(lab.auth))
    with lab.TestClient(app, base_url=lab.ORIGIN, follow_redirects=False) as client:
        token = lab.signin(client, "linq-chatgpt", next(iter(lab.USERS)))

        def measure(query):
            start = time.monotonic()
            if query:
                response = lab.rpc(client, token, "search_bookmarks", query=query)
            else:
                response = lab.rpc(client, token, "list_bookmarks")
            elapsed = round((time.monotonic() - start) * 1000)
            result = response.json().get("result", {})
            total = result.get("structuredContent", {}).get("total_count")
            print(size, query or "browse", total, elapsed, flush=True)
            # Three original bookmarks include one Hindi enrichment in the isolation fixture.
            expected = {"": size + 3, "बैटरी": size + 1, "missing phrase": 0}.get(query, size)
            assert total == expected

        for size in (100, 1_000, 10_000):
            asyncio.run(seed(size))
            for query in ("", "battery", "बैटरी", "macbook checklist", "missing phrase"):
                measure(query)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(measure, ["battery", "बैटरी"]))


if __name__ == "__main__":
    asyncio.run(lab.prepare())
    try:
        run()
    finally:
        asyncio.run(lab.control("finish"))
