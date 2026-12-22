"""Create synthetic data only in the Docker project on hard-coded loopback ports."""

import asyncio
import os
import secrets
import time
from pathlib import Path
from uuid import UUID

import asyncpg
import httpx
import jwt
from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / ".venv"
EMAIL = "linq-tester@example.com"


async def main():
    secrets_file = dotenv_values(LOCAL / "local-stage.env")
    db_password = secrets_file["LOCAL_DB_SECRET"]
    outfile = LOCAL / "staging-service.env"
    if outfile.exists():
        raise RuntimeError("Staging is already initialized")
    admin = jwt.encode(
        {"role": "service_role", "exp": int(time.time()) + 120},
        secrets_file["LOCAL_AUTH_SECRET"],
        algorithm="HS256",
    )
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:55491", trust_env=False, headers={"Authorization": "Bearer " + admin}
    ) as client:
        users = await client.get("/admin/users")
        users.raise_for_status()
        existing = users.json()["users"]
        if any(user["email"] != EMAIL for user in existing):
            raise RuntimeError("Unexpected users in the local auth service")
        if not existing:
            result = await client.post(
                "/admin/users",
                json={"email": EMAIL, "email_confirm": True, "password": secrets.token_urlsafe(40)},
            )
            result.raise_for_status()
            subject = UUID(result.json()["id"])
        else:
            subject = UUID(existing[0]["id"])
    reader, writer = secrets.token_hex(32), secrets.token_hex(32)
    db = await asyncpg.connect(
        host="127.0.0.1",
        port=55489,
        user="postgres",
        database="postgres",
        password=db_password,
        ssl=False,
    )
    try:
        async with db.transaction():
            await db.execute("set local search_path = public")
            await db.execute(
                "select set_config('linq.stage_confirmation','empty-library-only',true), "
                "set_config('linq.stage_subject',$1,true)",
                str(subject),
            )
            for migration in [
                HERE / "000_empty_library.sql",
                HERE.parent / "001_private_library.sql",
                HERE / "002_seed.sql",
            ]:
                source = migration.read_text(encoding="utf-8")
                # Run all three migrations in one atomic local setup transaction.
                source = source.replace("\nbegin;\n", "\n", 1).removesuffix("commit;\n")
                if "commit;" in source:
                    raise RuntimeError("Expected one outer transaction per migration")
                await db.execute(source)
            await db.execute(f"alter role linq_mcp_login login password '{reader}'")
            await db.execute(f"alter role linq_stage_writer login password '{writer}'")
            print("Synthetic library size", await db.fetchval("select count(*) from public.bookmarks"))
    finally:
        await db.close()
    config = {
        "STAGE_MODE": "loopback",
        "STAGE_ORIGIN": "http://127.0.0.1:55492",
        "STAGE_TESTER": EMAIL,
        "STAGE_SUBJECT": str(subject),
        "STAGE_READER": f"postgresql://linq_mcp_login:{reader}@127.0.0.1:55489/postgres",
        "STAGE_WRITER": f"postgresql://linq_stage_writer:{writer}@127.0.0.1:55489/postgres",
    }
    with os.fdopen(os.open(outfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        for key, value in config.items():
            print(f"{key}={value}", file=stream)


if __name__ == "__main__":
    asyncio.run(main())
