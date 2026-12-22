create schema auth;
alter role postgres set search_path = auth, public;
