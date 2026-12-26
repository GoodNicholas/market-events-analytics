#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ ! -f .env ]; then
    umask 077
    password=$(openssl rand -hex 32)
    (
        set -C
        sed "s/^POSTGRES_PASSWORD=$/POSTGRES_PASSWORD=$password/" .env.example > .env
    )
fi
docker compose up -d --wait --build api
docker compose port api 8000
