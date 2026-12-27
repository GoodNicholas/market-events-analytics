#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ ! -f .env ]; then
    umask 077
    password=$(openssl rand -hex 32)
    (
        set -C
        sed "s/^POSTGRES_PASSWORD=.*/POSTGRES_PASSWORD=$password/" .env.example > .env
    )
fi
docker compose build api
if ! grep -Eq '^(JWT_SECRET|AUTH_(USER|ADMIN)_HASH)=' .env; then
    # Generate hashes inside the image. Only the operator sees the initial passwords.
    auth=$(docker compose run --rm --no-deps -T api python - <<'PY'
import secrets
import sys

from argon2 import PasswordHasher

print("JWT_SECRET=" + secrets.token_urlsafe(32))
hasher = PasswordHasher()
for name in ("user", "admin"):
    password = secrets.token_urlsafe(16)
    print(f"AUTH_{name.upper()}_HASH='{hasher.hash(password)}'")
    print(f"{name}: {password}", file=sys.stderr)
PY
    )
    printf '\n%s\n' "$auth" >> .env
fi
for key in JWT_SECRET AUTH_USER_HASH AUTH_ADMIN_HASH; do
    if ! grep -Eq "^${key}=.{32,}" .env; then
        echo "Check $key in .env or remove all three auth settings to regenerate them." >&2
        exit 1
    fi
done
docker compose up -d --wait --no-build api
docker compose port api 8000
