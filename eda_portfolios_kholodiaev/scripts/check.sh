#!/bin/sh
# Each run uses its own Compose namespace and a disposable database.
set -eu
cd "$(dirname "$0")/.."
project="risk-test-$(openssl rand -hex 8)"
POSTGRES_PASSWORD=$(openssl rand -hex 32)
export POSTGRES_PASSWORD POSTGRES_USER=portfolio_test POSTGRES_DB=portfolio_test PORTFOLIO_PORT=0

compose_test() {
    docker compose --env-file /dev/null -p "$project" -f docker-compose.yml "$@"
}
clean_test() {
    compose_test --profile checks down --volumes --rmi local
}
trap clean_test EXIT
trap 'exit 1' INT TERM
compose_test up --build --wait -d api
compose_test --profile checks run --build --rm --no-deps checks
saved_id=$(compose_test exec -T api python - <<'PY'
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

assert os.geteuid() != 0
url = "http://127.0.0.1:8000"
with urlopen(url + "/docs", timeout=10) as docs:
    assert docs.status == 200
req = Request(url + "/forward", Path("example.json").read_bytes(),
              headers={"Content-Type": "application/json"})
with urlopen(req, timeout=30) as response:
    result = json.load(response)
    assert result["allocation"][0]["predicted_volatility"] > 0
    print(result["history_id"])
PY
)
printf 'POST /forward saved history_id=%s\n' "$saved_id"
compose_test restart api
compose_test up -d --wait --no-build api
compose_test exec -T api python - "$saved_id" <<'PY'
import json
import sys
from urllib.request import urlopen

with urlopen("http://127.0.0.1:8000/risk/history?limit=1", timeout=10) as response:
    item = json.load(response)["items"][0]
    assert item["id"] == int(sys.argv[1])
    assert item["model"] == "ridge"
    assert item["allocation"][0]["predicted_volatility"] > 0
    print("History after restart", item["id"])
PY

# Export the tested image before cleanup, only when requested by the release job.
if [ -n "${PORTFOLIO_EXPORT_DIR:-}" ]; then
    revision=$(git rev-parse --verify HEAD)
    mkdir -p "$PORTFOLIO_EXPORT_DIR"
    image="portfolio-risk:$revision"
    docker image tag "$(compose_test images -q api)" "$image"
    docker image save -o "$PORTFOLIO_EXPORT_DIR/portfolio-risk.tar" "$image"
    printf '%s\n' "$revision" > "$PORTFOLIO_EXPORT_DIR/revision.txt"
fi
