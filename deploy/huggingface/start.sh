#!/bin/sh
# Refuse to serve publicly without authentication: with no valid UCIP_API_KEYS entry the server would run in
# local-development mode, where every request has admin rights.
set -e
python - <<'PY'
import os, sys
from ucip.core.access import ROLE_RANK
valid = [p for p in (i.strip().split(":") for i in os.environ.get("UCIP_API_KEYS", "").split(",") if i.strip())
         if len(p) >= 2 and p[1] in ROLE_RANK and len(p[0]) >= 24]
if not valid:
    sys.exit("UCIP_API_KEYS must hold at least one '<key>:<role>[:<name>]' entry with a key of 24+ characters; "
             "refusing to start without authentication.")
print(f"auth enabled: {len(valid)} key(s) from UCIP_API_KEYS")
PY
exec ucip serve --host 0.0.0.0 --port 8000 --isolation process
