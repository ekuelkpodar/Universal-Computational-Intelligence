"""Deploy the static showcase (site/) or the app proxy as a Cloudflare Worker and attach a custom domain.

Uses only the Cloudflare REST API with an API token (Workers Scripts edit, Workers Routes edit, DNS edit,
Zone read on the domain's zone). The token is read from CLOUDFLARE_API_TOKEN, or injected by an HTTPS
proxy. Nothing else is needed: no wrangler, no build step.

    python scripts/deploy_cloudflare.py showcase --account ACCOUNT_ID --hostname example.com --hostname www.example.com
    python scripts/deploy_cloudflare.py proxy --account ACCOUNT_ID --hostname app.example.com --upstream https://owner-space.hf.space
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
API = "https://api.cloudflare.com/client/v4"
COMPAT = "2026-12-01"


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {os.environ.get('CLOUDFLARE_API_TOKEN', 'proxy-injected')}"
    return s


def _check(r: requests.Response) -> dict:
    d = r.json()
    if not d.get("success"):
        sys.exit(f"{r.request.method} {r.url}: {r.status_code} {d.get('errors')}")
    return d["result"]


def showcase_parts(site: pathlib.Path) -> list:
    files = sorted(f for f in site.rglob("*") if f.is_file() and not f.name.startswith("_"))
    imports, table, parts = [], [], []
    for i, f in enumerate(files):
        rel = f.relative_to(site).as_posix()
        text = f.suffix in (".html", ".txt", ".xml", ".css", ".js", ".svg")
        imports.append(f'import f{i} from "./site/{rel}";')
        table.append(f'  "/{rel}": f{i},')
        parts.append((f"site/{rel}", (f"site/{rel}", f.read_bytes(), "text/plain" if text else "application/octet-stream")))
    entry = "\n".join([*imports, 'import { serve } from "./showcase_worker.js";', "const FILES = {", *table, "};",
                       "export default { fetch: (request) => serve(FILES, request) };", ""])
    worker = (ROOT / "deploy" / "cloudflare" / "showcase_worker.js").read_bytes()
    return [("entry.js", ("entry.js", entry.encode(), "application/javascript+module")),
            ("showcase_worker.js", ("showcase_worker.js", worker, "application/javascript+module")), *parts]


def proxy_parts(upstream: str) -> list:
    code = (ROOT / "deploy" / "cloudflare" / "proxy_worker.js").read_text().replace("__UPSTREAM__", upstream.rstrip("/"))
    return [("entry.js", ("entry.js", code.encode(), "application/javascript+module"))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["showcase", "proxy"])
    ap.add_argument("--account", required=True)
    ap.add_argument("--hostname", action="append", required=True, help="custom domain(s) to attach")
    ap.add_argument("--name", help="Worker name (default ucip-showcase / ucip-app-proxy)")
    ap.add_argument("--upstream", help="proxy only: the origin to forward to")
    args = ap.parse_args()
    s = _session()
    name = args.name or ("ucip-showcase" if args.kind == "showcase" else "ucip-app-proxy")
    if args.kind == "proxy" and not args.upstream:
        sys.exit("--upstream is required for the proxy")
    parts = showcase_parts(ROOT / "site") if args.kind == "showcase" else proxy_parts(args.upstream)
    meta = {"main_module": "entry.js", "compatibility_date": COMPAT}
    r = s.put(f"{API}/accounts/{args.account}/workers/scripts/{name}",
              files=[("metadata", (None, json.dumps(meta), "application/json")), *parts], timeout=300)
    res = _check(r)
    print(f"uploaded Worker {name} ({res.get('id')}, {sum(len(p[1][1]) for p in parts) // 1024} KiB)")
    zones = {}
    for host in args.hostname:
        apex = ".".join(host.split(".")[-2:])
        if apex not in zones:
            zones[apex] = _check(s.get(f"{API}/zones", params={"name": apex}, timeout=60))[0]["id"]
        _check(s.put(f"{API}/accounts/{args.account}/workers/domains",
                     json={"hostname": host, "service": name, "zone_id": zones[apex], "environment": "production"},
                     timeout=60))
        print(f"attached https://{host}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
