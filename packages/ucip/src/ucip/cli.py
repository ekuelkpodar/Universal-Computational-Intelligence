"""`ucip` command-line interface."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ucip", description="Universal Computational Intelligence Platform")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the API server (and the built web workbench)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--isolation", choices=["process", "thread"], default="process")
    sub.add_parser("engines", help="list engines and algorithm availability")
    r = sub.add_parser("run", help="run an algorithm locally: ucip run ENGINE ALGORITHM '{json inputs}'")
    r.add_argument("engine")
    r.add_argument("algorithm")
    r.add_argument("inputs", nargs="?", default="{}")
    r.add_argument("--seed", type=int, default=0)
    sub.add_parser("catalog", help="regenerate docs/ENGINE_CATALOG.md and docs/ALGORITHM_CATALOG.md")
    sub.add_parser("mcp", help="run the MCP server over stdio")
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        import os

        import uvicorn

        os.environ["UCIP_ISOLATION"] = args.isolation
        from ucip.api.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0
    if args.cmd == "engines":
        from ucip.core.registry import get_registry

        for md in get_registry().describe_all():
            avail = sum(a.available for a in md.algorithms)
            print(f"{md.number:02d} {md.id:24s} {md.status.value:13s} {avail}/{len(md.algorithms)} algorithms available")
        return 0
    if args.cmd == "run":
        from ucip.core.registry import get_registry
        from ucip.core.schemas import EngineRequest

        res = get_registry().get(args.engine).execute(EngineRequest(engine_id=args.engine, algorithm_id=args.algorithm,
                                                                    inputs=json.loads(args.inputs), seed=args.seed))
        json.dump(res.model_dump(mode="json", exclude={"visualizations"}), sys.stdout, indent=2)
        print()
        return 0 if res.status.value == "succeeded" else 1
    if args.cmd == "catalog":
        from ucip.docs_gen import write_catalogs

        print("\n".join(write_catalogs()))
        return 0
    if args.cmd == "mcp":
        from ucip.mcp.server import main as mcp_main

        mcp_main()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
