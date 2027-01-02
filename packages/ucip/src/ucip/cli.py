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
    m = sub.add_parser("migrate-store", help="copy a store into an empty one (e.g. SQLite to PostgreSQL) and verify it")
    m.add_argument("--source-home", help="UCIP_HOME of the source (default: UCIP_HOME or ~/.ucip)")
    m.add_argument("--source-database-url", default="", help="postgresql:// source; default: SQLite in the source home")
    m.add_argument("--source-artifacts", default="", help="file://<dir> or s3://<bucket>/<prefix>; default: <source home>/artifacts")
    m.add_argument("--target-database-url", default="", help="postgresql:// target; default: SQLite in --target-home")
    m.add_argument("--target-home", help="UCIP_HOME for a SQLite target (default: the source home)")
    m.add_argument("--target-artifacts", default="", help="where artifact bytes go; default: the source's artifact store")
    rs = sub.add_parser("rescore-investigations",
                        help="replay legacy investigations under the current scoring policy (dry run unless --apply)")
    rs.add_argument("--apply", action="store_true", help="write linked corrected records and legacy labels")
    rs.add_argument("--summary", action="store_true", help="print counts and conclusion changes only")
    bx = sub.add_parser("bundle-export", help="write an investigation's RO-Crate research bundle into an empty directory")
    bx.add_argument("investigation_id")
    bx.add_argument("out_dir")
    bx.add_argument("--include-data", action="store_true", help="include dataset bytes when the dataset declares a licence")
    bx.add_argument("--license", default=None, help="licence URI for the bundle as a whole (default NOASSERTION)")
    bv = sub.add_parser("bundle-verify", help="verify a research bundle offline (digests, crate, chain references)")
    bv.add_argument("bundle_dir")
    bv.add_argument("--deep", action="store_true", help="also re-derive every held-out score from the evidence bytes")
    st = sub.add_parser("study-structural-change", help="run the M5 flagship study (synthetic, offline) into OUT")
    st.add_argument("out_dir")
    st.add_argument("--large", action="store_true", help="opt-in larger benchmark (more seeds, 90 days)")
    sv = sub.add_parser("study-verify", help="clean replay of a study directory: regenerate and compare its digest")
    sv.add_argument("out_dir")
    bk = sub.add_parser("backup", help="copy the configured store into a new directory (SQLite + bytes + manifest)")
    bk.add_argument("out_dir")
    rd = sub.add_parser("restore-drill", help="restore a backup into a fresh store and verify every row and byte")
    rd.add_argument("backup_dir")
    rd.add_argument("--into", default=None, help="restore here instead of a temporary directory")
    og = sub.add_parser("orphans", help="list (or with --delete, remove) artifact bytes no record refers to")
    og.add_argument("--delete", action="store_true")
    og.add_argument("--grace-s", type=float, default=None, help="only bytes older than this (default 24 h)")
    ri = sub.add_parser("rls-install", help="enable PostgreSQL row-level security (run as the table owner)")
    ri.add_argument("--admin-database-url", required=True)
    ri.add_argument("--app-role", required=True, help="the non-owner role the API connects as")
    es = sub.add_parser("evidence-summary", help="print an investigation's evidence summary (ucip.result-summary/1)")
    es.add_argument("investigation_id")
    sub.add_parser("queue-maintain", help="requeue jobs whose worker lease expired and publish pending results")
    lit = sub.add_parser("literature", help="answer from a local licensed corpus with passage citations, or abstain")
    lit.add_argument("question")
    lit.add_argument("--corpus", default=None, help="corpus JSON (default: the bundled synthetic fixtures)")
    args = ap.parse_args(argv)

    if args.cmd in ("backup", "orphans", "queue-maintain"):
        from ucip.runtime import durability
        from ucip.runtime.store import Store

        store = Store()
        if args.cmd == "backup":
            res = durability.backup(store, args.out_dir, progress=lambda m: print(m, file=sys.stderr))
            print(json.dumps({"backup": args.out_dir, "rows": {t: v["rows"] for t, v in res["tables"].items()},
                              "artifacts": len(res["artifacts"]), "next": f"ucip restore-drill {args.out_dir}"},
                             indent=2))
        elif args.cmd == "orphans":
            kw = {"grace_s": args.grace_s} if args.grace_s is not None else {}
            print(json.dumps(durability.collect_orphans(store, dry_run=not args.delete, **kw), indent=2))
        else:
            from ucip.runtime import leases

            print(json.dumps({**leases.reap_expired(store), "published": leases.publish_pending(store)}, indent=2))
        return 0
    if args.cmd == "literature":
        from ucip.knowledge import literature as LIT

        a = LIT.answer(LIT.load(args.corpus or LIT.FIXTURE), args.question)
        print(json.dumps(a, indent=2))
        return 0 if a["status"] != "abstained" else 3
    if args.cmd == "evidence-summary":
        from ucip.sdk.client import UCIP

        print(json.dumps(UCIP.local().evidence_summary(args.investigation_id), indent=2, default=str))
        return 0
    if args.cmd == "restore-drill":
        from ucip.runtime.durability import restore_drill

        rep = restore_drill(args.backup_dir, into=args.into)
        print(json.dumps(rep, indent=2))
        return 0 if rep["verified"] else 1
    if args.cmd == "rls-install":
        from ucip.runtime import rls

        rls.install(args.admin_database_url, args.app_role)
        print(f"row-level security enabled on {len(rls.RLS_TABLES)} tables for role {args.app_role}")
        return 0

    if args.cmd == "study-structural-change":
        from ucip.studies.structural_change import LARGE, StudyConfig, run_study

        res = run_study(LARGE if args.large else StudyConfig(), out_dir=args.out_dir)
        print(json.dumps({"verdict": res["verdict"], "results_digest": res["results_digest"],
                          "report": f"{args.out_dir}/REPORT.md", "wall_s": round(res["wall_s"], 1)}, indent=2))
        return 0
    if args.cmd == "study-verify":
        from ucip.studies.structural_change import verify

        rep = verify(args.out_dir)
        print(json.dumps(rep, indent=2))
        return 0 if rep["reproduced"] else 1

    if args.cmd == "bundle-export":
        from ucip.evidence.bundle import export_bundle
        from ucip.runtime.platform import Platform

        res = export_bundle(Platform(), args.investigation_id, args.out_dir, include_data=args.include_data,
                            license=args.license)
        json.dump(res, sys.stdout, indent=2)
        print()
        return 0
    if args.cmd == "bundle-verify":
        from ucip.evidence.verify_bundle import main as verify_main

        return verify_main([args.bundle_dir] + (["--deep"] if args.deep else []))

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
        from ucip.core.errors import EngineNotFoundError, UCIPError
        from ucip.core.registry import get_registry
        from ucip.core.schemas import EngineRequest

        # mistakes in the command line get one line on stderr and exit status 2, not a traceback
        try:
            inputs = json.loads(args.inputs)
        except json.JSONDecodeError as exc:
            print(f"ucip run: inputs are not valid JSON ({exc.msg} at character {exc.pos + 1}); "
                  """write them as a JSON object, e.g. '{"expression": "x", "lower": 0, "upper": 1}'""", file=sys.stderr)
            return 2
        if not isinstance(inputs, dict):
            print(f"ucip run: inputs must be a JSON object, not {type(inputs).__name__}", file=sys.stderr)
            return 2
        try:
            engine = get_registry().get(args.engine)
            res = engine.execute(EngineRequest(engine_id=args.engine, algorithm_id=args.algorithm, inputs=inputs,
                                               seed=args.seed))
        except EngineNotFoundError as exc:
            print(f"ucip run: {exc}; `ucip engines` lists them", file=sys.stderr)
            return 2
        except UCIPError as exc:  # an unknown algorithm's message already lists the engine's algorithms
            print(f"ucip run: {exc}", file=sys.stderr)
            return 2
        json.dump(res.model_dump(mode="json", exclude={"visualizations"}), sys.stdout, indent=2)
        print()
        return 0 if res.status.value == "succeeded" else 1
    if args.cmd == "catalog":
        from ucip.docs_gen import write_catalogs

        print("\n".join(write_catalogs()))
        return 0
    if args.cmd == "migrate-store":
        from pathlib import Path

        from ucip.runtime.blobs import blob_store_from_spec
        from ucip.runtime.migrate import MigrationError, migrate_store
        from ucip.runtime.store import Store, ucip_home

        src_home = Path(args.source_home).expanduser() if args.source_home else ucip_home()
        src_blobs = blob_store_from_spec(args.source_artifacts, src_home / "artifacts")
        dst_home = Path(args.target_home).expanduser() if args.target_home else src_home
        dst_blobs = blob_store_from_spec(args.target_artifacts, dst_home / "artifacts") if args.target_artifacts else src_blobs
        if not args.target_database_url and dst_home == src_home and not args.source_database_url:
            print("error: give --target-database-url or a different --target-home", file=sys.stderr)
            return 2
        try:
            report = migrate_store(Store(src_home, database_url=args.source_database_url, blobs=src_blobs),
                                   Store(dst_home, database_url=args.target_database_url, blobs=dst_blobs))
        except MigrationError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(report.summary())
        return 0
    if args.cmd == "rescore-investigations":
        from ucip.discovery.rescore import rescore
        from ucip.runtime.platform import Platform

        report = rescore(Platform(isolation="thread", max_workers=1), apply=args.apply)
        if args.summary:
            report = {**{k: report[k] for k in ("tool", "policy", "dry_run", "counts")},
                      "conclusion_changes": [c for r in report["records"] for c in r.get("conclusion_changes", [])]}
        json.dump(report, sys.stdout, indent=2, default=str)
        print()
        return 0
    if args.cmd == "mcp":
        from ucip.mcp.server import main as mcp_main

        mcp_main()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
