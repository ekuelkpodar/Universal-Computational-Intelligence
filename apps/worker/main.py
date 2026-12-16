"""Standalone worker entry point (research-server mode).

In local mode the API process supervises isolated worker processes itself (forkserver + rlimits),
so no separate worker service is required. A Redis/queue-backed distributed worker pool is planned
(docs/IMPLEMENTATION_STATUS.md, Phase 6); this entry point runs a self-contained job manager useful
for batch execution of queued work from the shared store.
"""

import argparse
import time

from ucip.runtime.platform import Platform


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    plat = Platform(isolation="process", max_workers=args.workers)
    print(f"UCIP worker ready: {plat.jobs.max_workers} isolated slots, store={plat.store.home}")
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
