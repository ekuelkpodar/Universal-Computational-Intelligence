"""Create or update the Hugging Face Docker Space that runs the UCIP server.

Uploads the files the image needs (deploy/huggingface/{Dockerfile,README.md,start.sh} at the Space root,
plus pyproject.toml, packages/, apps/, docs/ text and domains/ from git), and on first use creates an admin
API key, stores it as the Space secret UCIP_API_KEYS and writes it to --key-file (mode 600). The server
refuses to start without that secret (deploy/huggingface/start.sh).

    python scripts/deploy_hf_space.py --space OWNER/NAME --key-file ~/ucip_admin_key.txt

The Hugging Face token is read from HF_TOKEN, or injected by an HTTPS proxy.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import secrets
import subprocess  # nosec B404: fixed git command
import sys

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREES = ("pyproject.toml", "packages", "apps", "docs", "domains")


def files() -> list[tuple[str, pathlib.Path]]:
    tracked = subprocess.run(["git", "ls-files", *TREES], cwd=ROOT, check=True, capture_output=True,  # nosec B603 B607
                             text=True).stdout.split()
    out = [(p, ROOT / p) for p in tracked if not p.startswith("docs/images/")]
    out += [(n, ROOT / "deploy" / "huggingface" / n) for n in ("Dockerfile", "README.md", "start.sh")]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="OWNER/NAME")
    ap.add_argument("--key-file", required=True, help="where to write a newly created admin key")
    ap.add_argument("--new-key", action="store_true", help="replace the admin key even if the Space has one")
    args = ap.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN", "proxy-injected"))
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    key_path = pathlib.Path(args.key_file).expanduser()
    if args.new_key or not key_path.exists():
        key = secrets.token_urlsafe(32)
        api.add_space_secret(args.space, "UCIP_API_KEYS", f"{key}:admin:owner",
                             description="UCIP admin API key (key:role:name)")
        key_path.write_text(key + "\n")
        key_path.chmod(0o600)
        print(f"created a new admin key; it is in {key_path}")
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for rel, p in files()]
    commit = api.create_commit(args.space, repo_type="space", operations=ops,
                               commit_message=f"Deploy UCIP {subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()}")  # nosec B603 B607
    print(f"uploaded {len(ops)} files: {commit.commit_url}")
    print(f"Space: https://huggingface.co/spaces/{args.space}  (builds for several minutes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
