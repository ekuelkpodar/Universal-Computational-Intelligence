# Hosted deployment

| Address | What it is | Where it runs |
|---|---|---|
| https://universalcomputationalintelligence.com | Static showcase (`site/`) | Cloudflare Worker `ucip-showcase` |
| https://app.universalcomputationalintelligence.com | The workbench and API | Hugging Face Docker Space `ekuelkpodar/ucip` (CPU basic, PRO), reached through the Cloudflare Worker `ucip-app-proxy` |

`www.` redirects to the bare domain.

## Access

The app always runs with authentication. `deploy/huggingface/start.sh` refuses to start unless the Space
secret `UCIP_API_KEYS` holds at least one `<key>:<role>[:<name>]` entry with a key of 24 or more characters,
so it can never fall back to local-development mode (where every request is an admin). Requests without a
valid key get HTTP 401. Enter a key in the workbench under **Settings → API key**.

The first deploy created an `admin` key. To give someone else access, create a `researcher` (run jobs) or
`viewer` (read only) key under **Administration → API keys**; it is shown once. To replace the admin key,
rerun the Space deploy with `--new-key`.

## Limits

- Research software (v0.1), not production-certified: see `docs/IMPLEMENTATION_STATUS.md` and
  `docs/SECURITY_MODEL.md`.
- The Space has no persistent storage: jobs, datasets and keys created through the API are lost when it
  restarts or rebuilds. Keys from `UCIP_API_KEYS` survive.
- A Space on CPU basic sleeps after a period without visits and takes a minute or two to wake; the proxy
  answers 502 with a short message meanwhile.

## Updating

Both scripts use only HTTPS APIs. Tokens come from `CLOUDFLARE_API_TOKEN` and `HF_TOKEN`.

```bash
# showcase (after editing site/)
python scripts/deploy_cloudflare.py showcase --account <ACCOUNT_ID> \
  --hostname universalcomputationalintelligence.com --hostname www.universalcomputationalintelligence.com

# app: upload the current code; the Space rebuilds
python scripts/deploy_hf_space.py --space ekuelkpodar/ucip --key-file ~/ucip_admin_key.txt
# ...or, on a machine without the key file (e.g. a fresh cloud session): upload code only, keep the key.
# Without --code-only a missing key file makes the script create a new admin key, replacing the current one.
python scripts/deploy_hf_space.py --space ekuelkpodar/ucip --code-only

# app proxy (only if the Space address changes)
python scripts/deploy_cloudflare.py proxy --account <ACCOUNT_ID> \
  --hostname app.universalcomputationalintelligence.com --upstream https://ekuelkpodar-ucip.hf.space
```

The Cloudflare token needs Workers Scripts edit, Workers Routes edit, DNS edit and Zone read on the zone, and
Account Settings read. The Hugging Face token needs write access to repositories in your namespace.
