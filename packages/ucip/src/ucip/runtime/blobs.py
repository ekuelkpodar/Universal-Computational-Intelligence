"""Content-addressed blob storage for artifact bytes: local directory (default) or S3-compatible object storage.

``UCIP_ARTIFACT_STORE`` selects the backend:

* unset or ``file://<dir>``: ``<dir>/<sha[:2]>/<sha>`` (default ``$UCIP_HOME/artifacts``);
* ``s3://<bucket>/<prefix>``: objects ``<prefix>/<sha[:2]>/<sha>`` (needs the ``s3`` extra, boto3). Set
  ``UCIP_S3_ENDPOINT_URL`` for MinIO, Ceph or another S3-compatible service. Credentials come from boto3's standard
  chain (environment, shared config, instance/workload identity); UCIP never reads or stores them itself.

Blobs are immutable and keyed by SHA-256, so a write of existing content is a no-op and readers verify the hash.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_SHA = re.compile(r"[0-9a-f]{64}")


def _check(sha: str) -> str:
    if not _SHA.fullmatch(sha):
        raise ValueError("blob key must be a lowercase hex SHA-256")
    return sha


class BlobStore:
    def put(self, sha: str, data: bytes) -> None:
        raise NotImplementedError

    def get(self, sha: str) -> bytes:
        raise NotImplementedError

    def exists(self, sha: str) -> bool:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    def list(self) -> Iterator[tuple[str, float]]:
        """Every stored digest with its modification time (seconds since the epoch)."""
        raise NotImplementedError

    def delete(self, sha: str) -> None:
        raise NotImplementedError


class LocalBlobStore(BlobStore):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, sha: str) -> Path:
        sha = _check(sha)
        return self.root / sha[:2] / sha

    def put(self, sha: str, data: bytes) -> None:
        path = self._path(sha)
        if path.exists():
            return
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(f"{sha}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get(self, sha: str) -> bytes:
        return self._path(sha).read_bytes()

    def exists(self, sha: str) -> bool:
        return self._path(sha).exists()

    def describe(self) -> dict[str, Any]:
        return {"backend": "local", "root": str(self.root)}

    def list(self) -> Iterator[tuple[str, float]]:
        for p in self.root.glob("??/*"):
            if _SHA.fullmatch(p.name):
                yield p.name, p.stat().st_mtime

    def delete(self, sha: str) -> None:
        self._path(sha).unlink(missing_ok=True)


class S3BlobStore(BlobStore):
    def __init__(self, bucket: str, prefix: str = "", *, endpoint_url: str | None = None, client: Any = None) -> None:
        if client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - depends on the optional extra
                raise RuntimeError("UCIP_ARTIFACT_STORE is an s3:// URL; install the 's3' extra (boto3)") from exc
            client = boto3.client("s3", endpoint_url=endpoint_url)
        self.client, self.bucket = client, bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url

    def _key(self, sha: str) -> str:
        sha = _check(sha)
        return f"{self.prefix}/{sha[:2]}/{sha}" if self.prefix else f"{sha[:2]}/{sha}"

    def exists(self, sha: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(sha))
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise

    def put(self, sha: str, data: bytes) -> None:
        if self.exists(sha):
            return
        self.client.put_object(Bucket=self.bucket, Key=self._key(sha), Body=data,
                               ContentType="application/octet-stream", Metadata={"sha256": sha})

    def get(self, sha: str) -> bytes:
        from botocore.exceptions import ClientError

        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._key(sha))["Body"].read()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                raise FileNotFoundError(sha) from None
            raise

    def list(self) -> Iterator[tuple[str, float]]:
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket,
                                                                      Prefix=f"{self.prefix}/" if self.prefix else "")
        for page in pages:
            for obj in page.get("Contents", []):
                name = obj["Key"].rsplit("/", 1)[-1]
                if _SHA.fullmatch(name):
                    yield name, obj["LastModified"].timestamp()

    def delete(self, sha: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self._key(sha))

    def describe(self) -> dict[str, Any]:
        return {"backend": "s3", "bucket": self.bucket, "prefix": self.prefix, "endpoint_url": self.endpoint_url}


def blob_store_from_env(default_root: Path) -> BlobStore:
    return blob_store_from_spec(os.environ.get("UCIP_ARTIFACT_STORE", ""), default_root)


def blob_store_from_spec(spec: str, default_root: Path) -> BlobStore:
    """``file://<dir>``, ``s3://<bucket>/<prefix>``, or empty for ``default_root``."""
    spec = spec.strip()
    if not spec:
        return LocalBlobStore(default_root)
    if spec.startswith("file://"):
        return LocalBlobStore(Path(spec[len("file://"):]).expanduser())
    if spec.startswith("s3://"):
        bucket, _, prefix = spec[len("s3://"):].partition("/")
        if not bucket:
            raise ValueError("UCIP_ARTIFACT_STORE=s3://<bucket>/<prefix>: bucket missing")
        return S3BlobStore(bucket, prefix, endpoint_url=os.environ.get("UCIP_S3_ENDPOINT_URL") or None)
    raise ValueError("UCIP_ARTIFACT_STORE must be file://<dir> or s3://<bucket>/<prefix>")
