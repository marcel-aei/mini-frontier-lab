"""The object store for GPU runs: data in, checkpoints and results out, on every provider.

Paths are ``gs://bucket/key`` URLs, because the store is the project's GCS bucket. A machine
reaches it in one of two ways:

- **gcloud** on a GCP machine, with the machine's own service account (no key anywhere);
- **S3** from any other provider, through the bucket's S3-compatible endpoint with an HMAC key
  that only this bucket accepts (``STORE_ACCESS_KEY_ID``, ``STORE_SECRET_ACCESS_KEY``,
  ``STORE_ENDPOINT``). The same three variables point the lab at any other S3 store.

``backend()`` picks S3 when the three variables are set, gcloud otherwise. The CLI serves the
startup script: ``python -m lab.core.store up LOCAL gs://...`` and ``down gs://... LOCAL``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

S3_VARS = ("STORE_ENDPOINT", "STORE_ACCESS_KEY_ID", "STORE_SECRET_ACCESS_KEY")


def backend(env=os.environ) -> str:
    return "s3" if all(env.get(v) for v in S3_VARS) else "gcloud"


def split(url: str) -> tuple[str, str]:
    """``gs://bucket/a/b`` -> (``bucket``, ``a/b``)."""
    if not url.startswith("gs://"):
        raise ValueError(f"not a store URL: {url}")
    bucket, _, key = url[5:].partition("/")
    return bucket, key


def _s3():
    import boto3  # only on the training machine (startup script installs it)
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.environ["STORE_ENDPOINT"],
        aws_access_key_id=os.environ["STORE_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["STORE_SECRET_ACCESS_KEY"],
        region_name="auto",
        # GCS's S3 endpoint rejects the checksums that recent boto3 adds to every request
        config=Config(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def check(remote: str) -> None:
    """Write, read and delete one small object under ``remote`` with the S3 key: run before a
    machine starts, so that a wrong key fails in seconds and not after the machine is paid."""
    bucket, key = split(remote.rstrip("/") + "/store-check")
    s3 = _s3()
    s3.put_object(Bucket=bucket, Key=key, Body=b"ok")
    assert s3.get_object(Bucket=bucket, Key=key)["Body"].read() == b"ok"
    s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    s3.delete_object(Bucket=bucket, Key=key)
    print(f"store: {remote} is reachable with the S3 key")


def upload(local: Path | str, remote: str | None) -> None:
    """Copy a file or a directory to ``remote`` (a directory if it ends in ``/``). Without a
    remote, nothing happens: a run without a store keeps its results on the machine. Errors are
    printed, not raised: a failed upload must not end a training run."""
    if not remote:
        return
    local = Path(local)
    if backend() == "gcloud":
        subprocess.run(["gcloud", "storage", "cp", "-r", str(local), remote], check=False)
        return
    try:
        bucket, key = split(remote)
        s3 = _s3()
        files = [local] if local.is_file() else sorted(p for p in local.rglob("*") if p.is_file())
        for f in files:
            if remote.endswith("/"):
                rel = f.name if local.is_file() else f"{local.name}/{f.relative_to(local)}"
                target = key + rel
            else:
                target = key if local.is_file() else f"{key}/{f.relative_to(local)}"
            s3.upload_file(str(f), bucket, target)
    except Exception as e:  # noqa: BLE001
        print(f"upload of {local} to {remote} failed: {e}", file=sys.stderr)


def download(remote: str, local: Path | str) -> None:
    """Copy every object under the prefix ``remote`` into the directory ``local``."""
    local = Path(local)
    local.mkdir(parents=True, exist_ok=True)
    if backend() == "gcloud":
        subprocess.run(["gcloud", "storage", "cp", "-r", remote.rstrip("/") + "/*", str(local)])
        return
    bucket, prefix = split(remote.rstrip("/") + "/")
    s3 = _s3()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            target = local / obj["Key"][len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(target))


def fetch(remote: str, local: Path | str) -> None:
    """Copy the single object ``remote`` to the file ``local``."""
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    if backend() == "gcloud":
        subprocess.run(["gcloud", "storage", "cp", remote, str(local)], check=True)
        return
    bucket, key = split(remote)
    _s3().download_file(bucket, key, str(local))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
        sys.exit(0)
    op, src, dst = sys.argv[1:4]
    upload(src, dst) if op == "up" else download(src, dst)
