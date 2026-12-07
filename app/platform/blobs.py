"""Object storage for recordings and full call records.

Keys look like "calls/<call_id>.wav". BLOB_URL picks the backend:
  a local directory (default: data/, so keys land at data/calls/<id>.json exactly where the gym and scripts read)
  s3://bucket/prefix  (AWS S3, or MinIO with S3_ENDPOINT_URL; needs boto3)
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from app.config import settings


class LocalBlobs:
    def __init__(self, root: str):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"bad blob key {key!r}")
        return p

    async def put(self, key: str, data: bytes) -> str:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        await asyncio.to_thread(tmp.write_bytes, data)
        os.replace(tmp, p)                                  # readers never see half a file
        return key

    async def get(self, key: str) -> bytes | None:
        p = self.path(key)
        return await asyncio.to_thread(p.read_bytes) if p.exists() else None

    async def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def local_path(self, key: str) -> Path | None:
        """Direct file access (audio streaming, the audit's re-transcription)."""
        p = self.path(key)
        return p if p.exists() else None

    async def url(self, key: str, expires_s: int = 900) -> str | None:
        return None                                         # served by the API, not a pre-signed URL


class S3Blobs:
    def __init__(self, url: str):
        import boto3                                        # optional dependency, only for S3/MinIO
        bucket_prefix = url[len("s3://"):]
        self.bucket, _, self.prefix = bucket_prefix.partition("/")
        self.s3 = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL") or None)

    def _k(self, key: str) -> str:
        return f"{self.prefix.rstrip('/')}/{key}" if self.prefix else key

    async def put(self, key: str, data: bytes) -> str:
        await asyncio.to_thread(self.s3.put_object, Bucket=self.bucket, Key=self._k(key), Body=data)
        return key

    async def get(self, key: str) -> bytes | None:
        try:
            r = await asyncio.to_thread(self.s3.get_object, Bucket=self.bucket, Key=self._k(key))
            return r["Body"].read()
        except Exception:
            return None

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(self.s3.head_object, Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:
            return False

    def local_path(self, key: str) -> Path | None:
        return None

    async def url(self, key: str, expires_s: int = 900) -> str | None:
        """Pre-signed URL: the browser fetches the recording straight from object storage. Only when the store is
        reachable by browsers: AWS S3, or a self-hosted store with S3_PUBLIC_URL (the signature covers the host, so
        it is signed for the public address). A store on a private network (S3_ENDPOINT_URL only, e.g. the compose
        service "s3:8333") returns None and the gateway streams the file instead."""
        public = os.getenv("S3_PUBLIC_URL")
        if os.getenv("S3_ENDPOINT_URL") and not public:
            return None
        import boto3
        client = boto3.client("s3", endpoint_url=public) if public else self.s3
        return await asyncio.to_thread(client.generate_presigned_url, "get_object",
                                       Params={"Bucket": self.bucket, "Key": self._k(key)}, ExpiresIn=expires_s)


_blobs = None


def blobs():
    global _blobs
    if _blobs is None:
        u = settings.blob_url
        _blobs = S3Blobs(u) if u.startswith("s3://") else LocalBlobs(u)
    return _blobs


def reset_blobs():
    global _blobs
    _blobs = None


def record_key(call_id: str) -> str:
    return f"calls/{call_id}.json"


def audio_key(call_id: str) -> str:
    return f"calls/{call_id}.wav"


def score_key(call_id: str) -> str:
    return f"calls/{call_id}.score.json"
