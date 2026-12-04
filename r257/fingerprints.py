"""Identify evaluation cohorts by their file contents."""

import hashlib
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=128)
def _digest(path, file_version):
    # The version is part of the cache key. Replacing or editing the file forces a reread.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_sha256(path):
    path = Path(path).resolve()
    status = path.stat()
    version = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    return _digest(path, version)
