"""Cross-process locking for local Research Lab persistence files."""

from __future__ import annotations

import errno
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

from research_lab.exceptions import IntegrityError, LockAcquisitionError

if os.name == "nt":
    import msvcrt
else:
    import fcntl


_LOCK_POLL_INTERVAL_SECONDS = 0.01


@contextmanager
def exclusive_file_lock(
    protected_path: Path,
    *,
    timeout_seconds: float,
) -> Iterator[None]:
    """Hold a bounded local cross-process lock for ``protected_path``."""

    lock_path = protected_path.with_name(f"{protected_path.name}.lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b", buffering=0)
    except OSError as exc:
        raise LockAcquisitionError(
            f"Failed to open persistence lock: {protected_path}"
        ) from exc
    acquired = False
    try:
        try:
            _ensure_lock_byte(handle)
        except OSError as exc:
            raise LockAcquisitionError(
                f"Failed to initialize persistence lock: {protected_path}"
            ) from exc
        deadline = time.monotonic() + timeout_seconds
        while not acquired:
            try:
                acquired = _try_lock(handle)
            except OSError as exc:
                raise LockAcquisitionError(
                    f"Failed to acquire persistence lock: {protected_path}"
                ) from exc
            if acquired:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LockAcquisitionError(
                    f"Timed out acquiring persistence lock after "
                    f"{timeout_seconds:g} seconds: {protected_path}"
                )
            time.sleep(min(_LOCK_POLL_INTERVAL_SECONDS, remaining))
        yield
    finally:
        try:
            if acquired:
                _unlock(handle)
        except OSError as exc:
            raise IntegrityError(
                f"Failed to release persistence lock: {protected_path}"
            ) from exc
        finally:
            handle.close()


def _ensure_lock_byte(handle: BinaryIO) -> None:
    if os.fstat(handle.fileno()).st_size == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)


def _try_lock(handle: BinaryIO) -> bool:
    handle.seek(0)
    try:
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if _is_lock_contention(exc):
            return False
        raise
    return True


def _unlock(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _is_lock_contention(exc: OSError) -> bool:
    return exc.errno in {errno.EACCES, errno.EAGAIN} or getattr(
        exc, "winerror", None
    ) in {33, 36}
