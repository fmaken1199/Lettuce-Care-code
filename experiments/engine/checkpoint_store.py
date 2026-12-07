"""Two-generation, atomic checkpoints for trusted local experiment outputs.

Payloads use pickle by default. Only load checkpoints created by your own trusted
experiment: a checksum detects accidental corruption, not malicious pickle code.
For PyTorch, pass ``dump_fn=torch.save`` and a ``load_fn`` accepting a binary
file-like handle (with ``map_location='cpu', weights_only=False`` as appropriate).

One store instance serializes its own calls. The experiment runner must also hold
an inter-process lock when more than one process could access the same directory.
A restart rolls back to the last completed save, not an unfinished GPU operation.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import struct
import tempfile
import threading
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable


_MAGIC = b"CKPTv001"
_FOOTER = struct.Struct(">8sQQ32s")
_CHUNK_BYTES = 1024 * 1024
_MAX_METADATA_BYTES = 65536


class CheckpointError(RuntimeError):
    """Base error for a checkpoint that cannot safely be used."""


class FingerprintMismatchError(CheckpointError):
    """A valid checkpoint belongs to another experiment configuration."""


class CheckpointCorruptionError(CheckpointError):
    """Checkpoint files exist, but no usable snapshot remains."""


def _pickle_dump(payload: Any, handle: BinaryIO) -> None:
    pickle.dump(payload, handle, protocol=5)


def _pickle_load(handle: BinaryIO) -> Any:
    return pickle.load(handle)


def _fsync_directory(directory: Path) -> None:
    """Persist a rename on platforms exposing POSIX directory descriptors."""
    if os.name != "posix":
        return
    descriptor = os.open(str(directory), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class _PayloadReader(io.RawIOBase):
    """Expose just the serialized region, hiding the integrity footer.

    In particular, SEEK_END means the end of the payload. This permits ZIP-based
    serializers such as torch.save to use their ordinary loading implementation.
    The owning context, not this wrapper, closes the underlying file.
    """

    def __init__(self, handle: BinaryIO, length: int):
        super().__init__()
        self._handle = handle
        self._length = length
        self._handle.seek(0)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._handle.tell()

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self.tell() + offset
        elif whence == os.SEEK_END:
            target = self._length + offset
        else:
            raise ValueError("Invalid seek origin")
        if target < 0:
            raise ValueError("Negative seek position")
        return self._handle.seek(target, os.SEEK_SET)

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, self._length - self.tell())
        wanted = remaining if size is None or size < 0 else min(size, remaining)
        return self._handle.read(wanted)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class AtomicCheckpointStore:
    """Keep the two most recent checksum-verified experiment snapshots.

    ``save(payload, step)`` serializes to a unique temporary file, appends a
    checksummed metadata envelope, fsyncs, and atomically replaces the older slot.
    A failed write before replacement leaves both previous snapshots intact.
    ``load()`` verifies both slots before unpickling and returns the newest usable
    payload. If that snapshot is corrupt, the older valid snapshot is loaded and
    a RuntimeWarning announces the fallback. None means no committed slots exist;
    existing but wholly unreadable slots raise CheckpointCorruptionError.

    Fingerprints must be nonempty strings (normally a SHA-256 configuration hash).
    A valid foreign fingerprint in either slot stops both load and save. The
    ``step`` field is descriptive; generation order determines which save is new.
    Callers may checkpoint repeatedly at the same training step.

    Callback signatures: ``dump_fn(payload, binary_handle)`` and
    ``load_fn(binary_handle) -> payload``. Neither callback should close its handle.
    Latest returned metadata and recovery notes are available through
    ``last_loaded_metadata`` and ``last_load_warnings``.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        fingerprint: str,
        dump_fn: Callable[[Any, BinaryIO], None] | None = None,
        load_fn: Callable[[BinaryIO], Any] | None = None,
    ):
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("fingerprint must be a nonempty string")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.dump_fn = dump_fn or _pickle_dump
        self.load_fn = load_fn or _pickle_load
        self._lock = threading.RLock()
        self.last_loaded_metadata: dict[str, Any] | None = None
        self.last_load_warnings: list[str] = []

    @property
    def snapshot_paths(self) -> tuple[Path, Path]:
        return (self.directory / "checkpoint.0.bin", self.directory / "checkpoint.1.bin")

    def _inspect(self, path: Path) -> dict[str, Any]:
        """Validate the envelope and entire checksum before loading payload code."""
        with path.open("rb") as handle:
            total = os.fstat(handle.fileno()).st_size
            if total < _FOOTER.size:
                raise ValueError("truncated integrity footer")
            handle.seek(-_FOOTER.size, os.SEEK_END)
            magic, payload_bytes, metadata_bytes, expected_digest = _FOOTER.unpack(
                handle.read(_FOOTER.size)
            )
            if magic != _MAGIC:
                raise ValueError("unrecognized checkpoint format")
            if not 0 < metadata_bytes <= _MAX_METADATA_BYTES:
                raise ValueError("invalid metadata length")
            if payload_bytes + metadata_bytes + _FOOTER.size != total:
                raise ValueError("truncated or inconsistent checkpoint length")
            handle.seek(0)
            digest = hashlib.sha256()
            remaining = payload_bytes + metadata_bytes
            while remaining:
                block = handle.read(min(_CHUNK_BYTES, remaining))
                if not block:
                    raise ValueError("unexpected end of checkpoint")
                digest.update(block)
                remaining -= len(block)
            if digest.digest() != expected_digest:
                raise ValueError("SHA-256 checksum mismatch")
            handle.seek(payload_bytes)
            metadata = json.loads(handle.read(metadata_bytes).decode("utf-8"))
        if not isinstance(metadata, dict) or metadata.get("format_version") != 1:
            raise ValueError("invalid metadata schema or version")
        for key, minimum in (("generation", 1), ("step", 0), ("payload_bytes", 0)):
            value = metadata.get(key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {key} in checkpoint metadata")
        if metadata["payload_bytes"] != payload_bytes:
            raise ValueError("payload size disagrees with metadata")
        if not isinstance(metadata.get("fingerprint"), str):
            raise ValueError("invalid experiment fingerprint")
        if metadata["fingerprint"] != self.fingerprint:
            raise FingerprintMismatchError(
                f"{path.name} belongs to fingerprint {metadata['fingerprint']!r}, "
                f"not {self.fingerprint!r}. Use the correct experiment directory."
            )
        return metadata

    def _scan(self) -> tuple[list[tuple[Path, dict[str, Any]]], list[str], int]:
        valid: list[tuple[Path, dict[str, Any]]] = []
        problems: list[str] = []
        existing = 0
        for path in self.snapshot_paths:
            if not path.exists():
                continue
            existing += 1
            try:
                valid.append((path, self._inspect(path)))
            except FingerprintMismatchError:
                raise
            except (OSError, ValueError, UnicodeError, struct.error) as error:
                problems.append(f"{path.name}: {type(error).__name__}: {error}")
        valid.sort(key=lambda item: item[1]["generation"], reverse=True)
        return valid, problems, existing

    def save(self, payload: Any, step: int) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        with self._lock:
            valid, problems, existing = self._scan()
            if existing and not valid:
                raise CheckpointCorruptionError(
                    "Refusing to overwrite wholly unreadable checkpoints: " + "; ".join(problems)
                )
            generation = valid[0][1]["generation"] + 1 if valid else 1
            protected = valid[0][0] if valid else None
            destination = next(path for path in self.snapshot_paths if path != protected)
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w+b", prefix=".checkpoint-", suffix=".tmp",
                    dir=self.directory, delete=False,
                ) as handle:
                    temporary = Path(handle.name)
                    self.dump_fn(payload, handle)
                    handle.flush()
                    handle.seek(0, os.SEEK_END)
                    payload_bytes = handle.tell()
                    metadata = {
                        "format_version": 1,
                        "fingerprint": self.fingerprint,
                        "generation": generation,
                        "step": step,
                        "payload_bytes": payload_bytes,
                        "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    metadata_blob = json.dumps(
                        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                    ).encode("utf-8")
                    if len(metadata_blob) > _MAX_METADATA_BYTES:
                        raise ValueError("Fingerprint makes checkpoint metadata too large")
                    handle.seek(0)
                    digest = hashlib.sha256()
                    while True:
                        block = handle.read(_CHUNK_BYTES)
                        if not block:
                            break
                        digest.update(block)
                    handle.seek(payload_bytes)
                    handle.write(metadata_blob)
                    digest.update(metadata_blob)
                    handle.write(_FOOTER.pack(
                        _MAGIC, payload_bytes, len(metadata_blob), digest.digest(),
                    ))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
                temporary = None
                _fsync_directory(self.directory)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def load(self) -> Any | None:
        with self._lock:
            self.last_loaded_metadata = None
            self.last_load_warnings = []
            valid, problems, existing = self._scan()
            if not existing:
                return None
            for path, metadata in valid:
                try:
                    with path.open("rb") as handle:
                        payload = self.load_fn(_PayloadReader(handle, metadata["payload_bytes"]))
                except Exception as error:
                    problems.append(f"{path.name}: deserialization {type(error).__name__}: {error}")
                    continue
                self.last_loaded_metadata = dict(metadata)
                self.last_load_warnings = list(problems)
                if problems:
                    warnings.warn(
                        f"Checkpoint recovery loaded generation {metadata['generation']} "
                        f"at step {metadata['step']}; other snapshot(s) were unusable: "
                        + "; ".join(problems),
                        RuntimeWarning, stacklevel=2,
                    )
                return payload
            self.last_load_warnings = list(problems)
            raise CheckpointCorruptionError(
                "Checkpoint files exist, but none can be safely loaded: " + "; ".join(problems)
            )
