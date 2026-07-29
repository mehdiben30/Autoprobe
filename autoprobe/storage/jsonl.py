"""JSONL and atomic-JSON primitives.

Two write patterns, deliberately different:

* **append** for ledgers (families, runs, validations). One object per line, never
  rewritten, so a crash costs at most the line being written.
* **atomic replace** for state that must never be half-written (manifest, archive,
  checkpoint, budget). Written to a sibling temp file, fsynced, then renamed.

Nothing here ever deletes or truncates an existing file.

Windows note: the replace is retried. OneDrive and antivirus scanners transiently
hold a handle on a file they are uploading or inspecting, and ``os.replace`` then
raises ``PermissionError`` -- which would otherwise kill an experiment during the
very checkpoint that makes it resumable.
"""

import json
import os
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

#: Retry budget for a locked target: ~3.2 s of backoff in total.
REPLACE_ATTEMPTS = 6
REPLACE_BASE_DELAY_SECONDS = 0.05


class StorageError(RuntimeError):
    """Base class for storage failures."""


class CorruptRecordError(StorageError):
    """A JSONL line could not be read back as the expected model."""

    def __init__(self, path: Path, line_number: int, reason: str) -> None:
        super().__init__(f"{path}:{line_number}: {reason}")
        self.path = path
        self.line_number = line_number
        self.reason = reason


class FileLockedError(StorageError):
    """A file stayed locked by another process for the whole retry budget."""


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of ``path`` and return the path itself."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _dump(data: Any) -> Any:
    """Convert pydantic models to JSON-ready primitives, leave the rest alone."""
    if isinstance(data, BaseModel):
        return data.model_dump(mode="json")
    return data


def _sleep_backoff(attempt: int) -> None:
    time.sleep(REPLACE_BASE_DELAY_SECONDS * (2**attempt))


def _replace_with_retry(source: Path, target: Path) -> None:
    last_error: OSError | None = None
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError as error:  # retrying is the whole point
            last_error = error
            _sleep_backoff(attempt)
    raise FileLockedError(
        f"could not replace {target} after {REPLACE_ATTEMPTS} attempts; a sync client "
        f"(OneDrive) or antivirus is probably holding the file open. Point "
        f"AUTOPROBE_OUTPUT_DIR at a directory that is not synced."
    ) from last_error


def _append_line_with_retry(path: Path, line: str) -> None:
    last_error: OSError | None = None
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            with open(path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            return
        except PermissionError as error:  # retrying is the whole point
            last_error = error
            _sleep_backoff(attempt)
    raise FileLockedError(
        f"could not append to {path} after {REPLACE_ATTEMPTS} attempts; a sync client "
        f"(OneDrive) or antivirus is probably holding the file open."
    ) from last_error


def canonical_json(data: Any) -> str:
    """Deterministic JSON, for digests only.

    Sorted keys and no incidental whitespace, so the same configuration always
    hashes to the same value regardless of field ordering.
    """
    return json.dumps(_dump(data), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def append_jsonl(path: str | Path, model: BaseModel) -> None:
    """Append one model as a single UTF-8 line. Creates the file if needed."""
    target = ensure_parent(path)
    line = json.dumps(_dump(model), ensure_ascii=False) + "\n"
    if "\n" in line[:-1]:  # pragma: no cover - json.dumps cannot emit raw newlines
        raise StorageError("refusing to write a multi-line JSONL record")
    _append_line_with_retry(target, line)


def extend_jsonl(path: str | Path, models: Iterable[BaseModel]) -> int:
    """Append several models. Returns how many were written."""
    written = 0
    for model in models:
        append_jsonl(path, model)
        written += 1
    return written


def read_jsonl(
    path: str | Path,
    model_type: type[T],
    *,
    missing_ok: bool = True,
    tolerate_partial_tail: bool = False,
) -> list[T]:
    """Read a JSONL ledger back into validated models.

    ``tolerate_partial_tail`` allows exactly one dropped record: a final line left
    truncated by a crash mid-append. Anything malformed earlier in the file is a
    hard error, because that would mean losing a record we believed was durable.
    """
    source = Path(path)
    if not source.exists():
        if missing_ok:
            return []
        raise FileNotFoundError(f"no such JSONL file: {source}")

    lines = source.read_text(encoding="utf-8").splitlines()
    content_indexes = [index for index, line in enumerate(lines) if line.strip()]
    last_content_index = content_indexes[-1] if content_indexes else -1

    records: list[T] = []
    for index in content_indexes:
        line_number = index + 1
        raw = lines[index].strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as error:
            if index == last_content_index and tolerate_partial_tail:
                break
            raise CorruptRecordError(source, line_number, f"invalid JSON ({error.msg})") from error
        try:
            records.append(model_type.model_validate(payload))
        except ValidationError as error:
            raise CorruptRecordError(
                source, line_number, f"does not match {model_type.__name__}: {error}"
            ) from error
    return records


def count_jsonl(path: str | Path) -> int:
    """Number of non-empty lines, without parsing them."""
    source = Path(path)
    if not source.exists():
        return 0
    return sum(1 for line in source.read_text(encoding="utf-8").splitlines() if line.strip())


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write ``text`` so readers see either the old file or the new one, never a mix."""
    target = ensure_parent(path)
    handle_fd, temporary_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json_atomic(path: str | Path, data: Any) -> None:
    """Atomically write a model or plain object as indented JSON."""
    write_text_atomic(path, json.dumps(_dump(data), ensure_ascii=False, indent=2) + "\n")


def read_json(path: str | Path, *, missing_ok: bool = False) -> dict[str, Any] | None:
    """Read a JSON object. Returns None for a missing file when ``missing_ok``."""
    source = Path(path)
    if not source.exists():
        if missing_ok:
            return None
        raise FileNotFoundError(f"no such JSON file: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CorruptRecordError(source, error.lineno, f"invalid JSON ({error.msg})") from error
    if not isinstance(payload, dict):
        raise StorageError(f"{source}: expected a JSON object, got {type(payload).__name__}")
    return payload


def read_model(path: str | Path, model_type: type[T], *, missing_ok: bool = False) -> T | None:
    """Read a JSON object back into a validated model."""
    payload = read_json(path, missing_ok=missing_ok)
    if payload is None:
        return None
    try:
        return model_type.model_validate(payload)
    except ValidationError as error:
        raise CorruptRecordError(
            Path(path), 1, f"does not match {model_type.__name__}: {error}"
        ) from error
