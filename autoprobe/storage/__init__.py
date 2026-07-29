"""Local, file-based persistence. No database, no service, no network.

Ledgers (families, validations, runs) are append-only JSONL; state that must never
be half-written (manifest, archive, checkpoint, budget) is replaced atomically.
Together they let an interrupted experiment resume without repeating paid work.
"""

from autoprobe.storage.checkpoint import (
    Checkpoint,
    decode_rng_state,
    encode_rng_state,
    restore_rng,
)
from autoprobe.storage.jsonl import (
    CorruptRecordError,
    FileLockedError,
    StorageError,
    append_jsonl,
    canonical_json,
    count_jsonl,
    ensure_parent,
    extend_jsonl,
    read_json,
    read_jsonl,
    read_model,
    write_json_atomic,
    write_text_atomic,
)
from autoprobe.storage.repository import (
    EXPERIMENTS_DIRNAME,
    ExperimentExistsError,
    ExperimentManifest,
    ExperimentMismatchError,
    ExperimentRepository,
    compute_experiment_id,
    identity_payload,
    slugify,
    stable_digest,
)

__all__ = [
    "EXPERIMENTS_DIRNAME",
    "Checkpoint",
    "CorruptRecordError",
    "ExperimentExistsError",
    "ExperimentManifest",
    "ExperimentMismatchError",
    "ExperimentRepository",
    "FileLockedError",
    "StorageError",
    "append_jsonl",
    "canonical_json",
    "compute_experiment_id",
    "count_jsonl",
    "decode_rng_state",
    "encode_rng_state",
    "ensure_parent",
    "extend_jsonl",
    "identity_payload",
    "read_json",
    "read_jsonl",
    "read_model",
    "restore_rng",
    "slugify",
    "stable_digest",
    "write_json_atomic",
    "write_text_atomic",
]
