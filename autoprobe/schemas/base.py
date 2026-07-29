"""Shared model configuration and YAML loading for every AutoProbe schema.

Not in the original file list, but every schema module needs the same strict
model config and the configs must all be loadable from YAML (Phase 1.7), so the
two live here instead of being duplicated four times.
"""

from pathlib import Path
from typing import Annotated, Any, ClassVar, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

#: A probability / rate. Used for scores, pass rates and agreement measures.
UnitInterval = Annotated[float, Field(ge=0.0, le=1.0)]

T = TypeVar("T", bound="StrictModel")


class StrictModel(BaseModel):
    """Base for all schemas.

    ``extra="forbid"`` matters beyond tidiness: the scientist model emits families
    as JSON, and a hallucinated field must be a loud rejection rather than a
    silently dropped key. It also keeps credentials out of configs -- an
    ``api_key`` field cannot be introduced by a YAML file.

    ``validate_assignment`` keeps invariants true after mutation, not just at
    construction (e.g. flipping ``validation_status`` on a family).
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        validate_default=True,
    )


class YamlLoadable(StrictModel):
    """A schema that can be materialised from a YAML file."""

    @classmethod
    def from_yaml(cls: type[T], path: str | Path, *, key: str | None = None) -> T:
        """Load and validate this model from ``path``.

        ``key`` selects a sub-mapping, for configs that nest their payload under a
        top-level name (``bfcl:`` in ``configs/bfcl_seeds.yaml``, for instance).
        """
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise TypeError(f"{path}: expected a YAML mapping, got {type(raw).__name__}")
        if key is not None:
            if key not in raw:
                raise KeyError(f"{path}: missing top-level key {key!r}")
            raw = raw[key]
            if not isinstance(raw, dict):
                raise TypeError(f"{path}: key {key!r} must be a mapping")
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        """Write this config back out, so a run can record exactly what it used."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = self.model_dump(mode="json")
        target.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
