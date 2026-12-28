"""
pace/core/pace_object.py

PaceObject: the shared ABC for PACE's modeling-domain objects
(geometries, materials, versions, placeables, blueprints) — to_dict()
and from_dict() only. Deliberately minimal: no display/rendering logic
(that's the registry's job, not the data's), and no solver-translation
methods anywhere in the domain model — translation to OpenMC/MOOSE/
Cardinal inputs lives in the solver adapters (pace.solvers.*).

to_dict() always represents references to other PaceObjects as
bare IDs, never embedded/hydrated content. from_dict() fails loudly on
missing/malformed fields — no partial/best-effort reconstruction.
"""

from abc import ABC, abstractmethod

from pace.core.constraints import validate_fields


class PaceObject(ABC):
    """Shared interface for PACE's modeling-domain objects — geometries,
    materials, versions, placeables, and blueprints."""

    def __post_init__(self):
        validate_fields(self)
        self.validate()

    @abstractmethod
    def to_dict(self) -> dict:
        """Plain-field representation. References to other PaceObjects
        are always represented as bare IDs, never embedded/hydrated content."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> "PaceObject":
        """Reconstruct an instance from its to_dict() representation.
        Raises on missing or malformed fields — no partial/best-effort
        reconstruction."""

    def validate(self):  # noqa: B027
        """Override this class to add class-specific validation logic."""
