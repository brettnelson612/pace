"""
pace/core/part.py
"""

from __future__ import annotations

from dataclasses import dataclass

from pace.core.ids import GeometryID, MaterialID, PartID
from pace.core.versioned import Versioned


@dataclass(frozen=True, kw_only=True, eq=False)
class Part(Versioned[PartID]):
    """A leaf — one geometry paired with one material, no position of
    its own.

    Identity/lineage (id/family_name/version_label/derived_from/
    simulation_job_id/user_edit, build_id(), create(), the three-state
    lineage rule) are inherited from Versioned — see that class's
    docstring.

    Example — a UO2 fuel pellet, referencing an already-defined
    cylinder geometry and enriched-UO2 material:
        Part.create(
            family_name="fuel_pellet",
            version_label="1",
            geometry=GeometryID("fuel_pellet_cyl-1"),
            material=MaterialID("uranium3.2_uo2-1"),
        )
    """

    geometry: GeometryID
    material: MaterialID

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "geometry": self.geometry,
            "material": self.material,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Part:
        return cls(
            **cls._base_versioned_fields_from_dict(data),
            geometry=GeometryID(data["geometry"]),
            material=MaterialID(data["material"]),
        )
