"""Vehicle properties: which watchlist assets can actually fly a
differential-drag campaign, and what their drag authority is bounded by.

Properties are data (`backend/vehicles.json`), not code — an asset becomes
steerable by acquiring an entry. Assets without one are not candidates, and
`reason_not_steerable` says so explicitly rather than letting them vanish
from the planner's output.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from ..core.config import settings


@dataclass(frozen=True)
class VehicleProperties:
    norad_id: int
    label: str
    vehicle_class: str
    mass_kg: float
    area_min_m2: float
    area_nominal_m2: float
    area_max_m2: float
    safe_area_m2: float
    drag_coefficient: float
    slew_time_s: float
    source: str
    assumption_note: str

    @property
    def cd_area_over_mass_nominal(self) -> float:
        """Cd*A/m in the nominal configuration (m^2/kg) — the ballistic
        coefficient the physical drag model uses."""
        return self.drag_coefficient * self.area_nominal_m2 / self.mass_kg

    @property
    def area_ratio_range(self) -> tuple[float, float]:
        return (self.area_min_m2 / self.area_nominal_m2,
                self.area_max_m2 / self.area_nominal_m2)

    def area_for_level(self, level: float) -> float:
        """Map a planner grid level in [0, 1] onto a commandable area.
        0 = minimum drag (runs ahead of nominal), 1 = maximum drag."""
        lo, hi = self.area_min_m2, self.area_max_m2
        return lo + (hi - lo) * min(max(level, 0.0), 1.0)

    def clamp_area(self, area_m2: float) -> float:
        return min(max(area_m2, self.area_min_m2), self.area_max_m2)

    def to_dict(self) -> dict:
        lo, hi = self.area_ratio_range
        return {
            "norad_id": self.norad_id,
            "label": self.label,
            "vehicle_class": self.vehicle_class,
            "mass_kg": self.mass_kg,
            "area_min_m2": self.area_min_m2,
            "area_nominal_m2": self.area_nominal_m2,
            "area_max_m2": self.area_max_m2,
            "safe_area_m2": self.safe_area_m2,
            "drag_coefficient": self.drag_coefficient,
            "slew_time_s": self.slew_time_s,
            "cd_area_over_mass_nominal": self.cd_area_over_mass_nominal,
            "area_ratio_min": lo,
            "area_ratio_max": hi,
            "source": self.source,
            "assumption_note": self.assumption_note,
        }


def _text(value) -> str:
    """The JSON file uses string arrays for readable multi-line prose."""
    return " ".join(value) if isinstance(value, list) else str(value or "")


def _validate(v: VehicleProperties) -> None:
    if not (0 < v.area_min_m2 <= v.area_nominal_m2 <= v.area_max_m2):
        raise ValueError(
            f"vehicle {v.norad_id}: areas must satisfy "
            f"0 < min ({v.area_min_m2}) <= nominal ({v.area_nominal_m2}) "
            f"<= max ({v.area_max_m2})"
        )
    if not v.area_min_m2 <= v.safe_area_m2 <= v.area_max_m2:
        raise ValueError(f"vehicle {v.norad_id}: safe_area_m2 outside the commandable range")
    if v.mass_kg <= 0 or v.drag_coefficient <= 0:
        raise ValueError(f"vehicle {v.norad_id}: mass and drag coefficient must be positive")


@lru_cache(maxsize=1)
def load_vehicles() -> dict[int, VehicleProperties]:
    path = settings.vehicles_file
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    out: dict[int, VehicleProperties] = {}
    for raw in doc.get("vehicles", []):
        v = VehicleProperties(
            norad_id=int(raw["norad_id"]),
            label=raw.get("label", ""),
            vehicle_class=raw.get("vehicle_class", ""),
            mass_kg=float(raw["mass_kg"]),
            area_min_m2=float(raw["area_min_m2"]),
            area_nominal_m2=float(raw["area_nominal_m2"]),
            area_max_m2=float(raw["area_max_m2"]),
            safe_area_m2=float(raw.get("safe_area_m2", raw["area_nominal_m2"])),
            drag_coefficient=float(raw["drag_coefficient"]),
            slew_time_s=float(raw.get("slew_time_s", 0.0)),
            source=raw.get("source", "assumed"),
            assumption_note=_text(raw.get("assumption_note")),
        )
        _validate(v)
        out[v.norad_id] = v
    return out


def for_asset(norad_id: int) -> VehicleProperties | None:
    return load_vehicles().get(norad_id)


def reason_not_steerable(norad_id: int) -> str:
    """Why this asset can't be planned for. Callers surface this verbatim —
    'no vehicle properties' is a legitimate, explainable answer, and it is
    the reason every asset on the default watchlist except the CubeSats
    returns no plan."""
    return (
        f"asset {norad_id} has no vehicle properties (mass, frontal-area range, "
        "drag coefficient) in vehicles.json, so its differential-drag authority "
        "is unknown and no campaign can be planned. Differential drag is also "
        "physically irrelevant for most of the watchlist: massive assets have "
        "ballistic coefficients too low to steer this way, and assets with "
        "thrusters would maneuver instead."
    )


def steerable_ids() -> list[int]:
    return sorted(load_vehicles())


def reload_vehicles() -> None:
    load_vehicles.cache_clear()
