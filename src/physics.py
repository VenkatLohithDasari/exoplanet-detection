"""Physical parameter extraction from Box Least Squares (BLS) transit fits."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

from astropy import constants as const


SOLAR_TO_EARTH_RADIUS = float((const.R_sun / const.R_earth).value)
SOLAR_TO_JUPITER_RADIUS = float((const.R_sun / const.R_jup).value)


@dataclass
class PhysicalParameters:
    """Derived orbital and planetary physical parameters."""

    orbital_period_days: float
    transit_epoch_days: float
    transit_depth_fraction: float
    transit_depth_percent: float
    transit_depth_ppm: float
    transit_duration_days: float
    transit_duration_hours: float
    stellar_radius_solar: float
    planet_radius_solar: float
    planet_radius_earth: float
    planet_radius_jupiter: float
    size_category: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_planet_size(
    radius_earth: float,
    orbital_period_days: float | None = None,
) -> str:
    """Categorize a planet candidate by radius in Earth radii and orbital period."""
    if radius_earth <= 0.0 or not math.isfinite(radius_earth):
        return "Undetermined"
    if radius_earth < 1.25:
        return "Sub-Earth / Earth-size"
    if radius_earth < 2.0:
        return "Super-Earth"
    if radius_earth < 4.0:
        return "Sub-Neptune"
    if radius_earth < 6.0:
        return "Neptune-size"
    if radius_earth < 10.0:
        return "Sub-Jupiter"
    if orbital_period_days is not None and orbital_period_days < 10.0:
        return "Hot Jupiter"
    return "Gas Giant (Jupiter-size)"


def compute_physical_parameters(
    period_days: float,
    epoch_days: float,
    duration_days: float,
    depth_fraction: float,
    stellar_radius_solar: float = 1.0,
) -> PhysicalParameters:
    """Compute physical planet parameters from BLS results and host star radius.

    Uses the standard geometric transit relation:
        R_p = R_* * sqrt(delta)
    where delta is the fractional transit depth.
    """
    depth_clamped = max(float(depth_fraction), 0.0)
    stellar_r = max(float(stellar_radius_solar), 0.05)
    period = float(period_days)
    duration_d = max(float(duration_days), 0.0)

    planet_r_solar = stellar_r * math.sqrt(depth_clamped)
    planet_r_earth = planet_r_solar * SOLAR_TO_EARTH_RADIUS
    planet_r_jupiter = planet_r_solar * SOLAR_TO_JUPITER_RADIUS

    return PhysicalParameters(
        orbital_period_days=period,
        transit_epoch_days=float(epoch_days),
        transit_depth_fraction=depth_clamped,
        transit_depth_percent=depth_clamped * 100.0,
        transit_depth_ppm=depth_clamped * 1e6,
        transit_duration_days=duration_d,
        transit_duration_hours=duration_d * 24.0,
        stellar_radius_solar=stellar_r,
        planet_radius_solar=planet_r_solar,
        planet_radius_earth=planet_r_earth,
        planet_radius_jupiter=planet_r_jupiter,
        size_category=classify_planet_size(planet_r_earth, period),
    )
