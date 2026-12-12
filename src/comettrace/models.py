"""Inspection records; no predicted or measured comet positions."""
from dataclasses import dataclass
from enum import StrEnum


class ImageLayout(StrEnum):
    MONO = "mono"
    BAYER = "bayer"
    COLOR_PLANAR = "color_planar"


class ObservationType(StrEnum):
    SINGLE = "single"
    STACKED = "stacked"
    UNKNOWN = "unknown"


class WCSStatus(StrEnum):
    MISSING = "missing"
    INVALID = "invalid"
    UNVERIFIED = "unverified"


@dataclass(frozen=True, slots=True)
class ImageStatistics:
    finite_count: int
    invalid_count: int
    minimum: float | None
    maximum: float | None
    median: float | None
    mad_sigma: float | None
    percentile_95: float | None
    unsigned_max_count: int | None


@dataclass(frozen=True, slots=True)
class Timing:
    observation_type: ObservationType
    date_obs: str | None
    date_exp: str | None
    date_end: str | None
    date_avg: str | None
    timesys: str | None
    exposure_s: float | None
    total_exposure_s: float | None
    stack_count: int | None
    effective_epoch_utc: str | None
    epoch_source: str | None
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WCSInspection:
    status: WCSStatus
    frame: str | None = None
    has_sip: bool = False
    pixel_scales_arcsec: tuple[float, float] | None = None
    max_roundtrip_error_px: float | None = None
    flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Observation:
    path: str
    sha256: str
    hdu_index: int
    shape: tuple[int, ...]
    dtype: str
    bitpix: int
    bzero: float
    bscale: float
    layout: ImageLayout
    bayer_pattern: str | None
    bunit: str | None
    planes: tuple[ImageStatistics, ...]
    timing: Timing
    wcs: WCSInspection
    flags: tuple[str, ...]
