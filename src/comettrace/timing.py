"""Conservative interpretation of recorded acquisition metadata."""
import math

from astropy.io.fits import Header
from astropy.time import Time, TimeDelta

from comettrace.models import ObservationType, Timing


def _positive(value: object) -> float | None:
    try:
        number = float(str(value))
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def inspect_timing(header: Header, *, assume_utc: bool = False) -> Timing:
    flags: list[str] = []
    raw = {key: str(header[key]).strip() if key in header else None
           for key in ("DATE-OBS", "DATE-EXP", "DATE-END", "DATE-AVG", "TIMESYS")}
    exposure = _positive(header.get("EXPTIME"))
    total = _positive(header.get("TOTALEXP"))
    count_value = _positive(header.get("STACKCNT"))
    count = int(count_value) if count_value is not None and count_value.is_integer() else None
    for key, value in (("EXPTIME", exposure), ("TOTALEXP", total), ("STACKCNT", count)):
        if key in header and value is None:
            flags.append("invalid_" + key.lower())
    if exposure is None:
        flags.append("missing_valid_exposure")
    if (count is not None and count > 1) or (
        exposure is not None and total is not None and total > exposure * (1 + 1e-6)
    ):
        kind = ObservationType.STACKED
    elif count == 1 or (exposure is not None and total is not None and
                         math.isclose(total, exposure, rel_tol=1e-6)):
        kind = ObservationType.SINGLE
    else:
        kind = ObservationType.UNKNOWN
        flags.append("unknown_observation_type")
    if exposure is not None and total is not None and count is not None and not math.isclose(
        exposure * count, total, rel_tol=1e-6
    ):
        flags.append("inconsistent_stack_metadata")
    scale = raw["TIMESYS"].lower() if raw["TIMESYS"] else None
    if scale is None:
        flags.append("missing_timesys")
        if assume_utc:
            scale = "utc"
            flags.append("assumed_utc")
    if scale is not None and scale not in {"utc", "tai", "tt"}:
        flags.append("unsupported_timesys")
        scale = None
    parsed: dict[str, Time] = {}
    if scale:
        for key in ("DATE-OBS", "DATE-END", "DATE-AVG", "DATE-EXP"):
            if raw[key]:
                try:
                    parsed[key] = Time(raw[key], format="fits", scale=scale, precision=6)
                except (ValueError, TypeError):
                    flags.append("invalid_" + key.lower())
    epoch = None
    source = None
    if kind == ObservationType.STACKED:
        # Even DATE-AVG may describe a constituent frame. Do not infer a
        # stack-wide epoch from an undocumented camera header.
        flags.append("stack_epoch_requires_membership_or_override")
    elif kind == ObservationType.SINGLE and "inconsistent_stack_metadata" not in flags:
        if "DATE-AVG" in parsed:
            epoch = parsed["DATE-AVG"]
            source = "DATE-AVG"
        elif "DATE-OBS" in parsed and exposure is not None:
            epoch = parsed["DATE-OBS"] + TimeDelta(exposure / 2, format="sec")
            source = "DATE-OBS+EXPTIME/2"
            flags.append("assumed_date_obs_is_exposure_start")
    if epoch is None:
        flags.append("unknown_effective_epoch")
    return Timing(kind, raw["DATE-OBS"], raw["DATE-EXP"], raw["DATE-END"],
                  raw["DATE-AVG"], raw["TIMESYS"], exposure, total, count,
                  epoch.utc.isot if epoch is not None else None, source, tuple(flags))
