"""Analyze explicitly selected candidate members of a single acquisition."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from astropy.time import Time, TimeDelta


@dataclass(frozen=True, slots=True)
class Exposure:
    path: str
    sha256: str
    start: Time
    midpoint: Time
    duration_s: float
    recorded_end: Time | None


def _positive(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive number")
    return float(value)


def _time(value: object, scale: str = "utc") -> Time:
    if not isinstance(value, str) or not value:
        raise ValueError("Missing or invalid timestamp")
    return Time(value, format="isot", scale=scale, precision=6).utc


def _scale(timing: dict) -> str:
    scale = timing.get("timesys")
    if scale is None and "assumed_utc" in timing.get("flags", []):
        return "utc"
    if isinstance(scale, str) and scale.lower() in {"utc", "tai", "tt"}:
        return scale.lower()
    raise ValueError("Unknown time scale: inspect again with an explicit TIMESYS or --assume-utc")


def _identity(record: dict) -> tuple[str, str, int]:
    path, digest, hdu = record["path"], record["sha256"], record["hdu_index"]
    if not isinstance(path, str) or not path:
        raise ValueError("Invalid observation path")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        c not in "0123456789abcdef" for c in digest
    ):
        raise ValueError("Invalid observation SHA-256")
    if type(hdu) is not int or hdu < 0:
        raise ValueError("Invalid HDU index")
    return path, digest, hdu


def _exposure(record: dict) -> Exposure:
    path, digest, _ = _identity(record)
    t = record["timing"]
    if "inconsistent_stack_metadata" in t.get("flags", []):
        raise ValueError(f"Inconsistent exposure metadata: {path}")
    duration = _positive(t.get("exposure_s"), "Exposure duration")
    scale = _scale(t)
    start = _time(t.get("date_obs"), scale)
    midpoint = _time(t.get("effective_epoch_utc"))
    end = _time(t["date_exp"], scale) if t.get("date_exp") else None
    if not 0 <= (midpoint - start).sec <= duration + 1e-6:
        raise ValueError(f"Effective epoch outside nominal exposure: {path}")
    if end is not None and (end - start).sec <= 0:
        raise ValueError(f"Recorded DATE-EXP precedes DATE-OBS: {path}")
    return Exposure(path, digest, start, midpoint, duration, end)


def _stack_timestamp_diagnostics(timing: dict, frames: list[Exposure],
                                 cadence: float | None) -> dict:
    """Describe timestamp compatibility, not physical stack membership."""
    exact_tolerance = 1e-6
    cadence_tolerance = 0.1  # Diagnostic only, never used to approve membership.
    result = {"relationship": "unknown", "matching_references": [],
              "offset_from_last_frame_s": None, "median_cadence_s": cadence,
              "cadence_residual_s": None, "offset_from_first_frame_s": None,
              "offset_from_last_nominal_end_s": None,
              "offset_from_last_recorded_date_exp_s": None,
              "exact_match_tolerance_s": exact_tolerance,
              "cadence_match_tolerance_s": cadence_tolerance}
    try:
        start = _time(timing.get("date_obs"), _scale(timing))
    except ValueError:
        return result
    last = frames[-1]
    offset = float((start - last.start).sec)
    first = float((start - frames[0].start).sec)
    nominal = offset - last.duration_s
    recorded = (float((start - last.recorded_end).sec)
                if last.recorded_end is not None else None)
    residual = offset - cadence if cadence is not None else None
    references = [("last_frame_start", offset), ("first_frame_start", first),
                  ("last_frame_nominal_end", nominal),
                  ("last_frame_recorded_date_exp", recorded)]
    matches = [name for name, difference in references
               if difference is not None and abs(difference) <= exact_tolerance]
    if residual is not None and offset > 0 and abs(residual) <= cadence_tolerance:
        matches.append("next_cadence_compatible")
    result.update(relationship=matches[0] if matches else "unclassified",
                  matching_references=matches, offset_from_last_frame_s=offset,
                  offset_from_first_frame_s=first, offset_from_last_nominal_end_s=nominal,
                  offset_from_last_recorded_date_exp_s=recorded,
                  cadence_residual_s=residual)
    return result


def analyze_sequence(report: dict, *, long_interval_s: float = 25.0) -> dict:
    """One report is one user-selected candidate acquisition, never proof of membership."""
    threshold = _positive(long_interval_s, "Long interval threshold")
    if report.get("schema_version") != 1:
        raise ValueError("Unsupported inspection schema")
    if report.get("errors") != []:
        raise ValueError("Inspection report contains errors or lacks an error list")
    records = report.get("observations")
    if not isinstance(records, list) or not records:
        raise ValueError("No observations")
    identities = [_identity(r) for r in records]
    if len({(sha, hdu) for _, sha, hdu in identities}) != len(records):
        raise ValueError("Duplicate observation content/HDU")
    if len({(path, hdu) for path, _, hdu in identities}) != len(records):
        raise ValueError("Duplicate observation path/HDU")
    lights = [r for r in records if r["timing"]["observation_type"] == "single"]
    stacks = [r for r in records if r["timing"]["observation_type"] == "stacked"]
    if len(lights) + len(stacks) != len(records):
        raise ValueError("Report includes observations of unknown type")
    if len(stacks) > 1:
        raise ValueError("Select one acquisition with at most one stack; multiple stacks are ambiguous")
    if not lights:
        raise ValueError("No individual exposures")
    frames = [_exposure(r) for r in lights]
    origin = min((f.start for f in frames), key=lambda t: t.tai.jd1 + t.tai.jd2)
    frames.sort(key=lambda f: (f.start - origin).sec)
    origin = frames[0].start
    starts = [float((f.start - origin).sec) for f in frames]
    intervals = [b - a for a, b in zip(starts, starts[1:])]
    if any(d <= 1e-6 for d in intervals):
        raise ValueError("Duplicate exposure start timestamps")
    durations = [f.duration_s for f in frames]
    midpoints = [float((f.midpoint - origin).sec) for f in frames]
    integrated = math.fsum(durations)
    span = max(s + d for s, d in zip(starts, durations))
    overlap_details = [
        {"before": frames[i].path, "after": frames[i+1].path,
         "start_interval_s": d, "nominal_overlap_s": durations[i] - d,
         "recorded_date_exp_overlap_s": (
             float((frames[i].recorded_end - frames[i+1].start).sec)
             if frames[i].recorded_end is not None else None)}
        for i, d in enumerate(intervals) if d + 1e-6 < durations[i]
    ]
    overlaps = bool(overlap_details)
    mean_offset = math.fsum(m * d for m, d in zip(midpoints, durations)) / integrated
    mean_epoch = (origin + TimeDelta(mean_offset, format="sec")).utc.isot
    flags = ["exposure_duration_weights_not_verified_stack_weights",
             "report_selection_not_proof_of_common_target_or_stack_membership",
             "date_exp_semantics_unverified"]
    if any("assumed_utc" in r["timing"].get("flags", []) for r in records):
        flags.append("assumed_utc")
    if any("assumed_date_obs_is_exposure_start" in r["timing"].get("flags", []) for r in lights):
        flags.append("assumed_date_obs_is_exposure_start")
    if overlaps:
        flags.append("overlapping_nominal_exposures")
    gaps = [{"before": frames[i].path, "after": frames[i+1].path,
             "start_interval_s": d, "nominal_idle_s": d - durations[i]}
            for i, d in enumerate(intervals) if d > threshold]
    recorded_span = None
    if all(f.recorded_end is not None for f in frames):
        recorded_span = max(float((f.recorded_end - origin).sec) for f in frames)
    stack = None
    if stacks:
        record = stacks[0]
        t = record["timing"]
        issues = []
        if t.get("stack_count") != len(frames):
            issues.append("frame_count_mismatch")
        total = t.get("total_exposure_s")
        if not isinstance(total, (int, float)) or not math.isclose(
            total, integrated, rel_tol=1e-6, abs_tol=1e-6
        ):
            issues.append("integrated_exposure_mismatch_or_missing")
        if "inconsistent_stack_metadata" in t.get("flags", []):
            issues.append("inconsistent_stack_metadata")
        if any(tuple(r["shape"][-2:]) != tuple(record["shape"][-2:]) for r in lights):
            issues.append("spatial_dimensions_differ")
        if overlaps:
            issues.append("overlapping_candidate_exposures")
        # A match is supporting evidence, not a universal camera requirement.
        last_match = None
        try:
            last_match = bool(abs((_time(t.get("date_obs"), _scale(t)) - frames[-1].start).sec) <= 1e-6)
        except ValueError:
            pass
        if last_match is not True:
            issues.append("stack_date_obs_does_not_match_last_frame_or_unknown")
        status = "consistent_unconfirmed" if not issues else "inconclusive"
        stack = {
            "path": record["path"], "sha256": record["sha256"], "hdu_index": record["hdu_index"],
            "membership_status": status, "issues": issues,
            "date_obs_matches_last_frame": last_match,
            "timestamp_diagnostics": _stack_timestamp_diagnostics(
                t, frames, median(intervals) if intervals else None),
            "candidate_effective_epoch_utc": mean_epoch if not issues else None,
            "effective_epoch_utc": None, "epoch_uncertainty_s": None,
            "weighting": "exposure_duration_assumed",
            "candidate_member_sha256": [f.sha256 for f in frames],
        }
    return {
        "frame_count": len(frames),
        "integrated_exposure_s": integrated,
        "first_start_utc": origin.utc.isot,
        "last_start_utc": frames[-1].start.utc.isot,
        "nominal_end_utc": (origin + TimeDelta(span, format="sec")).utc.isot,
        "nominal_span_s": span,
        "recorded_date_exp_span_s": recorded_span,
        "nominal_duty_cycle": integrated / span if not overlaps else None,
        "median_start_cadence_s": median(intervals) if intervals else None,
        "long_interval_threshold_s": threshold,
        "long_interval_count": len(gaps),
        "long_intervals": gaps,
        "nominal_overlap_count": len(overlap_details),
        "nominal_overlaps": overlap_details,
        "exposure_weighted_mean_epoch_utc": mean_epoch,
        "epoch_uncertainty_s": None,
        "frames": [{"path": f.path, "sha256": f.sha256, "start_utc": f.start.utc.isot,
                    "midpoint_utc": f.midpoint.utc.isot, "exposure_s": f.duration_s}
                   for f in frames],
        "stack": stack, "flags": flags,
    }


def analyze_report(path: Path, *, long_interval_s: float = 25.0) -> dict:
    raw = path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise ValueError("Inspection report must be a JSON object")
    result = analyze_sequence(report, long_interval_s=long_interval_s)
    return {"schema_version": 1, "source_inspection_sha256": hashlib.sha256(raw).hexdigest(),
            "sequence": result}
