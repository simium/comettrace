"""Offline-first, topocentric Horizons predictions (not detections)."""
from dataclasses import asdict, dataclass
from datetime import datetime, UTC
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import tomllib

import numpy as np
from astropy.time import Time

QUANTITIES = "1,3,36"
MAX_EPOCHS = 60
EPOCH_TOLERANCE_S = 0.001


@dataclass(frozen=True, slots=True)
class Observer:
    latitude_deg: float
    longitude_deg: float
    height_m: float

    def horizons_location(self) -> dict:
        return {"lat": self.latitude_deg, "lon": self.longitude_deg,
                "elevation": self.height_m / 1000, "body": 399}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def load_config(path: Path) -> tuple[Observer, float]:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    site = config["observatory"]
    observer = Observer(*(_number(site[key], key) for key in
                          ("latitude_deg", "longitude_deg", "height_m")))
    if not -90 <= observer.latitude_deg <= 90:
        raise ValueError("latitude_deg outside [-90, 90]")
    if not -180 <= observer.longitude_deg <= 180:
        raise ValueError("longitude_deg outside [-180, 180]")
    timeout = _number(config.get("ephemeris", {}).get("timeout_s", 30), "timeout_s")
    if not 0 < timeout <= 600:
        raise ValueError("timeout_s must be in (0, 600]")
    return observer, timeout


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _epoch(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Missing UTC epoch")
    return Time(value, format="isot", scale="utc", precision=6).isot


def _designation(value: str) -> str:
    value = " ".join(value.upper().split())
    if not re.fullmatch(r"(?:[CPDXI]/\d{4} [A-Z]{1,2}\d+(?:-[A-Z]{1,2})?|\d+[PD](?:-[A-Z]{1,2})?)", value):
        raise ValueError("Use an explicit comet designation, e.g. C/2025 K1, C/2025 K1-A or 73P-B")
    return value


def _check_target(target: str, designation: str) -> None:
    normalized = " ".join(target.upper().split())
    pattern = r"(?<![A-Z0-9])" + re.escape(designation) + r"(?![A-Z0-9-])"
    if not re.search(pattern, normalized):
        raise ValueError(f"Horizons target {target!r} does not match {designation!r}; select the exact fragment")


def sequence_epochs(path: Path, *, allow_provisional: bool, frames_only: bool = False) -> tuple[str, list[dict], list[str]]:
    if frames_only and allow_provisional:
        raise ValueError("frames_only and allow_provisional are mutually exclusive")
    raw = path.read_bytes()
    report = json.loads(raw)
    if report["schema_version"] != 1:
        raise ValueError("Unsupported sequence schema")
    seq = report["sequence"]
    entries = [{"kind": "frame", "path": f["path"], "sha256": f["sha256"],
                "epoch_utc": _epoch(f["midpoint_utc"]), "epoch_status": "derived_frame_epoch"}
               for f in seq["frames"]]
    if not entries or len(entries) != seq["frame_count"]:
        raise ValueError("Empty or inconsistent sequence")
    stack = seq.get("stack")
    if stack is not None and not frames_only:
        epoch = stack.get("effective_epoch_utc")
        status = "reported_stack_epoch"
        if epoch is None:
            if not allow_provisional:
                raise ValueError("Stack epoch is unconfirmed; explicitly use --allow-provisional-epoch")
            if stack["membership_status"] != "consistent_unconfirmed":
                raise ValueError("No consistent candidate stack epoch")
            epoch = stack.get("candidate_effective_epoch_utc")
            status = "provisional_stack_epoch"
        entries.append({"kind": "stack", "path": stack["path"], "sha256": stack["sha256"],
                        "epoch_utc": _epoch(epoch), "epoch_status": status})
    flags = list(seq["flags"])
    if frames_only:
        flags.append("individual_frames_only_requested")
        if stack is not None:
            flags.append("stack_prediction_explicitly_omitted")
    return _sha(raw), entries, flags


def _optional(row, column: str) -> float | None:
    if column not in row.colnames or np.ma.is_masked(row[column]):
        return None
    try:
        value = float(row[column])
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def normalize_table(table, request: dict) -> list[dict]:
    """Match returned epochs by UTC JD, never by unchecked row order."""
    epochs = request["epochs_utc"]
    if len(table) != len(epochs):
        raise ValueError("Horizons returned an incomplete or unexpected epoch list")
    result = []
    remaining = list(range(len(table)))
    for epoch in epochs:
        time = Time(epoch, format="isot", scale="utc")
        matches = [i for i in remaining
                   if abs((Time(float(table[i]["datetime_jd"]), format="jd", scale="utc") - time).sec)
                   <= EPOCH_TOLERANCE_S]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous Horizons epoch: {epoch}")
        index = matches[0]
        remaining.remove(index)
        row = table[index]
        target = str(row["targetname"])
        _check_target(target, request["designation"])
        ra, dec = _optional(row, "RA"), _optional(row, "DEC")
        if ra is None or dec is None or not 0 <= ra < 360 or not -90 <= dec <= 90:
            raise ValueError("Invalid astrometric RA/DEC")
        east, north = _optional(row, "RA_rate"), _optional(row, "DEC_rate")
        rate = math.hypot(east, north) if east is not None and north is not None else None
        angle = math.degrees(math.atan2(east, north)) % 360 if rate else None
        ra3, dec3 = _optional(row, "RA_3sigma"), _optional(row, "DEC_3sigma")
        if ra3 is not None and ra3 < 0:
            ra3 = None
        if dec3 is not None and dec3 < 0:
            dec3 = None
        result.append({"epoch_utc": epoch, "returned_jd_utc": float(row["datetime_jd"]),
                       "targetname": target, "ra_deg": ra, "dec_deg": dec,
                       "apparent_east_arcsec_per_hour": east,
                       "apparent_north_arcsec_per_hour": north,
                       "apparent_speed_arcsec_per_hour": rate,
                       "apparent_motion_pa_deg": angle,
                       "ra_3sigma_arcsec": ra3, "dec_3sigma_arcsec": dec3})
    if len({r["targetname"] for r in result}) != 1:
        raise ValueError("Horizons returned inconsistent target identities")
    return result


def fetch_horizons(request: dict, timeout: float) -> dict:
    from astroquery.jplhorizons import Horizons

    observer = Observer(**request["observer"])
    record = request["record"]
    query = Horizons(id=str(record) if record is not None else request["designation"],
                     id_type="smallbody" if record is not None else "designation",
                     location=observer.horizons_location(),
                     epochs=[float(Time(t, format="isot", scale="utc").jd)
                             for t in request["epochs_utc"]])
    query.TIMEOUT = timeout
    options = dict(quantities=QUANTITIES, refsystem="ICRF", extra_precision=True,
                   closest_apparition=False, no_fragments=False, cache=False,
                   refraction=False, skip_daylight=False)
    payload = dict(query.ephemerides(get_query_payload=True, **options))
    try:
        table = query.ephemerides(**options)
    except Exception as exc:
        raise ValueError(f"Horizons query failed: {exc}") from exc
    return {"rows": normalize_table(table, request), "request_payload": payload,
            "query_url": query.uri, "retrieved_utc": datetime.now(UTC).isoformat(),
            "astroquery_version": version("astroquery")}


def _cached(request: dict, cache_dir: Path, *, fetch: bool, timeout: float) -> tuple[dict, str, bool]:
    key = _sha(_canonical(request))
    path = cache_dir / (key + ".json")
    if path.exists():
        envelope = json.loads(path.read_bytes())
        if envelope["request"] != request or envelope["response_sha256"] != _sha(
            _canonical(envelope["response"])
        ):
            raise ValueError("Cache integrity check failed; inspect or remove the cache entry")
        response = envelope["response"]
        hit = True
    else:
        if not fetch:
            raise ValueError("Offline cache miss; rerun with --fetch to authorize a Horizons query")
        response = fetch_horizons(request, timeout)
        hit = False
        envelope = {"request": request, "response": response,
                    "response_sha256": _sha(_canonical(response))}
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(envelope, stream, indent=2, allow_nan=False)
    rows = response["rows"]
    if [r["epoch_utc"] for r in rows] != request["epochs_utc"]:
        raise ValueError("Invalid cached epoch list")
    for row in rows:
        _check_target(row["targetname"], request["designation"])
    return response, key, hit


def predict(sequence: Path, config: Path, cache_dir: Path, *, comet: str,
            record: int | None = None, allow_provisional: bool = False,
            fetch: bool = False, frames_only: bool = False) -> dict:
    designation = _designation(comet)
    if record is not None and (type(record) is not int or record <= 0):
        raise ValueError("Record number must be positive")
    observer, timeout = load_config(config)
    source_hash, entries, flags = sequence_epochs(sequence, allow_provisional=allow_provisional, frames_only=frames_only)
    epochs = sorted({entry["epoch_utc"] for entry in entries})
    if len(epochs) > MAX_EPOCHS:
        raise ValueError(f"At most {MAX_EPOCHS} distinct epochs per request in this version")
    request = {"schema_version": 1, "provider": "JPL Horizons via astroquery",
               "designation": designation, "record": record, "observer": asdict(observer),
               "epochs_utc": epochs, "quantities": QUANTITIES, "reference_system": "ICRF",
               "extra_precision": True, "automatic_apparition_or_fragment_selection": False}
    response, key, hit = _cached(request, cache_dir, fetch=fetch, timeout=timeout)
    rows = {r["epoch_utc"]: r for r in response["rows"]}
    predictions = [{**entry, **rows[entry["epoch_utc"]]} for entry in entries]
    return {"schema_version": 1, "source_sequence_sha256": source_hash,
            "coordinate_type": "topocentric_astrometric_ICRF",
            "motion_coordinate_type": "topocentric_apparent_of_date",
            "uncertainty_type": "Horizons_formal_3sigma_arcsec",
            "request": request, "cache_key": key, "cache_hit": hit,
            "provider_metadata": {k: v for k, v in response.items() if k != "rows"},
            "predictions": predictions, "flags": flags + ["predictions_not_detections"]}
