"""Project known-comet predictions onto a verified-by-hash image, not a detection."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel, pixel_to_skycoord
from PIL import Image, ImageDraw

from comettrace.astrometry.wcs import inspect_wcs
from comettrace.fitsio import sha256_file

COORDINATE_TYPE = "topocentric_astrometric_ICRF"


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    return float(value)


def project_point(wcs: WCS, row: dict, width: int, height: int) -> dict:
    ra, dec = _number(row["ra_deg"], "RA"), _number(row["dec_deg"], "DEC")
    if not 0 <= ra < 360 or not -90 <= dec <= 90:
        raise ValueError("RA/DEC outside valid range")
    sky = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    x, y = map(float, skycoord_to_pixel(sky, wcs, origin=0, mode="all"))
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Nonfinite sky-to-pixel transform")
    back = pixel_to_skycoord(x, y, wcs, origin=0, mode="all")
    residual = float(sky.separation(back).arcsec)
    if not math.isfinite(residual) or residual > 0.05:
        raise ValueError("Prediction WCS round trip exceeds 0.05 arcsec")
    return {"epoch_utc": row["epoch_utc"], "epoch_status": row["epoch_status"],
            "ra_deg": ra, "dec_deg": dec, "x_px": x, "y_px": y,
            "in_frame": bool(-0.5 <= x < width - 0.5 and -0.5 <= y < height - 0.5),
            "roundtrip_arcsec": residual}


def _preview_plane(data: np.ndarray, header: fits.Header) -> tuple[np.ndarray, str]:
    if data.dtype.kind not in "iuf":
        raise ValueError("Unsupported image dtype")
    if data.ndim == 2:
        if str(header.get("BAYERPAT", "")).strip():
            return data.astype(np.float32), "raw_bayer_mosaic_preview"
        return data.astype(np.float32), "mono"
    if data.ndim == 3 and data.shape[0] == 3 and not str(header.get("CTYPE3", "")).strip():
        # No assumptions about channel ordering; this is a display product only.
        return np.mean(data, axis=0, dtype=np.float32), "equal_weight_planar_mean"
    raise ValueError(f"Unsupported image shape or axis semantics: {data.shape}")


def stretch(plane: np.ndarray, low: float, high: float, strength: float) -> tuple[np.ndarray, dict]:
    low, high, strength = (_number(low, "low percentile"), _number(high, "high percentile"),
                           _number(strength, "asinh strength"))
    if not 0 <= low < high <= 100 or not 0 <= strength <= 100:
        raise ValueError("Require 0 <= low < high <= 100 and 0 <= asinh strength <= 100")
    finite = np.isfinite(plane)
    if not np.any(finite):
        raise ValueError("Image has no finite display pixels")
    lo, hi = map(float, np.percentile(plane[finite], [low, high]))
    if hi <= lo:
        raise ValueError("Degenerate display stretch; adjust percentiles")
    normalized = np.clip((plane - lo) / (hi - lo), 0, 1)
    if strength:
        normalized = np.arcsinh(strength * normalized) / np.arcsinh(strength)
    normalized[~finite] = 0
    return np.rint(normalized * 255).astype(np.uint8), {
        "low_percentile": low, "high_percentile": high, "low_value": lo,
        "high_value": hi, "asinh_strength": strength, "invalid_pixels": int((~finite).sum())}


def _roi_bounds(point: dict, width: int, height: int, radius: int) -> dict | None:
    if not point["in_frame"]:
        return None
    cx, cy = math.floor(point["x_px"] + .5), math.floor(point["y_px"] + .5)
    x0, y0 = max(0, cx - radius), max(0, cy - radius)
    x1, y1 = min(width, cx + radius + 1), min(height, cy + radius + 1)
    return {"x0": x0, "y0": y0, "x1_exclusive": x1, "y1_exclusive": y1,
            "clipped": bool(x1-x0 != 2*radius+1 or y1-y0 != 2*radius+1),
            "predicted_x_in_roi": point["x_px"] - x0,
            "predicted_y_in_roi": point["y_px"] - y0}


def _annotate(image: Image.Image, point: dict, track: list[dict], *, offset=(0, 0),
              marker_radius=12, label="PREDICTION - NOT DETECTION") -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    ox, oy = offset
    # Draw only track segments with both endpoints on the source image.
    for a, b in zip(track, track[1:]):
        if a["in_frame"] and b["in_frame"]:
            draw.line((a["x_px"]-ox, a["y_px"]-oy, b["x_px"]-ox, b["y_px"]-oy),
                      fill=(255, 190, 60), width=1)
    if point["in_frame"]:
        x, y = point["x_px"] - ox, point["y_px"] - oy
        r = marker_radius
        draw.ellipse((x-r, y-r, x+r, y+r), outline=(0, 255, 220), width=2)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            draw.line((x+dx*r, y+dy*r, x+dx*(r+7), y+dy*(r+7)), fill=(0, 255, 220), width=2)
    draw.rectangle((0, 0, image.width-1, 14), fill=(0, 0, 0))
    draw.text((3, 1), label, fill=(255, 255, 255))
    return image


def project_report(ephemeris: Path, *, image_path: Path | None = None, hdu_index: int = 0,
                   roi_radius: int = 64, low: float = 1, high: float = 99.8,
                   strength: float = 10, render: bool = True):
    """Return report and optional native-resolution RGB preview images."""
    if type(hdu_index) is not int or hdu_index < 0:
        raise ValueError("HDU index must be non-negative")
    if type(roi_radius) is not int or not 8 <= roi_radius <= 1024:
        raise ValueError("ROI radius must be in [8, 1024] pixels")
    raw = ephemeris.read_bytes()
    source = json.loads(raw)
    if source["schema_version"] != 1 or source["coordinate_type"] != COORDINATE_TYPE:
        raise ValueError("Unsupported ephemeris schema or coordinate type")
    rows = source["predictions"]
    stacks = [r for r in rows if r["kind"] == "stack"]
    if len(stacks) != 1:
        raise ValueError("Exactly one stack prediction is required")
    stack = stacks[0]
    if any(r["targetname"] != stack["targetname"] for r in rows):
        raise ValueError("Mixed target identities in ephemeris")
    if stack["epoch_status"] not in ("provisional_stack_epoch", "reported_stack_epoch"):
        raise ValueError("Unsupported stack epoch status")
    path = Path(stack["path"]) if image_path is None else image_path
    digest = sha256_file(path)
    if digest != stack["sha256"]:
        raise ValueError("FITS SHA-256 does not match stack prediction")
    with fits.open(path, mode="readonly", memmap=False, uint=True) as hdul:
        hdul.verify("exception")
        if hdu_index >= len(hdul):
            raise ValueError("Selected HDU does not exist")
        hdu = hdul[hdu_index]
        if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            raise ValueError("Selected HDU is not an image")
        header = hdu.header.copy()
        data = hdu.data
        if data is None or data.size == 0:
            raise ValueError("Empty image")
        plane, layout = _preview_plane(data, header)
        height, width = plane.shape
        inspection = inspect_wcs(header, width, height)
        if inspection.status != "unverified":
            raise ValueError(f"Missing or invalid celestial WCS: {inspection.status}")
        wcs = WCS(header, naxis=2)
        point = project_point(wcs, stack, width, height)
        frame_rows = [r for r in rows if r["kind"] == "frame"]
        frame_rows.sort(key=lambda r: Time(r["epoch_utc"], format="isot", scale="utc").jd)
        track = [project_point(wcs, r, width, height) for r in frame_rows]
        bounds = _roi_bounds(point, width, height, roi_radius)
        flags = list(source["flags"]) + ["wcs_not_independently_verified",
                 "prediction_not_detection", "track_projected_on_stack_grid_not_individual_frames",
                 "display_stretch_not_photometric", "hdu_selected_by_caller_not_in_ephemeris"]
        report = {"schema_version": 1, "source_ephemeris_sha256": hashlib.sha256(raw).hexdigest(),
                  "image": {"path": str(path), "sha256": digest, "hdu_index": hdu_index,
                            "shape": list(data.shape), "width": width, "height": height,
                            "preview_layout": layout},
                  "coordinate_type": COORDINATE_TYPE,
                  "pixel_convention": "zero_based_x_y_array_y_x_png_top_left",
                  "wcs": asdict(inspection), "targetname": stack["targetname"],
                  "prediction": point, "track_on_stack_grid": track,
                  "roi": bounds, "roi_radius_px": roi_radius, "stretch": None,
                  "formal_horizons_3sigma_arcsec": {"ra": stack.get("ra_3sigma_arcsec"),
                                                  "dec": stack.get("dec_3sigma_arcsec")},
                  "flags": flags}
        if not render:
            return report, None, None
        pixels, report["stretch"] = stretch(plane, low, high, strength)
        preview = Image.fromarray(pixels)
        full = _annotate(preview, point, track)
        roi = None
        if bounds is not None:
            x0, y0 = bounds["x0"], bounds["y0"]
            crop = preview.crop((x0, y0, bounds["x1_exclusive"], bounds["y1_exclusive"]))
            roi = _annotate(crop, point, track, offset=(x0, y0), marker_radius=12,
                            label="PREDICTED")
        return report, full, roi
