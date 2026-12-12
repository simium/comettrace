"""Compare source candidates with another epoch at the same sky coordinates."""
from contextlib import contextmanager, ExitStack
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, NoConvergence
from astropy.wcs.utils import pixel_to_skycoord, skycoord_to_pixel
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter

from comettrace.astrometry.projection import project_point
from comettrace.detection import (_calibrate, _centroid, _distance, _positive,
                                  INVALID_BITS, SKY_EXCLUSION_BITS, MIN_CONTROLS)
from comettrace.fitsio import sha256_file

MASK_SCHEMA = {"invalid_or_unsigned_max": 1, "source_estimation_exclusion": 2,
               "target_estimation_exclusion": 4, "invalid_rms": 8}


@contextmanager
def _maps(path, product, info, prediction):
    path = Path(path)
    digest = sha256_file(path)
    if digest != product["sha256"]:
        raise ValueError(f"Background FITS SHA-256 mismatch: {path}")
    with fits.open(path, mode="readonly", memmap=True) as hdul:
        hdul.verify("exception")
        if hdul[0].header.get("ORIGSHA") != info["sha256"]:
            raise ValueError("Background source FITS identity mismatch")
        if [h.name for h in hdul] != ["PRIMARY", "BACKGROUND", "RESIDUAL", "RMS", "MASK"]:
            raise ValueError("Unexpected background HDU layout")
        for h in hdul:
            if h.verify_checksum() != 1 or h.verify_datasum() != 1:
                raise ValueError("Invalid or missing FITS checksum")
        shape = (info["height"], info["width"])
        for name in ("BACKGROUND", "RESIDUAL", "RMS", "MASK"):
            if hdul[name].shape != shape:
                raise ValueError("Background map dimensions mismatch")
        wcs = WCS(hdul["RESIDUAL"].header, naxis=2)
        actual = project_point(wcs, prediction, shape[1], shape[0])
        if math.hypot(actual["x_px"]-prediction["x_px"], actual["y_px"]-prediction["y_px"]) > .001:
            raise ValueError("Prediction does not match residual WCS")
        yield hdul, wcs, {"path": str(path), "sha256": digest}


def _cutout(hdul, x, y, radius):
    height, width = hdul["RESIDUAL"].shape
    ix, iy = math.floor(x+.5), math.floor(y+.5)
    x0, x1 = max(0, ix-radius), min(width, ix+radius+1)
    y0, y1 = max(0, iy-radius), min(height, iy+radius+1)
    data = np.array(hdul["RESIDUAL"].data[y0:y1, x0:x1], dtype=np.float64)
    rms = np.array(hdul["RMS"].data[y0:y1, x0:x1], dtype=np.float64)
    mask = np.array(hdul["MASK"].data[y0:y1, x0:x1])
    if mask.dtype.kind != "u" or np.any(mask & ~np.array(15, dtype=mask.dtype)):
        raise ValueError("Unknown quality-mask bits")
    return data, rms, mask, x0, y0


def _valid(data, rms, mask):
    return np.isfinite(data) & np.isfinite(rms) & (rms > 0) & ((mask & INVALID_BITS) == 0)


def morphology(data, valid, x, y, radius=5):
    """Descriptive positive-residual moments, not a PSF fit or calibrated flux."""
    if not (radius <= x <= data.shape[1]-1-radius and radius <= y <= data.shape[0]-1-radius):
        return {"status": "incomplete_aperture"}
    yy, xx = np.mgrid[:data.shape[0], :data.shape[1]]
    region = (xx-x)**2+(yy-y)**2 <= radius**2
    if not np.all(valid[region]):
        return {"status": "invalid_pixels"}
    values = data[region]
    weights = np.maximum(values, 0)
    total = float(weights.sum())
    if total <= 0:
        return {"status": "no_positive_weight"}
    dx, dy = xx[region], yy[region]
    cx, cy = float(np.sum(weights*dx)/total), float(np.sum(weights*dy)/total)
    ux, uy = dx-cx, dy-cy
    cov = np.array([[np.sum(weights*ux*ux), np.sum(weights*ux*uy)],
                    [np.sum(weights*ux*uy), np.sum(weights*uy*uy)]])/total
    minor, major = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0))
    return {"status": "ok", "radius_px": radius, "sum_residual": float(values.sum()),
            "peak_residual": float(values.max()), "positive_weight_sum": total,
            "moment_sigma_major_px": float(major), "moment_sigma_minor_px": float(minor),
            "axis_ratio": float(minor/major) if major > 0 else None}


def reference_evidence(data, rms, mask, *, x, y, match_radius=3., control_radius=256.,
                       threshold=5., reference_target_nearby=False):
    """Inspect one predicted stationary location on the reference pixel grid."""
    valid = _valid(data, rms, mask)
    sky = valid & ((mask & SKY_EXCLUSION_BITS) == 0)
    distance = _distance(data.shape, x, y)
    support = 4
    response = gaussian_filter(np.where(valid, data, 0), 1., radius=support, mode="constant", cval=0)
    complete = maximum_filter((~valid).astype(np.uint8), size=9, mode="constant", cval=1) == 0
    clean = maximum_filter((~sky).astype(np.uint8), size=9, mode="constant", cval=1) == 0
    search = distance <= match_radius
    covered = bool(match_radius+support <= x <= data.shape[1]-1-match_radius-support and
                   match_radius+support <= y <= data.shape[0]-1-match_radius-support and
                   np.any(search) and np.all(complete[search]))
    cal = _calibrate(response, clean, distance, max(12., match_radius), control_radius, support)
    result = {"classification": "insufficient_reference_sensitivity", "calibration": cal,
              "complete_match_coverage": covered, "reference_target_nearby": reference_target_nearby,
              "match_count": 0, "matches": [], "forced_filter_score": None,
              "maximum_valid_score_in_match_region": None}
    if cal["status"] != "ok":
        return result
    scores = (response-cal["center"])/cal["mad_sigma"]
    ix, iy = math.floor(x+.5), math.floor(y+.5)
    if 0 <= ix < data.shape[1] and 0 <= iy < data.shape[0] and complete[iy, ix]:
        result["forced_filter_score"] = float(scores[iy, ix])
    if np.any(search & complete):
        result["maximum_valid_score_in_match_region"] = float(np.max(scores[search & complete]))
    peaks = (search & complete & (scores >= threshold) &
             (scores == maximum_filter(scores, size=3, mode="constant", cval=-np.inf)))
    for iy, ix in zip(*np.nonzero(peaks)):
        cx, cy, method = _centroid(data, valid, int(ix), int(iy), 1.)
        result["matches"].append({"x_px": cx, "y_px": cy, "peak_x_px": int(ix),
                                  "peak_y_px": int(iy), "centroid_method": method,
                                  "distance_px": math.hypot(cx-x, cy-y),
                                  "empirical_score": float(scores[iy, ix]),
                                  "morphology": morphology(data, valid, cx, cy)})
    result["matches"].sort(key=lambda m: (m["distance_px"], -m["empirical_score"]))
    result["match_count"] = len(result["matches"])
    if result["matches"]:
        unique = (len(result["matches"]) == 1 and covered and not reference_target_nearby
                  and result["matches"][0]["distance_px"] <= match_radius)
        result["classification"] = "stationary_source_compatible" if unique else "ambiguous_match"
    elif covered:
        result["classification"] = "no_reference_counterpart"
    return result


def _sky(candidate):
    ra, dec = float(candidate["ra_deg"]), float(candidate["dec_deg"])
    if not (math.isfinite(ra) and math.isfinite(dec) and 0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("Invalid candidate sky coordinates")
    return SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")


def _stamp(hdul, x, y, radius=16):
    data, rms, mask, x0, y0 = _cutout(hdul, x, y, radius)
    valid = _valid(data, rms, mask)
    pixels = np.zeros(data.shape, dtype=np.uint8)
    pixels[valid] = np.rint(np.clip((data[valid]/rms[valid]+3)/11, 0, 1)*255).astype(np.uint8)
    image = Image.new("RGB", (2*radius+1, 2*radius+1))
    ix, iy = math.floor(x+.5), math.floor(y+.5)
    ox, oy = x0-(ix-radius), y0-(iy-radius)
    image.paste(Image.fromarray(pixels).convert("RGB"), (ox, oy))
    return image, (x-ix+radius, y-iy+radius), (ix-radius, iy-radius)


def _montage(rows, target_hdul, ref_hdul):
    # Three candidate pairs per row, each panel displays native pixels enlarged 3x.
    panel, cell_w, cell_h, cols = 99, 212, 151, 3
    image = Image.new("RGB", (cols*cell_w, max(1, math.ceil(len(rows)/cols))*cell_h), (18, 22, 27))
    draw = ImageDraw.Draw(image)
    for i, row in enumerate(rows):
        ox, oy = i%cols*cell_w, i//cols*cell_h
        candidate, evidence = row["candidate"], row["reference"]
        draw.text((ox+4, oy+2), f'#{candidate["id"]}  {candidate["separation_arcsec"]:.1f} arcsec',
                  fill=(240, 240, 240))
        draw.text((ox+4, oy+16), evidence["classification"].replace("_", " "),
                  fill=(240, 240, 240))
        positions = [(target_hdul, candidate["x_px"], candidate["y_px"], "Detection"),
                     (ref_hdul, evidence.get("x_px"), evidence.get("y_px"), "Reference")]
        for j, (hdul, x, y, label) in enumerate(positions):
            px, py = ox+4+j*104, oy+34
            if x is None or y is None or not (0 <= x < hdul["RESIDUAL"].shape[1] and 0 <= y < hdul["RESIDUAL"].shape[0]):
                draw.rectangle((px, py, px+panel-1, py+panel-1), fill=(0, 0, 0))
                continue
            stamp, center, origin = _stamp(hdul, x, y)
            stamp = stamp.resize((panel, panel), Image.Resampling.NEAREST)
            image.paste(stamp, (px, py))
            cx, cy = px+3*center[0]+1, py+3*center[1]+1
            draw.ellipse((cx-9, cy-9, cx+9, cy+9), outline=(0, 255, 220))
            if j == 1:
                for match in evidence.get("matches", []):
                    mx, my = px+3*(match["x_px"]-origin[0])+1, py+3*(match["y_px"]-origin[1])+1
                    draw.ellipse((mx-5, my-5, mx+5, my+5), outline=(255, 190, 60))
            draw.text((px, py+panel+2), label, fill=(220, 220, 220))
    if not rows:
        draw.text((8, 8), "No input candidates", fill=(240, 240, 240))
    return image


def analyze_vetting(detection: Path, reference: Path, *, detection_maps=None,
                    reference_maps=None, match_radius=3., control_radius=256.,
                    threshold=5., render=False):
    match_radius = _positive(match_radius, "Match radius", 16)
    control_radius = _positive(control_radius, "Control radius", 512)
    threshold = _positive(threshold, "Threshold", 100)
    if control_radius < max(64, match_radius+24):
        raise ValueError("Control radius too small")
    raw_d, raw_r = detection.read_bytes(), reference.read_bytes()
    source, ref = json.loads(raw_d), json.loads(raw_r)
    if source["schema_version"] != 1 or source["algorithm"]["name"] != "local_multiscale_gaussian_empirical_mad":
        raise ValueError("Unsupported detection schema")
    if (ref["schema_version"] != 1 or ref["algorithm"]["name"] != "photutils_background2d_two_pass"
            or ref["mask_bits"] != MASK_SCHEMA):
        raise ValueError("Unsupported reference background schema")
    if source["targetname"] != ref["targetname"]:
        raise ValueError("Reference must have the same target identity")
    if source["image"]["sha256"] == ref["image"]["sha256"]:
        raise ValueError("Reference must be a different original image")
    t0 = Time(source["prediction"]["epoch_utc"], format="isot", scale="utc")
    t1 = Time(ref["prediction"]["epoch_utc"], format="isot", scale="utc")
    dt = float((t1-t0).sec)
    if not math.isfinite(dt) or abs(dt) < 1:
        raise ValueError("Reference must have a distinct epoch")
    product = ref.get("products", {}).get("fits")
    if not product:
        raise ValueError("Reference background FITS product required")
    candidates = source["candidates"]
    if len(candidates) > 200 or len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Invalid candidate list")
    rows = []
    with ExitStack() as stack:
        dh, dw, dmeta = stack.enter_context(_maps(
            detection_maps or source["maps"]["path"], source["maps"], source["image"], source["prediction"]))
        rh, rw, rmeta = stack.enter_context(_maps(
            reference_maps or product["path"], product, ref["image"], ref["prediction"]))
        height, width = rh["RESIDUAL"].shape
        for candidate in candidates:
            sky = _sky(candidate)
            dx, dy = float(candidate["x_px"]), float(candidate["y_px"])
            if not (0 <= dx < dh["RESIDUAL"].shape[1] and 0 <= dy < dh["RESIDUAL"].shape[0]):
                raise ValueError("Candidate outside detection image")
            original_sky = pixel_to_skycoord(dx, dy, dw, origin=0, mode="all").icrs
            if sky.separation(original_sky).arcsec > .001:
                raise ValueError("Candidate coordinates do not match detection WCS")
            data, rms, mask, ox, oy = _cutout(dh, dx, dy, 8)
            shape = morphology(data, _valid(data, rms, mask), dx-ox, dy-oy)
            evidence = {"classification": "outside_reference_coverage", "x_px": None, "y_px": None,
                        "matches": [], "match_count": 0}
            try:
                x, y = map(float, skycoord_to_pixel(sky, rw, origin=0, mode="all"))
            except NoConvergence:
                evidence["classification"] = "reference_projection_failed"
                rows.append({"candidate": candidate, "morphology": shape, "reference": evidence})
                continue
            if math.isfinite(x) and math.isfinite(y):
                evidence.update(x_px=x, y_px=y)
                if 0 <= x < width and 0 <= y < height:
                    back = pixel_to_skycoord(x, y, rw, origin=0, mode="all")
                    if sky.separation(back).arcsec > .05:
                        evidence["classification"] = "reference_projection_failed"
                    else:
                        data, rms, mask, ox, oy = _cutout(rh, x, y, math.ceil(control_radius))
                        protection = float(ref["algorithm"].get("target_protection_radius_px", 16))
                        near = math.hypot(x-ref["prediction"]["x_px"], y-ref["prediction"]["y_px"]) <= protection+match_radius
                        evidence.update(reference_evidence(
                            data, rms, mask, x=x-ox, y=y-oy, match_radius=match_radius,
                            control_radius=control_radius, threshold=threshold, reference_target_nearby=near))
                        for match in evidence["matches"]:
                            for key in ("x_px", "peak_x_px"):
                                match[key] += ox
                            for key in ("y_px", "peak_y_px"):
                                match[key] += oy
                            measured = pixel_to_skycoord(match["x_px"], match["y_px"], rw, origin=0, mode="all").icrs
                            match.update(ra_deg=float(measured.ra.deg), dec_deg=float(measured.dec.deg),
                                         separation_arcsec=float(sky.separation(measured).arcsec))
            else:
                evidence["classification"] = "reference_projection_failed"
            rows.append({"candidate": candidate, "morphology": shape, "reference": evidence})
        preview = _montage(rows, dh, rh) if render else None
    counts = {}
    for row in rows:
        label = row["reference"]["classification"]
        counts[label] = counts.get(label, 0)+1
    predicted_motion = _sky(source["prediction"]).separation(_sky(ref["prediction"])).arcsec
    report = {"schema_version": 1, "source_detection_sha256": hashlib.sha256(raw_d).hexdigest(),
              "source_reference_background_sha256": hashlib.sha256(raw_r).hexdigest(),
              "detection_maps": dmeta, "reference_maps": rmeta,
              "targetname": source["targetname"], "detection_prediction": source["prediction"],
              "reference_prediction": ref["prediction"], "reference_minus_detection_epoch_s": dt,
              "predicted_displacement_arcsec": float(predicted_motion),
              "algorithm": {"name": "cross_epoch_wcs_counterpart_vetting",
                            "match_radius_reference_px": match_radius, "control_radius_px": control_radius,
                            "reference_filter_sigma_px": 1., "threshold": threshold,
                            "min_controls": MIN_CONTROLS, "morphology_radius_px": 5,
                            "astropy_version": version("astropy"), "scipy_version": version("scipy"),
                            "numpy_version": version("numpy")},
              "candidate_count": len(rows), "classification_counts": counts, "candidates": rows,
              "flags": list(dict.fromkeys(source["flags"] + ref["flags"] + [
                  "wcs_only_no_independent_registration", "match_radius_not_astrometric_uncertainty",
                  "reference_counterpart_not_proof_of_stationarity", "absence_not_evidence_of_motion",
                  "reference_sensitivity_not_matched", "empirical_scores_not_gaussian_significances",
                  "morphology_not_psf_fit", "no_comet_identifications"]))}
    return report, preview
