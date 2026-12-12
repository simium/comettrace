"""Ephemeris-guided source proposals, not comet identification."""
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter

from comettrace.astrometry.projection import project_point
from comettrace.fitsio import sha256_file

INVALID_BITS = 1 | 8
SKY_EXCLUSION_BITS = 1 | 2 | 4 | 8
MIN_CONTROLS = 100


def _positive(value, label, maximum):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 < value <= maximum):
        raise ValueError(f"{label} must be finite and in (0, {maximum}]")
    return float(value)


def _distance(shape, x, y):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return np.hypot(xx-x, yy-y)


def _calibrate(response, clean, distances, search_radius, control_radius, support):
    """Sample disjoint square filter footprints in a local sky annulus."""
    spacing = 2*support + 1
    # Fixed lattice, no response-dependent sample selection.
    sample = np.zeros(clean.shape, dtype=bool)
    sample[::spacing, ::spacing] = True
    selection = (sample & clean & (distances >= search_radius + support)
                 & (distances <= control_radius - support))
    values = response[selection]
    values = values[np.isfinite(values)]
    result = {"control_count": int(values.size), "control_spacing_px": spacing,
              "center": None, "mad_sigma": None, "status": "insufficient_controls"}
    if values.size < MIN_CONTROLS:
        return result
    center = float(np.median(values))
    sigma = float(1.4826*np.median(np.abs(values-center)))
    if not math.isfinite(sigma) or sigma <= 0:
        result["status"] = "degenerate_controls"
        return result
    result.update(center=center, mad_sigma=sigma, status="ok")
    return result


def _centroid(residual, valid, x, y, sigma):
    radius = max(2, math.ceil(2*sigma))
    x0, x1 = max(0, x-radius), min(residual.shape[1], x+radius+1)
    y0, y1 = max(0, y-radius), min(residual.shape[0], y+radius+1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    circular = (xx-x)**2 + (yy-y)**2 <= radius**2
    good = valid[y0:y1, x0:x1] & circular
    weights = np.where(good, np.maximum(residual[y0:y1, x0:x1], 0), 0)
    total = float(weights.sum())
    if total <= 0 or not math.isfinite(total):
        return float(x), float(y), "peak_only"
    return float((weights*xx).sum()/total), float((weights*yy).sum()/total), "positive_residual_centroid"


def _apertures(residual, valid, sky, distance, x, y, search_radius, control_radius):
    """Pixel-center aperture sums; empirical scatter from disjoint sky apertures."""
    results = []
    for radius in (3, 5, 8, 16):
        target = distance <= radius
        count = int(target.sum())
        good_count = int((target & valid).sum())
        # Reject apertures truncated by the cutout boundary.
        complete = (radius <= x <= residual.shape[1]-1-radius and
                    radius <= y <= residual.shape[0]-1-radius)
        flux = float(residual[target].sum(dtype=np.float64)) if complete and count == good_count and count else None
        yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
        # Match the target's fractional-pixel phase for integer-translated controls.
        fx, fy = x-math.floor(x+.5), y-math.floor(y+.5)
        kernel = ((xx-fx)**2+(yy-fy)**2 <= radius**2).astype(np.float32)
        # Correlation, not convolution: preserve the fractional-pixel phase.
        from scipy.ndimage import correlate
        sums = correlate(np.where(valid, residual, 0), kernel, mode="constant", cval=0)
        clean_count = correlate(sky.astype(np.float32), kernel, mode="constant", cval=0)
        clean = clean_count >= kernel.sum()-.5
        cal = _calibrate(sums, clean, distance, search_radius, control_radius, radius+1)
        score = None
        if flux is not None and cal["status"] == "ok":
            score = (flux-cal["center"])/cal["mad_sigma"]
        results.append({"radius_px": radius, "pixel_count": count,
                        "valid_pixel_count": good_count, "sum_residual": flux,
                        "empirical_score": score, "calibration": cal})
    return results


def detect_sources(residual, rms, mask, *, x, y, search_radius=64, control_radius=384,
                   scales=(1.0, 2.0, 4.0, 8.0), threshold=5.0, max_candidates=30):
    """Search a local cutout; coordinates here are cutout-relative pixel centers."""
    search_radius = _positive(search_radius, "Search radius", 256)
    control_radius = _positive(control_radius, "Control radius", 1024)
    threshold = _positive(threshold, "Threshold", 100)
    if type(max_candidates) is not int or not 1 <= max_candidates <= 200:
        raise ValueError("max_candidates must be in [1, 200]")
    scales = tuple(sorted(set(_positive(s, "Gaussian sigma", 16) for s in scales)))
    if not scales or len(scales) > 8:
        raise ValueError("Specify 1 to 8 distinct Gaussian scales")
    if control_radius <= search_radius + 8*max(scales):
        raise ValueError("Control radius must exceed search radius plus eight times largest scale")
    if residual.ndim != 2 or rms.shape != residual.shape or mask.shape != residual.shape:
        raise ValueError("Residual, RMS and mask shapes differ")
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < residual.shape[1] and 0 <= y < residual.shape[0]):
        raise ValueError("Prediction outside cutout")
    if mask.dtype.kind != "u" or np.any(mask & ~np.array(15, dtype=mask.dtype)):
        raise ValueError("Unknown quality-mask bits")
    valid = np.isfinite(residual) & np.isfinite(rms) & (rms > 0) & ((mask & INVALID_BITS) == 0)
    sky = valid & ((mask & SKY_EXCLUSION_BITS) == 0)
    distances = _distance(residual.shape, x, y)
    search = distances <= search_radius
    data = np.where(valid, residual, 0).astype(np.float64)
    calibrations, proposals = [], []
    for sigma in scales:
        support = math.ceil(4*sigma)
        # Standardize the linear filter response using independent sky footprints,
        # not sqrt(N) pixel noise or theoretical Gaussian tail probabilities.
        response = gaussian_filter(data, sigma, radius=support, mode="constant", cval=0)
        complete = maximum_filter((~valid).astype(np.uint8), size=2*support+1,
                                  mode="constant", cval=1) == 0
        clean = maximum_filter((~sky).astype(np.uint8), size=2*support+1,
                               mode="constant", cval=1) == 0
        cal = _calibrate(response, clean, distances, search_radius, control_radius, support)
        cal.update(sigma_px=sigma, support_radius_px=support,
                   searchable_pixel_count=int(np.count_nonzero(search & complete)),
                   search_pixel_count=int(search.sum()))
        calibrations.append(cal)
        if cal["status"] != "ok":
            continue
        scores = (response-cal["center"])/cal["mad_sigma"]
        peak_window = 2*max(1, math.ceil(sigma))+1
        peaks = (search & complete & (scores >= threshold) &
                 (scores == maximum_filter(scores, size=peak_window, mode="constant", cval=-np.inf)))
        py, px = np.nonzero(peaks)
        for iy, ix in zip(py, px):
            cx, cy, method = _centroid(residual, valid, int(ix), int(iy), sigma)
            proposals.append({"peak_x_px": int(ix), "peak_y_px": int(iy),
                              "x_px": cx, "y_px": cy, "centroid_method": method,
                              "scale_sigma_px": sigma, "empirical_score": float(scores[iy, ix]),
                              "filter_response": float(response[iy, ix]),
                              "distance_from_prediction_px": math.hypot(cx-x, cy-y)})
    proposals.sort(key=lambda c: (-c["empirical_score"], c["peak_y_px"], c["peak_x_px"], c["scale_sigma_px"]))
    candidates = []
    for candidate in proposals:
        if any(math.hypot(candidate["peak_x_px"]-old["peak_x_px"],
                          candidate["peak_y_px"]-old["peak_y_px"]) <=
               max(2., candidate["scale_sigma_px"], old["scale_sigma_px"])
               for old in candidates):
            continue
        candidate["id"] = len(candidates)+1
        candidate["classification"] = "unidentified_image_source"
        candidates.append(candidate)
    total = len(candidates)
    candidates = candidates[:max_candidates]
    usable = [c for c in calibrations if c["status"] == "ok" and c["searchable_pixel_count"] > 0]
    complete_search = len(usable) == len(calibrations) and all(
        c["searchable_pixel_count"] == c["search_pixel_count"] for c in usable)
    status = ("candidates_found" if candidates else "no_candidates_above_threshold"
              if usable else "insufficient_calibration")
    return {"status": status, "all_scales_fully_searchable": complete_search,
            "calibrations": calibrations, "candidates": candidates,
            "candidate_count_before_limit": total,
            "forced_apertures": _apertures(residual, valid, sky, distances, x, y,
                                           search_radius, control_radius)}


def analyze_detection(background: Path, *, maps_path=None, search_radius=64,
                      control_radius=384, scales=(1., 2., 4., 8.), threshold=5.,
                      max_candidates=30, render=False):
    raw = background.read_bytes()
    source = json.loads(raw)
    if source["schema_version"] != 1 or source["algorithm"]["name"] != "photutils_background2d_two_pass":
        raise ValueError("Unsupported background schema")
    expected_bits = {"invalid_or_unsigned_max": 1, "source_estimation_exclusion": 2,
                     "target_estimation_exclusion": 4, "invalid_rms": 8}
    if source["mask_bits"] != expected_bits:
        raise ValueError("Unsupported background mask schema")
    product = source.get("products", {}).get("fits")
    if not product:
        raise ValueError("Background FITS product required; rerun background with --products")
    path = Path(product["path"]) if maps_path is None else Path(maps_path)
    digest = sha256_file(path)
    if digest != product["sha256"]:
        raise ValueError("Background FITS SHA-256 mismatch")
    point = source["prediction"]
    if not point["in_frame"]:
        raise ValueError("Prediction outside image")
    radius = math.ceil(_positive(control_radius, "Control radius", 1024))
    info = source["image"]
    width, height = info["width"], info["height"]
    x, y = float(point["x_px"]), float(point["y_px"])
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height):
        raise ValueError("Prediction outside image")
    x0, x1 = max(0, math.floor(x)-radius), min(width, math.floor(x)+radius+2)
    y0, y1 = max(0, math.floor(y)-radius), min(height, math.floor(y)+radius+2)
    with fits.open(path, mode="readonly", memmap=True, checksum=True) as hdul:
        hdul.verify("exception")
        if hdul[0].header.get("ORIGSHA") != info["sha256"]:
            raise ValueError("Background source FITS identity mismatch")
        if [h.name for h in hdul] != ["PRIMARY", "BACKGROUND", "RESIDUAL", "RMS", "MASK"]:
            raise ValueError("Unexpected background HDU layout")
        for h in hdul:
            if h.verify_checksum() != 1 or h.verify_datasum() != 1:
                raise ValueError("Invalid or missing FITS checksum")
        for name in ("BACKGROUND", "RESIDUAL", "RMS", "MASK"):
            if hdul[name].shape != (height, width):
                raise ValueError("Background map dimensions mismatch")
        wcs = WCS(hdul["RESIDUAL"].header, naxis=2)
        actual = project_point(wcs, point, width, height)
        if math.hypot(actual["x_px"]-x, actual["y_px"]-y) > .001:
            raise ValueError("Prediction does not match residual WCS")
        residual = np.array(hdul["RESIDUAL"].data[y0:y1, x0:x1], dtype=np.float64)
        rms = np.array(hdul["RMS"].data[y0:y1, x0:x1], dtype=np.float64)
        mask = np.array(hdul["MASK"].data[y0:y1, x0:x1])
    result = detect_sources(residual, rms, mask, x=x-x0, y=y-y0,
                            search_radius=search_radius, control_radius=control_radius,
                            scales=scales, threshold=threshold, max_candidates=max_candidates)
    predicted_sky = SkyCoord(ra=point["ra_deg"], dec=point["dec_deg"], unit="deg", frame="icrs")
    for candidate in result["candidates"]:
        for key in ("x_px", "peak_x_px"):
            candidate[key] += x0
        for key in ("y_px", "peak_y_px"):
            candidate[key] += y0
        sky = pixel_to_skycoord(candidate["x_px"], candidate["y_px"], wcs, origin=0, mode="all").icrs
        candidate.update(ra_deg=float(sky.ra.deg), dec_deg=float(sky.dec.deg),
                         separation_arcsec=float(sky.separation(predicted_sky).arcsec))
    report = {"schema_version": 1, "source_background_sha256": hashlib.sha256(raw).hexdigest(),
              "maps": {"path": str(path), "sha256": digest}, "image": info,
              "targetname": source["targetname"], "prediction": point,
              "algorithm": {"name": "local_multiscale_gaussian_empirical_mad",
                            "scales_sigma_px": sorted(set(scales)), "search_radius_px": search_radius,
                            "control_radius_px": control_radius, "threshold": threshold,
                            "min_controls": MIN_CONTROLS, "max_candidates": max_candidates,
                            "numpy_version": version("numpy"), "scipy_version": version("scipy"),
                            "astropy_version": version("astropy")},
              "cutout": {"x0": x0, "y0": y0, "x1_exclusive": x1, "y1_exclusive": y1},
              **result, "flags": list(source["flags"]) + [
                  "candidates_not_comet_identifications", "empirical_scores_not_gaussian_significances",
                  "multiple_trials_not_calibrated", "control_sky_selection_may_bias_noise",
                  "centroids_not_precision_astrometry", "no_catalogue_or_motion_vetting",
                  "non_detection_limits_not_calibrated"]}
    preview = None
    if render:
        good = np.isfinite(residual) & np.isfinite(rms) & (rms > 0) & ((mask & INVALID_BITS) == 0)
        pixels = np.zeros(residual.shape, dtype=np.uint8)
        pixels[good] = np.rint(np.clip((residual[good]/rms[good]+3)/11, 0, 1)*255).astype(np.uint8)
        # Search area plus margin, native pixels; enlarge only for legibility.
        margin = math.ceil(search_radius)+24
        a, b = max(0, math.floor(x-x0)-margin), max(0, math.floor(y-y0)-margin)
        c, d = min(pixels.shape[1], math.floor(x-x0)+margin+1), min(pixels.shape[0], math.floor(y-y0)+margin+1)
        preview = Image.fromarray(pixels[b:d, a:c]).convert("RGB")
        draw = ImageDraw.Draw(preview)
        px, py = x-x0-a, y-y0-b
        draw.ellipse((px-8, py-8, px+8, py+8), outline=(0, 255, 220))
        draw.ellipse((px-search_radius, py-search_radius, px+search_radius, py+search_radius),
                     outline=(0, 180, 160))
        for candidate in result["candidates"]:
            cx, cy = candidate["x_px"]-x0-a, candidate["y_px"]-y0-b
            draw.ellipse((cx-5, cy-5, cx+5, cy+5), outline=(255, 190, 60))
            draw.text((cx+6, cy-6), str(candidate["id"]), fill=(255, 190, 60))
        report["preview_crop"] = {"x0": x0+a, "y0": y0+b, "width": preview.width, "height": preview.height}
    return report, preview
