"""Experimental source-masked diffuse emission search with empirical controls."""
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
from astropy.wcs.utils import pixel_to_skycoord
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter

from comettrace.detection import _positive, _distance, MIN_CONTROLS
from comettrace.vetting import _maps, _cutout, _valid, MASK_SCHEMA

# Fixed coverage strata. A control and a search pixel use identical operators.
COVERAGE_EDGES = (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def _coverage_bin(coverage):
    return np.minimum(np.searchsorted(COVERAGE_EDGES, coverage, side="right")-1, 9)


def _robust(values):
    values = values[np.isfinite(values)]
    out = {"count": int(values.size), "median": None, "mad_sigma": None,
           "status": "insufficient_controls"}
    if values.size < MIN_CONTROLS:
        return out
    center = float(np.median(values))
    sigma = float(1.4826*np.median(np.abs(values-center)))
    if not math.isfinite(sigma) or sigma <= 0:
        out["status"] = "degenerate_controls"
    else:
        out.update(median=center, mad_sigma=sigma, status="ok")
    return out


def _filter(data, rms, mask, sigma, min_coverage):
    support = math.ceil(4*sigma)
    valid = _valid(data, rms, mask)
    # The source mask was inferred from the image itself. Its selection bias,
    # including possible suppression of comet signal, must be calibrated later.
    keep = valid & ((mask & 2) == 0)
    def smooth(a):
        return gaussian_filter(a, sigma, radius=support, mode="constant", cval=0)
    coverage = np.clip(smooth(keep.astype(np.float64)), 0, 1)
    numerator = smooth(np.where(keep, data, 0).astype(np.float64))
    noise_sum = smooth(np.where(keep, rms, 0).astype(np.float64))
    response = np.full(data.shape, np.nan)
    noise = np.full(data.shape, np.nan)
    # Allow missing masked samples, but never silently pad an image edge.
    inside = np.zeros(data.shape, dtype=bool)
    if min(data.shape) > 2*support:
        inside[support:-support, support:-support] = True
    good = inside & (coverage >= min_coverage) & (noise_sum > 0) & np.isfinite(noise_sum)
    np.divide(numerator, coverage, out=response, where=good)
    np.divide(noise_sum, coverage, out=noise, where=good)
    normalized = np.full(data.shape, np.nan)
    np.divide(response, noise, out=normalized, where=good)
    return response, noise, normalized, coverage, support


def _measure(ix, iy, response, noise, normalized, coverage, scores, bins, calibrations):
    score = float(scores[iy, ix]) if np.isfinite(scores[iy, ix]) else None
    status = "ok" if score is not None else (
        "insufficient_controls" if np.isfinite(normalized[iy, ix]) else "insufficient_coverage")
    index = int(bins[iy, ix])
    if status == "insufficient_controls":
        status = calibrations[index]["status"]
    def number(array):
        value = float(array[iy, ix])
        return value if math.isfinite(value) else None
    return {"x_px": int(ix), "y_px": int(iy), "status": status,
            "kernel_coverage": number(coverage), "coverage_bin": index,
            "response": number(response), "weighted_pixel_rms": number(noise),
            "normalized_response": number(normalized), "empirical_score": score}


def analyze_scales(data, rms, mask, *, x, y, scales=(4., 8., 12.),
                   search_radius=64., control_radius=640., min_coverage=.6,
                   threshold=5., max_peaks=10, render=False):
    """Use one masked operator for target and controls; scores are descriptive."""
    search_radius = _positive(search_radius, "Search radius", 256)
    control_radius = _positive(control_radius, "Control radius", 1024)
    threshold = _positive(threshold, "Threshold", 100)
    min_coverage = _positive(min_coverage, "Minimum coverage", 1)
    if min_coverage < .5:
        raise ValueError("Minimum coverage must be at least 0.5")
    scales = sorted(set(_positive(s, "Gaussian sigma", 24) for s in scales))
    if not scales or len(scales) > 8:
        raise ValueError("Specify 1 to 8 distinct Gaussian scales")
    if control_radius <= search_radius + 2*math.sqrt(2)*math.ceil(4*max(scales)):
        raise ValueError("Control radius too small for requested filter support")
    if type(max_peaks) is not int or not 1 <= max_peaks <= 30:
        raise ValueError("max_peaks must be in [1, 30]")
    if data.ndim != 2 or rms.shape != data.shape or mask.shape != data.shape:
        raise ValueError("Residual, RMS and mask shapes differ")
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < data.shape[1] and 0 <= y < data.shape[0]):
        raise ValueError("Prediction outside cutout")
    if mask.dtype.kind != "u" or np.any(mask & ~np.array(15, dtype=mask.dtype)):
        raise ValueError("Unknown quality-mask bits")
    ix, iy = math.floor(x+.5), math.floor(y+.5)
    if ix >= data.shape[1] or iy >= data.shape[0]:
        raise ValueError("Nearest predicted pixel outside cutout")
    distance = _distance(data.shape, x, y)
    search = distance <= search_radius
    results, panels = [], []
    for sigma in scales:
        response, noise, normalized, coverage, support = _filter(data, rms, mask, sigma, min_coverage)
        bins = _coverage_bin(coverage)
        spacing = 2*support+1
        lattice = np.zeros(data.shape, dtype=bool)
        lattice[::spacing, ::spacing] = True
        # The square footprint is fully contained in the control annulus.
        diagonal = math.sqrt(2)*support
        target_free = maximum_filter(((mask & 4) != 0).astype(np.uint8),
                                     size=spacing, mode="constant", cval=1) == 0
        controls = (lattice & target_free & np.isfinite(normalized) &
                    (distance >= search_radius+diagonal) &
                    (distance <= control_radius-diagonal))
        calibrations = []
        scores = np.full(data.shape, np.nan)
        for k in range(10):
            cal = _robust(normalized[controls & (bins == k)])
            cal.update(bin=k, coverage_low=COVERAGE_EDGES[k],
                       coverage_high=COVERAGE_EDGES[k+1],
                       upper_inclusive=k == 9)
            calibrations.append(cal)
            if cal["status"] == "ok":
                use = np.isfinite(normalized) & (bins == k)
                scores[use] = (normalized[use]-cal["median"])/cal["mad_sigma"]
        forced = _measure(ix, iy, response, noise, normalized, coverage, scores, bins, calibrations)
        forced["offset_from_prediction_px"] = math.hypot(ix-x, iy-y)
        # Find peaks in the continuous normalized response, not in scores with
        # discontinuities at coverage-bin boundaries.
        finite_response = np.where(np.isfinite(normalized), normalized, -np.inf)
        peak_window = 2*max(1, math.ceil(sigma))+1
        peaks = (search & np.isfinite(scores) & (scores >= threshold) &
                 (finite_response == maximum_filter(finite_response, size=peak_window,
                                                      mode="constant", cval=-np.inf)))
        py, px = np.nonzero(peaks)
        ordered = sorted(zip(py, px), key=lambda p: (-scores[p], p[0], p[1]))
        proposals = []
        for j, i in ordered[:max_peaks]:
            m = _measure(i, j, response, noise, normalized, coverage, scores, bins, calibrations)
            m["distance_from_prediction_px"] = math.hypot(i-x, j-y)
            m["classification"] = "unidentified_diffuse_response"
            proposals.append(m)
        searchable = int(np.count_nonzero(search & np.isfinite(scores)))
        results.append({"sigma_px": sigma, "support_radius_px": support,
                        "control_spacing_px": spacing, "control_count": int(controls.sum()),
                        "coverage_calibrations": calibrations, "forced": forced,
                        "search_pixel_count": int(search.sum()),
                        "coverage_valid_search_pixels": int(np.count_nonzero(search & np.isfinite(normalized))),
                        "calibrated_search_pixels": searchable,
                        "status": "ok" if searchable else "insufficient_calibration_or_coverage",
                        "peak_count_before_limit": len(ordered), "peaks": proposals})
        if render:
            radius = math.ceil(search_radius)+12
            a, b = max(0, ix-radius), max(0, iy-radius)
            c, d = min(data.shape[1], ix+radius+1), min(data.shape[0], iy+radius+1)
            sub = scores[b:d, a:c]
            pixels = np.zeros((*sub.shape, 3), dtype=np.uint8)
            good = np.isfinite(sub)
            pixels[~good] = (45, 28, 48)
            pixels[good] = np.rint(np.clip((sub[good]+3)/11, 0, 1)*255).astype(np.uint8)[:, None]
            panel = Image.fromarray(pixels)
            draw = ImageDraw.Draw(panel)
            cx, cy = x-a, y-b
            draw.ellipse((cx-search_radius, cy-search_radius, cx+search_radius, cy+search_radius),
                         outline=(0, 180, 160))
            draw.ellipse((cx-5, cy-5, cx+5, cy+5), outline=(0, 255, 220))
            for p in proposals:
                u, v = p["x_px"]-a, p["y_px"]-b
                draw.ellipse((u-4, v-4, u+4, v+4), outline=(255, 190, 60))
            panels.append(panel)
    preview = None
    if panels:
        width = max(p.width for p in panels)+8
        height = max(p.height for p in panels)+30
        preview = Image.new("RGB", (width*min(3, len(panels)), height*math.ceil(len(panels)/3)), (18, 22, 27))
        draw = ImageDraw.Draw(preview)
        for i, (panel, result) in enumerate(zip(panels, results)):
            a, b = (i%3)*width, (i//3)*height
            value = result["forced"]["empirical_score"]
            label = "unavailable" if value is None else f"{value:+.2f}"
            draw.text((a+4, b+3), f'Sigma {result["sigma_px"]:g} px | {label}', fill="white")
            preview.paste(panel, (a+4, b+23))
    return results, preview


def analyze_diffuse(background: Path, *, maps_path=None, scales=(4., 8., 12.),
                    search_radius=64., control_radius=640., min_coverage=.6,
                    threshold=5., max_peaks=10, render=False):
    raw = background.read_bytes()
    source = json.loads(raw)
    if (source["schema_version"] != 1 or source["algorithm"]["name"] != "photutils_background2d_two_pass"
            or source["mask_bits"] != MASK_SCHEMA):
        raise ValueError("Unsupported background schema")
    product = source.get("products", {}).get("fits")
    if not product:
        raise ValueError("Background FITS product required")
    point = source["prediction"]
    if not point["in_frame"]:
        raise ValueError("Prediction outside image")
    radius = math.ceil(_positive(control_radius, "Control radius", 1024))
    x, y = float(point["x_px"]), float(point["y_px"])
    info = source["image"]
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < info["width"] and 0 <= y < info["height"]):
        raise ValueError("Prediction outside image")
    with _maps(maps_path or product["path"], product, info, point) as (hdul, wcs, meta):
        data, rms, mask, ox, oy = _cutout(hdul, x, y, radius)
        results, preview = analyze_scales(data, rms, mask, x=x-ox, y=y-oy, scales=scales,
                                         search_radius=search_radius, control_radius=control_radius,
                                         min_coverage=min_coverage, threshold=threshold,
                                         max_peaks=max_peaks, render=render)
        for result in results:
            for m in [result["forced"], *result["peaks"]]:
                m["x_px"] += ox
                m["y_px"] += oy
                sky = pixel_to_skycoord(m["x_px"], m["y_px"], wcs, origin=0, mode="all").icrs
                m.update(ra_deg=float(sky.ra.deg), dec_deg=float(sky.dec.deg))
    report = {"schema_version": 1, "source_background_sha256": hashlib.sha256(raw).hexdigest(),
              "maps": meta, "image": info, "targetname": source["targetname"], "prediction": point,
              "algorithm": {"name": "source_masked_gaussian_coverage_stratified_mad",
                            "scales_sigma_px": sorted(set(scales)), "search_radius_px": search_radius,
                            "control_radius_px": control_radius, "min_kernel_coverage": min_coverage,
                            "coverage_edges": COVERAGE_EDGES, "threshold": threshold,
                            "min_controls_per_bin": MIN_CONTROLS, "max_peaks_per_scale": max_peaks,
                            "numpy_version": version("numpy"), "scipy_version": version("scipy"),
                            "astropy_version": version("astropy")},
              "scales": results, "flags": list(source["flags"])+[
                  "source_mask_may_remove_comet_signal", "coverage_fraction_not_instrument_coverage",
                  "weighted_rms_is_normalization_not_filter_uncertainty",
                  "coverage_strata_do_not_match_mask_geometry", "control_selection_may_bias_noise",
                  "forced_measurement_at_nearest_pixel", "empirical_scores_not_gaussian_significances",
                  "multiple_trials_not_calibrated", "peaks_not_deduplicated_across_scales",
                  "no_calibrated_detection_limit", "no_comet_identifications"]}
    return report, preview
